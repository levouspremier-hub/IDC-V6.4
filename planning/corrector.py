"""M4.4a 原始动作最小偏移投影器（H 步 MIP 两阶段）。

**不再**调用旧单步求解器（legacy `solver` 模块）；本模块只把 raw proposal 投影到
H 步 MIP 的物理可行域，并把**第 0 步**映射为 exec action。

失败语义（保真）：
- `none` / `deadline_shortfall`：MIP 最优，可执行第 0 步候选（期限缺口仅为业务风险）；
- `stage_a_timeout_bounded_feasible`：用户授权，完整 A/B 与严格执行复核通过；
  A 绝对差距≤0.005，最优性未证明；
- `stage_b_infeasible_certified_a`：用户授权，A 最优且完整 B/严格分派复核通过；B 经济最优未证明；
- `stage_b_timeout_feasible`：A 最优且完整约束复核通过，可执行；B 未达经济最优；
- `timeout` / `base_shortage` / `solver_failure`：**零动作回退**，不执行候选解；
- `proposal_invalid`：raw proposal 维度/范围非法，**零动作回退**并记录原因。

正式训练遇到无可执行候选时在 wrapper 中抛错，零动作占位不进入环境。

红线：不修改 raw action；不把 LP 解作为执行候选；功率为规划近似，最终执行约束仍由
环境 M3 物理链承担。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal, overload

from contracts.models import DispatchProposal, SystemSnapshot
from contracts.task_dispatch import TaskDispatch
from planning.bounded_primary_witness import (
    BOUNDED_PRIMARY_FAILURE,
    bounded_primary_execution_proved,
)
from planning.model import (
    FAILURE_BASE_SHORTAGE,
    FAILURE_DEADLINE_SHORTFALL,
    FAILURE_NONE,
    FAILURE_PROPOSAL_INVALID,
    FAILURE_SOLVER_FAILURE,
    FAILURE_TIMEOUT,
    solve_time_indexed_mip_raw_projection,
)
from planning.retained_primary_witness import (
    RETAINED_PRIMARY_FAILURE,
    UNVERIFIED_PRIMARY_FAILURE,
    retention_execution_proved,
)

# 可执行（第 0 步候选可进入环境）的失败类别
_EXECUTABLE = {FAILURE_NONE, FAILURE_DEADLINE_SHORTFALL,
               "stage_b_timeout_feasible", RETAINED_PRIMARY_FAILURE, UNVERIFIED_PRIMARY_FAILURE,
               BOUNDED_PRIMARY_FAILURE}

# --- M5.4i：corrector 生产默认预算的**唯一**来源 -----------------------------
# 依据：0.05 s 在受控负载（hogs4/hogs8）下跨进程 digest 可分叉，release gate 因此
# blocked（M5.4h/M5.4h1/M5.4h2）；0.25 s 在三种负载口径下均无 observed `time_limit`
# 且 digest 一致。它是**本机候选值**，不构成跨机器保证。
#
# **四个入口（train / smoke / probe_rollout_deterministic / probe_corrector_repro）
# 必须导入本常量，不得各自硬编码。** 本常量是数值，不是默认参数：
# `correct()` 仍要求调用方**显式**传入 `time_limit_s`。
PRODUCTION_CORRECTOR_TIME_LIMIT_S = 0.25

# 预算来源：描述「预算从哪来」，**不是**「数值等于多少」——显式给出 0.25 也记 override。
CORRECTOR_TIME_LIMIT_SOURCE_PRODUCTION_DEFAULT = "production_default"
CORRECTOR_TIME_LIMIT_SOURCE_EXPLICIT_OVERRIDE = "explicit_override"
CORRECTOR_TIME_LIMIT_SOURCE_DISABLED = "disabled"


@overload
def resolve_corrector_budget(
    requested_time_limit_s: float | None, *, enabled: Literal[True] = True
) -> tuple[float, str]: ...


@overload
def resolve_corrector_budget(
    requested_time_limit_s: float | None, *, enabled: bool = ...
) -> tuple[float | None, str]: ...


def resolve_corrector_budget(
    requested_time_limit_s: float | None, *, enabled: bool = True
) -> tuple[float | None, str]:
    """把「调用方是否显式给出预算」解析为 `(有效预算, 来源)`。

    这是四个入口共用的**同一份**解析逻辑，避免各处再次分叉出不同默认值。
    `enabled=False`（corrector 关闭）时有效预算为 `None`。
    """
    if not enabled:
        return None, CORRECTOR_TIME_LIMIT_SOURCE_DISABLED
    if requested_time_limit_s is None:
        return (
            PRODUCTION_CORRECTOR_TIME_LIMIT_S,
            CORRECTOR_TIME_LIMIT_SOURCE_PRODUCTION_DEFAULT,
        )
    return (validate_corrector_budget(requested_time_limit_s),
            CORRECTOR_TIME_LIMIT_SOURCE_EXPLICIT_OVERRIDE)


def validate_corrector_budget(value: float, *, name: str = 'time_limit_s') -> float:
    """Validate the original caller value before any numeric coercion or work."""
    if not (isinstance(value, (int, float)) and not isinstance(value, bool)
            and isfinite(value) and value > 0.0):
        raise ValueError(f"{name} 必须为显式正数预算，实际 {value!r}")
    return float(value)


class FailureClass(StrEnum):
    NONE = "none"
    TIMEOUT = "timeout"
    TIMEOUT_FEASIBLE = "stage_b_timeout_feasible"
    INFEASIBLE_CERTIFIED_A = RETAINED_PRIMARY_FAILURE
    UNVERIFIED_CERTIFIED_A = UNVERIFIED_PRIMARY_FAILURE
    BOUNDED_A_TIMEOUT = BOUNDED_PRIMARY_FAILURE
    BASE_SHORTAGE = "base_shortage"
    SOLVER_FAILURE = "solver_failure"
    PROPOSAL_INVALID = "proposal_invalid"
    DEADLINE_SHORTFALL = "deadline_shortfall"


_FAILURE_MAP = {
    BOUNDED_PRIMARY_FAILURE: FailureClass.BOUNDED_A_TIMEOUT,
    RETAINED_PRIMARY_FAILURE: FailureClass.INFEASIBLE_CERTIFIED_A,
    UNVERIFIED_PRIMARY_FAILURE: FailureClass.UNVERIFIED_CERTIFIED_A,
    "stage_b_timeout_feasible": FailureClass.TIMEOUT_FEASIBLE,
    FAILURE_NONE: FailureClass.NONE,
    FAILURE_TIMEOUT: FailureClass.TIMEOUT,
    FAILURE_BASE_SHORTAGE: FailureClass.BASE_SHORTAGE,
    FAILURE_SOLVER_FAILURE: FailureClass.SOLVER_FAILURE,
    FAILURE_PROPOSAL_INVALID: FailureClass.PROPOSAL_INVALID,
    FAILURE_DEADLINE_SHORTFALL: FailureClass.DEADLINE_SHORTFALL,
}


@dataclass
class Correction:
    exec_compute_actions: list[float]
    exec_storage_action: float
    business_gap: float
    failure: FailureClass
    reviewed: bool
    reason: str = ""
    deadline_shortfall_work: float = 0.0
    planner_backend: str = "mip"
    stage_a_status: str = ""
    stage_b_status: str = ""
    stage_a_solve_time_s: float = 0.0
    stage_b_solve_time_s: float = 0.0
    stage_a_objective: float = 0.0
    stage_b_objective: float = 0.0
    projection_offset: float = 0.0
    solve_time_s: float = 0.0
    audit: dict = field(default_factory=dict)
    inventory_audit: dict = field(default_factory=dict)
    execution_source: str = "none"
    candidate_check: dict = field(default_factory=dict)
    task_dispatch: TaskDispatch | None = field(default=None, repr=False)

    @property
    def executable(self) -> bool:
        if self.failure == BOUNDED_PRIMARY_FAILURE:
            return bounded_primary_execution_proved(stage_a_status=self.stage_a_status,
                stage_b_status=self.stage_b_status, execution_source=self.execution_source,
                inventory_audit=self.inventory_audit, candidate_check=self.candidate_check,
                task_dispatch=self.task_dispatch)
        if self.failure in (RETAINED_PRIMARY_FAILURE, UNVERIFIED_PRIMARY_FAILURE):
            return retention_execution_proved(stage_a_status=self.stage_a_status,
                stage_b_status=self.stage_b_status, execution_source=self.execution_source,
                inventory_audit=self.inventory_audit, candidate_check=self.candidate_check,
                task_dispatch=self.task_dispatch)
        return self.failure in _EXECUTABLE


def _zero_action(
    snapshot: SystemSnapshot, failure: FailureClass, reason: str, stage: dict | None = None
) -> Correction:
    """已验证的物理边界动作：零计算、零储能，缺口 = 全部剩余工作。"""
    stage = stage or {}
    remaining = float(sum(task.remaining_work for task in snapshot.tasks))
    return Correction(
        exec_compute_actions=[0.0] * len(snapshot.group_work_capacity),
        exec_storage_action=0.0,
        business_gap=remaining,
        failure=failure,
        reviewed=True,
        reason=reason,
        deadline_shortfall_work=0.0,
        planner_backend=str(stage.get("planner_backend", "mip")),
        stage_a_status=str(stage.get("stage_a_status", "")),
        stage_b_status=str(stage.get("stage_b_status", "not_run")),
        stage_a_solve_time_s=float(stage.get("stage_a_solve_time_s", 0.0)),
        stage_b_solve_time_s=float(stage.get("stage_b_solve_time_s", 0.0)),
        stage_a_objective=float(stage.get("stage_a_objective", 0.0)),
        stage_b_objective=float(stage.get("stage_b_objective", 0.0)),
        projection_offset=float(stage.get("projection_offset", 0.0)),
        solve_time_s=float(stage.get("solve_time_s", 0.0)),
        inventory_audit=dict(stage.get("inventory_audit", {})),
        candidate_check=dict(stage.get("candidate_check", {})), audit=dict(stage),
    )


def correct(
    snapshot: SystemSnapshot,
    proposal: DispatchProposal,
    *,
    time_limit_s: float,
) -> Correction:
    """把 raw proposal 投影到 H 步 MIP 可行域，并返回第 0 步 exec action。

    `time_limit_s` 是**本次调用的全局预算**（阶段 A/B 共享同一 deadline），
    必须为显式正数——不得以隐式默认值掩盖运行时预算决策。
    """
    import time

    time_limit_s = validate_corrector_budget(time_limit_s)
    t0 = time.perf_counter()

    n_group = len(snapshot.group_work_capacity)
    if len(proposal.compute_actions) != n_group:
        return _zero_action(
            snapshot, FailureClass.PROPOSAL_INVALID,
            f"compute_actions 维度 {len(proposal.compute_actions)} != 组数 {n_group}",
        )
    if any((not isfinite(x) or x < 0.0 or x > 1.0) for x in proposal.compute_actions):
        return _zero_action(
            snapshot, FailureClass.PROPOSAL_INVALID, "compute_actions 超出 [0,1]"
        )
    if not (-1.0 <= float(proposal.storage_action) <= 1.0):
        return _zero_action(
            snapshot, FailureClass.PROPOSAL_INVALID,
            f"storage_action {proposal.storage_action} 超出 [-1,1]",
        )

    preparation_time = time.perf_counter() - t0
    remaining = time_limit_s - preparation_time
    if remaining <= 0.0:
        return _zero_action(snapshot, FailureClass.TIMEOUT,
                            "budget exhausted during proposal validation", {
                                "stage_a_status": "not_run", "solve_time_s": preparation_time})
    res = solve_time_indexed_mip_raw_projection(
        snapshot, proposal, time_limit_s=remaining
    )
    solve_time = time.perf_counter() - t0

    failure = _FAILURE_MAP.get(res.failure_class, FailureClass.SOLVER_FAILURE)
    audit = dict(
        planner_backend=res.backend,
        stage_a_status=res.stage_a_status,
        stage_b_status=res.stage_b_status,
        stage_a_solve_time_s=res.stage_a_solve_time_s,
        stage_b_solve_time_s=res.stage_b_solve_time_s,
        stage_a_objective=res.stage_a_objective,
        stage_b_objective=res.stage_b_objective,
        projection_offset=res.projection_offset,
        solve_time_s=solve_time,
        inventory_audit=res.inventory_audit,
        execution_source=res.execution_source, candidate_check=res.candidate_check,
    )

    if (failure not in _EXECUTABLE or
            (failure in (RETAINED_PRIMARY_FAILURE, UNVERIFIED_PRIMARY_FAILURE)
             and not retention_execution_proved(
                stage_a_status=res.stage_a_status, stage_b_status=res.stage_b_status,
                execution_source=res.execution_source, inventory_audit=res.inventory_audit,
                candidate_check=res.candidate_check, task_dispatch=res.task_dispatch)) or
            (failure == BOUNDED_PRIMARY_FAILURE and not bounded_primary_execution_proved(
                stage_a_status=res.stage_a_status, stage_b_status=res.stage_b_status,
                execution_source=res.execution_source, inventory_audit=res.inventory_audit,
                candidate_check=res.candidate_check, task_dispatch=res.task_dispatch))):
        return _zero_action(
            snapshot, failure, f"{res.solver_status}: {res.failure_class}", audit
        )

    return Correction(
        exec_compute_actions=list(res.exec_compute_actions),
        exec_storage_action=float(res.exec_storage_action),
        business_gap=float(res.business_gap_work),
        failure=failure,
        reviewed=True,
        reason=res.solver_status,
        deadline_shortfall_work=float(res.deadline_shortfall_work),
        planner_backend=res.backend,
        stage_a_status=res.stage_a_status,
        stage_b_status=res.stage_b_status,
        stage_a_solve_time_s=float(res.stage_a_solve_time_s),
        stage_b_solve_time_s=float(res.stage_b_solve_time_s),
        stage_a_objective=float(res.stage_a_objective),
        stage_b_objective=float(res.stage_b_objective),
        projection_offset=float(res.projection_offset),
        solve_time_s=float(solve_time),
        inventory_audit=dict(res.inventory_audit),
        execution_source=res.execution_source, candidate_check=res.candidate_check,
        task_dispatch=res.task_dispatch,
    )
