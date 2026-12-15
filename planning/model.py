"""M4.3a 时间索引 LP 规划核心（H 步）。

单位严格分离：
- **work**（work-units）：任务分配 `A[i,g,k]`、剩余工作、slack；
- **kW**：`P_idc` / `P_grid` / `pv_used` / `wind_used` / `charge` / `discharge` / `curtail`；
- **kWh**：SOC、能量吞吐（= kW × dt）；
- **SGD**：电费、储能退化成本、slack 罚项。

红线：
- 功率映射仅使用 snapshot 的**规划近似**字段（`base_idc_power` + `group_power_coeff_kw_per_work`），
  结果标记 `power_approximation_used=True`，执行前后须由环境物理链复核；
- 本 LP **不保证充放电互斥**（连续松弛）；若同一步同时充放，标记 `storage_relaxation_active=True`，
  该结果**不得进入执行路径**，互斥留待 M4.3b/M4.5 的 MIP；
- 不做窗口外真值读取（规划输入由 `planning_forecast` 提供，窗口外为声明假设）。

现行规划路径（唯一）：**H 步 LP**（诊断 / 松弛下界）、**H 步 MIP**（执行候选）、
**H 步两阶段 MIP raw projection**（corrector / wrapper 活链路）。
旧单步规划实现及其专用求解模块已于 **M4.4b** 整体退役，本文件不再导出它们。
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import chain, compress
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, linprog
from scipy.sparse import csr_matrix, issparse, lil_matrix, vstack

from contracts.inventory import InventorySnapshot, validate_inventory_snapshot
from contracts.models import SystemSnapshot
from contracts.native_execution import NATIVE_SOLVER_THREADS as DETERMINISTIC_THREADS
from contracts.task_dispatch import TaskDispatch, build_task_dispatch
from contracts.task_execution import (
    TASK_EXECUTION_SEMANTICS_VERSION,
    snapshot_execution_states,
    validate_task_execution_schedule,
)
from contracts.validators import validate_snapshot
from planning import native_candidate_start
from planning.current_capacity_domain import CurrentCapacityFacts
from planning.execution_witness import normalize_execution_witness
from planning.fixed_zero_columns import compact_zero_fixed_columns
from planning.mixed_current_primal import propose_mixed_current_witness
from planning.numeric_contract import PRIMAL_WITNESS_TOLERANCE
from planning.task_domain import TaskExecutionDomain

if TYPE_CHECKING:
    from planning.mandatory_current_cost_domain import MandatoryCurrentDomain
    from planning.mandatory_current_relaxation import CheckedCurrentRelaxation

# --- 单位声明（供调用方与测试断言） ---
WORK_UNIT = "work-unit"
POWER_UNIT = "kW"
ENERGY_UNIT = "kWh"
ELECTRICITY_COST_UNIT = "SGD"
DEGRADATION_COST_UNIT = "SGD"
# (默认值, 单位) —— 研究用罚项系数，显式声明，不是从数据反推的货币值
BUSINESS_SHORTFALL_PENALTY_SGD_PER_WORK = (0.05, "SGD/work-unit")
DEADLINE_SHORTFALL_PENALTY_SGD_PER_WORK = (0.10, "SGD/work-unit")

# --- M5.4f：确定性 MIP 配置 -------------------------------------------------
# HiGHS 在 time_limit 下可能走到**不同最优顶点**（同代价、均通过物理校验），
# 也可能因「预算够不够」的时序竞争而有时超时、有时收敛 —— 两者都破坏跨进程可复现。
# 这里固定可用的确定性杠杆：
#   random_seed=0  —— 固定内部随机化起点；
#   parallel=False —— 关闭并行（HiGHS 内部不可复现的主要来源之一）。
#   threads=1      —— 显式限制 native 线程；parallel=False 不限定线程数量。
# 当前锁定 SciPy 的 wrapper 已通过整数选项接收、校验并传递 threads=1。
# 这些选项**不改变**可行域、约束或目标函数，只影响求解路径。
DETERMINISTIC_RANDOM_SEED = 0
DETERMINISTIC_PARALLEL = False
INVENTORY_SOLVER_FEASIBILITY_TOLERANCE = PRIMAL_WITNESS_TOLERANCE
INVENTORY_STAGE_B_PRESOLVE = True
PRIMARY_PRESOLVE_POLICY_VERSION = 'verified-original-task-storage-structure-presolve-v5'
COVERED_COUPLED_B_DOMAIN_VERSION = 'original-offset-covered-coupled-current-b-domain-v1'


def _validate_time_limit_s(time_limit_s: float | None) -> None:
    """Validate the original lower-level budget before deadline conversion."""
    if time_limit_s is None:
        return
    if (isinstance(time_limit_s, (bool, np.bool_))
            or not isinstance(time_limit_s, (int, float, np.integer, np.floating))):
        raise ValueError(f"time_limit_s 必须是有限非负数或 None，实际 {time_limit_s!r}")
    try:
        valid = np.isfinite(float(time_limit_s)) and float(time_limit_s) >= 0.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"time_limit_s 必须是有限非负数或 None，实际 {time_limit_s!r}")


def deterministic_mip_options(*, time_limit_s: float | None) -> dict:
    """返回传给 `scipy.optimize.milp` 的确定性选项（纯函数，与调用次数无关）。"""
    options: dict = {
        "random_seed": DETERMINISTIC_RANDOM_SEED,
        "parallel": DETERMINISTIC_PARALLEL,
        "threads": DETERMINISTIC_THREADS,
    }
    if time_limit_s is not None:
        _validate_time_limit_s(time_limit_s)
        options["time_limit"] = float(time_limit_s)
    return options


SOLVER_OPTIMAL = "optimal"
SOLVER_TIME_LIMIT = "time_limit"
SOLVER_INFEASIBLE = "infeasible"
SOLVER_FAILURE = "solver_failure"

FAILURE_NONE = "none"
FAILURE_BASE_SHORTAGE = "base_shortage"
FAILURE_DEADLINE_SHORTFALL = "deadline_shortfall"
FAILURE_SOLVER_FAILURE = "solver_failure"
FAILURE_TIMEOUT = "timeout"
FAILURE_PROPOSAL_INVALID = "proposal_invalid"

_TOL = 1e-6


def _monotonic() -> float:
    """单调时钟（可被测试替换，用于确定性 deadline 测试）。"""
    import time

    return time.monotonic()


@lru_cache(maxsize=256)
def _group_prefix_columns(groups: int, horizon: int, steps: int) -> NDArray[np.int64]:
    columns = (np.arange(groups, dtype=np.int64)[:, None] * horizon
               + np.arange(steps, dtype=np.int64)).ravel()
    columns.setflags(write=False)
    return columns


@dataclass(frozen=True, eq=False)
class _GroupPrefixRow(Mapping[int, float]):
    """The identical all-one current-task prefix, without per-entry Python storage."""
    task: int
    groups: int
    horizon: int
    steps: int

    def __post_init__(self) -> None:
        if (any(type(value) is not int for value in (
                self.task, self.groups, self.horizon, self.steps))
                or self.task < 0 or self.groups <= 0 or self.horizon <= 0
                or not 0 <= self.steps <= self.horizon):
            raise ValueError('invalid group-prefix geometry')

    @property
    def columns(self) -> NDArray[np.int64]:
        # Return a separate buffer so a caller cannot alter the cached geometry.
        columns = (_group_prefix_columns(self.groups, self.horizon, self.steps)
                   + self.task * self.groups * self.horizon)
        columns.setflags(write=False)
        return columns

    def __len__(self) -> int:
        return self.groups * self.steps

    def __iter__(self) -> Iterator[int]:
        return (int(column) for column in self.columns)

    def __getitem__(self, column: int) -> float:
        if isinstance(column, (int, np.integer)):
            relative = int(column) - self.task * self.groups * self.horizon
            group, step = divmod(relative, self.horizon)
            if 0 <= group < self.groups and 0 <= step < self.steps:
                return 1.0
        raise KeyError(column)



@dataclass(frozen=True, eq=False)
class _FinishedTaskPrefixRow(Mapping[int, float]):
    """Exact cumulative service row plus its one original completion selector."""
    prefix: _GroupPrefixRow
    column: int
    coefficient: float

    def __post_init__(self) -> None:
        if (type(self.prefix) is not _GroupPrefixRow or type(self.column) is not int
                or self.column < (self.prefix.task+1)*self.prefix.groups*self.prefix.horizon
                or type(self.coefficient) is not float or not math.isfinite(self.coefficient)
                or self.coefficient == 0.):
            raise ValueError('invalid finished-task prefix geometry')

    @property
    def columns(self) -> NDArray[np.int64]:
        columns = np.r_[self.prefix.columns, np.array([self.column], dtype=np.int64)]
        columns.setflags(write=False)
        return columns

    @property
    def coefficients(self) -> NDArray[np.float64]:
        values = np.ones(len(self), dtype=np.float64)
        values[-1] = self.coefficient
        values.setflags(write=False)
        return values

    def __len__(self) -> int:
        return len(self.prefix)+1

    def __iter__(self) -> Iterator[int]:
        return chain(self.prefix, (self.column,))

    def __getitem__(self, column: int) -> float:
        if column == self.column:
            return self.coefficient
        return self.prefix[column]


def _ordinary_dict_stream(
    rows: Sequence[Mapping[int, float]],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]] | None:
    """Use C iterators for ordinary numeric dicts; preserve pre-cast zero tests."""
    if not all(type(row) is dict for row in rows):
        return None
    lengths = np.fromiter((len(row) for row in rows), dtype=np.int64, count=len(rows))
    raw_count = int(np.sum(lengths))
    objects = np.fromiter(chain.from_iterable(row.values() for row in rows),
                          dtype=object, count=raw_count)
    known = {float, int, bool, np.bool_, np.float16, np.float32, np.float64, np.longdouble,
             np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64}
    if not set(map(id, map(type, objects))) <= {id(kind) for kind in known}:
        return None
    nonzero = objects != 0.0
    prefix_count = np.r_[0, np.cumsum(nonzero, dtype=np.int64)]
    raw_indptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    counts = np.diff(prefix_count[raw_indptr])
    selectors = nonzero.tolist()
    count = int(prefix_count[-1])
    indices = np.fromiter(compress(chain.from_iterable(row.keys() for row in rows), selectors),
                          dtype=np.int64, count=count)
    values = np.fromiter(compress(objects, selectors), dtype=np.float64, count=count)
    return counts, indices, values


def _mixed_prefix_rows(rows: Sequence[Mapping[int, float]], n_variables: int) -> csr_matrix:
    prefix = np.fromiter((type(row) in (_GroupPrefixRow, _FinishedTaskPrefixRow) for row in rows),
                         dtype=bool, count=len(rows))
    generic = [row for row, special in zip(rows, prefix, strict=True) if not special]
    stream = _ordinary_dict_stream(generic)
    if stream is None:
        counts = np.fromiter((len(row) if special else sum(v != 0.0 for v in row.values())
                             for row, special in zip(rows, prefix, strict=True)),
                            dtype=np.int64, count=len(rows))
    else:
        counts = np.fromiter((len(row) if special else 0
                             for row, special in zip(rows, prefix, strict=True)),
                            dtype=np.int64, count=len(rows))
        counts[~prefix] = stream[0]
    indptr: NDArray[np.int64] = np.empty(len(rows) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    size = int(indptr[-1])
    indices: NDArray[np.int64] = np.empty(size, dtype=np.int64)
    values: NDArray[np.float64] = np.empty(size, dtype=np.float64)
    ordinary: NDArray[np.bool_] = np.repeat(~prefix, counts)
    generic_count = int(np.count_nonzero(ordinary))
    if stream is None:
        indices[ordinary] = np.fromiter(
            (c for row in generic for c, v in row.items() if v != 0.0),
            dtype=np.int64, count=generic_count)
        values[ordinary] = np.fromiter(
            (v for row in generic for v in row.values() if v != 0.0),
            dtype=np.float64, count=generic_count)
    else:
        indices[ordinary], values[ordinary] = stream[1], stream[2]
    for r in np.flatnonzero(prefix):
        row = rows[int(r)]
        assert isinstance(row, (_GroupPrefixRow, _FinishedTaskPrefixRow))
        indices[indptr[r]:indptr[r+1]] = row.columns
        values[indptr[r]:indptr[r+1]] = (
            row.coefficients if isinstance(row, _FinishedTaskPrefixRow) else 1.0)
    matrix = csr_matrix((values, indices, indptr), shape=(len(rows), n_variables))
    matrix.sort_indices()
    return matrix


def _sparse_rows(rows: Sequence[Mapping[int, float]], n_variables: int) -> csr_matrix:
    """Build the identical constraint matrix without Python sparse assignment."""
    if any(type(row) in (_GroupPrefixRow, _FinishedTaskPrefixRow) for row in rows):
        return _mixed_prefix_rows(rows, n_variables)
    # NumPy buffers avoid one GC-tracked tuple per coefficient. Keep the
    # canonical column ordering produced by the previous COO -> CSR path.
    counts = np.fromiter((sum(v != 0.0 for v in row.values()) for row in rows),
                         dtype=np.int64, count=len(rows))
    indptr: NDArray[np.int64] = np.empty(len(rows) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])
    indices = np.fromiter((c for row in rows for c, v in row.items() if v != 0.0),
                          dtype=np.int64, count=nnz)
    values = np.fromiter((v for row in rows for v in row.values() if v != 0.0),
                         dtype=np.float64, count=nnz)
    matrix = csr_matrix((values, indices, indptr), shape=(len(rows), n_variables))
    matrix.sort_indices()
    return matrix


def _append_sparse_row(matrix: csr_matrix, row: dict[int, float]) -> csr_matrix:
    """Stage B adds only its offset bound; all Stage A coefficients are reused."""
    return vstack((matrix, _sparse_rows([row], matrix.shape[1])), format="csr")


def check_task_execution_candidate(snapshot: SystemSnapshot, x) -> dict:
    """Check original task coordinates, independently of solver feasibility tolerances.

    A closed linear model may only relax strict positive-service semantics.
    Its witness must pass this check before it defines another stage's domain
    or becomes a successful result. Never clip or repair the native matrix.
    """
    H = snapshot.planning_horizon_steps
    n_task, n_group = len(snapshot.tasks), len(snapshot.group_work_capacity)
    try:
        allocation = np.asarray(x)[:n_task * n_group * H].reshape(
            n_task, n_group, H).transpose(2, 0, 1)
        trace = validate_task_execution_schedule(
            snapshot_execution_states(snapshot), allocation, step=snapshot.step,
            horizon_steps=H, n_groups=n_group,
            semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
        positive = np.any(allocation > 0., axis=(0, 2))
        for step in allocation[:, positive, :]:
            for g, capacity in enumerate(snapshot.group_work_capacity):
                if math.fsum(float(row[g]) for row in step) > capacity:
                    raise ValueError('original task schedule exceeds exact group capacity')
    except (ValueError, TypeError, IndexError, OverflowError) as error:
        return {'passed': False, 'reason': str(error),
                'semantics_version': TASK_EXECUTION_SEMANTICS_VERSION}
    return {'passed': True, 'reason': 'original_task_schedule_verified',
            'semantics_version': TASK_EXECUTION_SEMANTICS_VERSION,
            'remaining_trace': trace}


def check_execution_candidate(snapshot: SystemSnapshot, x) -> dict:
    """Require tasks and strict full-horizon storage before witness acceptance.

    A matrix-tolerated negative or simultaneous flow can request the existing
    original-row boundary proposal. This predicate never changes a coordinate;
    complete matrix/objective/task certification still governs that proposal.
    """
    task_check = check_task_execution_candidate(snapshot, x)
    if not task_check['passed']:
        return task_check
    try:
        raw = np.asarray(x)
        H = snapshot.planning_horizon_steps
        base = len(snapshot.tasks)*len(snapshot.group_work_capacity)*H
        charge = raw[base+5*H:base+6*H]
        discharge = raw[base+6*H:base+7*H]
        valid = (raw.ndim == 1 and raw.dtype.kind in 'fiub'
                 and charge.shape == discharge.shape == (H,)
                 and np.isfinite(charge).all() and np.isfinite(discharge).all()
                 and np.all(charge >= 0.) and np.all(discharge >= 0.)
                 and not np.any((charge > 0.) & (discharge > 0.)))
    except (ValueError, TypeError, IndexError, OverflowError):
        valid = False
    return (task_check if valid else {**task_check, 'passed': False,
                                      'reason': 'strict_storage_exclusion_failure'})


def _with_task_execution_check(check: dict, snapshot: SystemSnapshot, x) -> dict:
    task_check = check_task_execution_candidate(snapshot, x)
    return {**check, 'passed': bool(check['passed'] and task_check['passed']),
            'reason': ('task_execution_invalid' if check['passed'] and not task_check['passed']
                       else check.get('reason', '')),
            'task_execution': task_check}


def _base_only_terminal_certificate(snapshot: InventorySnapshot) -> dict | None:
    """Construct a zero-gap witness in a subset of the existing feasible domain.

    Task allocation is zero, or the registered current arrived service reserve.
    Existing business/deadline slacks retain all unallocated work.
    Signed charge/discharge controls have continuous interval images. Propagate
    those images with SOC bounds, then backtrack a target witness. Failure here
    proves nothing about the full model (tasks can support additional discharge).
    The caller must validate the witness against its complete actual matrix.
    """
    terminal = snapshot.terminal_inventory
    if terminal is None:
        return None
    dt, eta_c, eta_d = (snapshot.delta_t_hours, snapshot.bess_charge_efficiency,
                       snapshot.bess_discharge_efficiency)
    if min(dt, eta_c, eta_d) <= 0:
        return None
    intervals = [(snapshot.soc_kwh, snapshot.soc_kwh)]
    increments = []
    pf = snapshot.planning_forecast
    guard = snapshot.service_guard
    coupled = guard is not None and guard.version in (
        "arrived-service-reserve-v2", "arrived-service-reserve-v3")
    for k in range(snapshot.planning_horizon_steps):
        base = pf.base_idc_power[k]
        if coupled and guard is not None:
            group_work = np.asarray(guard.known_service_allocation[k]).reshape(
                len(snapshot.tasks), len(snapshot.group_work_capacity)).sum(axis=0)
            base += float(np.dot(snapshot.group_power_coeff_kw_per_work, group_work))
        elif k == 0 and guard is not None:
            base += sum(c * w for c, w in zip(snapshot.group_power_coeff_kw_per_work,
                                            guard.group_work_floor, strict=True))
        supply = snapshot.access_limit_kw + pf.pv[k] + pf.wind[k]
        forced_discharge = max(base - supply, 0.)
        max_discharge = min(snapshot.bess_discharge_power_max_kw, base)
        if forced_discharge > max_discharge:
            return None
        lower_increment = -max_discharge * dt / eta_d
        upper_increment = (-forced_discharge * dt / eta_d if forced_discharge > 0
                           else min(snapshot.bess_charge_power_max_kw,
                                    guard.charge_limits_kw[k] if guard is not None
                                    else snapshot.bess_charge_power_max_kw,
                                    max(supply - base, 0.)) * dt * eta_c)
        lo = max(snapshot.soc_min_kwh, intervals[-1][0] + lower_increment)
        hi = min(snapshot.soc_max_kwh, intervals[-1][1] + upper_increment)
        if lo > hi:
            return None
        increments.append((lower_increment, upper_increment))
        intervals.append((lo, hi))
    if not intervals[-1][0] <= terminal.target_kwh <= intervals[-1][1]:
        return None
    energy = [terminal.target_kwh]
    for k in reversed(range(snapshot.planning_horizon_steps)):
        lo = max(intervals[k][0], energy[-1] - increments[k][1])
        hi = min(intervals[k][1], energy[-1] - increments[k][0])
        if lo > hi + 1e-10:
            return None
        energy.append(min(max(energy[-1], lo), hi))
    energy.reverse()
    charge, discharge = [], []
    for before, after in zip(energy[:-1], energy[1:], strict=True):
        change = after - before
        charge.append(max(change, 0.) / (dt * eta_c))
        discharge.append(max(-change, 0.) * eta_d / dt)
    return {"energy_kwh": energy, "charge_kw": charge, "discharge_kw": discharge}


@dataclass
class LPPlanResult:
    """LP 规划结果（全部单位显式）。"""

    solver_status: str
    solve_time_s: float
    horizon_steps: int
    n_variables: int
    n_constraints: int

    # work-units
    allocation: np.ndarray  # (n_task, n_group, H)
    business_shortfall_work: float
    deadline_shortfall_work: float

    # kW
    p_idc_kw: list[float]
    p_grid_kw: list[float]
    pv_used_kw: list[float]
    wind_used_kw: list[float]
    charge_kw: list[float]
    discharge_kw: list[float]
    curtail_kw: list[float]

    # kWh
    soc_kwh: list[float]

    # SGD
    electricity_cost_sgd: float
    degradation_cost_sgd: float
    business_shortfall_cost_sgd: float
    deadline_shortfall_cost_sgd: float
    total_objective_sgd: float

    max_constraint_residual: float
    residuals_by_constraint: dict[str, float]

    power_approximation_used: bool
    storage_relaxation_active: bool
    failure_class: str

    # 后端与整数规模（M4.3b）
    backend: str
    n_integer_variables: int

    # 基础负载诊断（M4.3a1）
    base_diagnostic_status: str
    base_diagnostic_solve_time_s: float
    base_shortfall_kwh: float
    candidate_check: dict = field(default_factory=dict)
    task_dispatch: TaskDispatch | None = field(default=None, repr=False)


def _empty_result(
    snapshot: SystemSnapshot, H: int, n_vars: int, n_cons: int, status: str,
    solve_time_s: float, failure_class: str,
    base_diag: BaseFeasibilityDiagnostic | None = None,
    backend: str = "lp", n_integer_variables: int = 0,
) -> LPPlanResult:
    n_task, n_group = len(snapshot.tasks), len(snapshot.group_work_capacity)
    zeros = [0.0] * H
    return LPPlanResult(
        solver_status=status,
        solve_time_s=solve_time_s,
        horizon_steps=H,
        n_variables=n_vars,
        n_constraints=n_cons,
        allocation=np.zeros((n_task, n_group, H)),
        business_shortfall_work=float(
            sum(t.remaining_work for t in snapshot.tasks)
        ),
        deadline_shortfall_work=0.0,
        p_idc_kw=list(zeros),
        p_grid_kw=list(zeros),
        pv_used_kw=list(zeros),
        wind_used_kw=list(zeros),
        charge_kw=list(zeros),
        discharge_kw=list(zeros),
        curtail_kw=list(zeros),
        soc_kwh=[float(snapshot.soc_kwh)] * (H + 1),
        electricity_cost_sgd=0.0,
        degradation_cost_sgd=0.0,
        business_shortfall_cost_sgd=0.0,
        deadline_shortfall_cost_sgd=0.0,
        total_objective_sgd=0.0,
        max_constraint_residual=0.0,
        residuals_by_constraint={},
        power_approximation_used=True,
        storage_relaxation_active=False,
        failure_class=failure_class,
        backend=backend,
        n_integer_variables=n_integer_variables,
        base_diagnostic_status=(base_diag.status if base_diag else "not_run"),
        base_diagnostic_solve_time_s=(base_diag.solve_time_s if base_diag else 0.0),
        base_shortfall_kwh=(base_diag.shortfall_kwh if base_diag else 0.0),
    )


@dataclass
class BaseFeasibilityDiagnostic:
    """基础负载专用可行性诊断结果（M4.3a1）。"""

    feasible: bool
    status: str
    solve_time_s: float
    shortfall_kwh: float
    # Native-reported outcome; an old ambiguous boolean is not infeasibility evidence.
    solver_status: str = "unproven"


@dataclass
class _BaseOnlyModel:
    c: np.ndarray
    a_eq: csr_matrix
    b_eq: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    n_vars: int


def _storage_energy_coefficients(snapshot: SystemSnapshot, dt: float) -> tuple[float, float]:
    eta_c, eta_d = snapshot.bess_charge_efficiency, snapshot.bess_discharge_efficiency
    if (not math.isfinite(dt) or dt <= 0.0
            or not all(math.isfinite(eta) and 0.0 < eta <= 1.0 for eta in (eta_c, eta_d))):
        raise ValueError("storage time and efficiencies must be finite and physically valid")
    charge, discharge = eta_c * dt, dt / eta_d
    if not all(math.isfinite(value) and value > 0.0 for value in (charge, discharge)):
        raise ValueError("storage energy coefficients must be representable and positive")
    return -charge, discharge


def _storage_action_power_scale(power: float) -> float:
    power = float(power)
    if not math.isfinite(power) or power < 0.0:
        raise ValueError("storage power limit must be finite and nonnegative")
    # A zero-power column is fixed to zero. Keep its previous unused scale;
    # every positive limit, however small, defines the actual signed action.
    scale = power if power > 0.0 else 1e-9
    if not math.isfinite(1.0 / scale):
        raise ValueError("storage action inverse power scale must be representable")
    return scale


def _base_only_lp(
    snapshot: SystemSnapshot, H: int, with_shortfall_slack: bool
) -> _BaseOnlyModel:
    """构建 base-only 模型：P_idc 固定为 base_idc_power，不含任何任务变量。

    `with_shortfall_slack=True` 时加入非负「未服务基础功率」松弛量并最小化其总能量（kWh），
    用于量化缺口；否则做纯可行性判定。
    """
    pf = snapshot.planning_forecast
    dt = float(snapshot.delta_t_hours)
    charge_coefficient, discharge_coefficient = _storage_energy_coefficients(snapshot, dt)

    off_pgrid, off_pv, off_wind = 0, H, 2 * H
    off_curtail, off_charge, off_discharge = 3 * H, 4 * H, 5 * H
    off_soc = 6 * H
    off_unserved = off_soc + (H + 1)
    n_vars = off_unserved + (H if with_shortfall_slack else 0)

    c = np.zeros(n_vars)
    if with_shortfall_slack:
        for k in range(H):
            c[off_unserved + k] = dt  # 最小化未服务基础能量（kWh）

    lb = np.full(n_vars, 0.0)
    ub = np.full(n_vars, np.inf)
    ub[off_pgrid:off_pgrid + H] = max(float(snapshot.access_limit_kw), 0.0)
    for k in range(H):
        ub[off_pv + k] = max(float(pf.pv[k]), 0.0)
        ub[off_wind + k] = max(float(pf.wind[k]), 0.0)
        ub[off_charge + k] = float(snapshot.bess_charge_power_max_kw)
        ub[off_discharge + k] = float(snapshot.bess_discharge_power_max_kw)
    lb[off_soc:off_soc + H + 1] = float(snapshot.soc_min_kwh)
    ub[off_soc:off_soc + H + 1] = float(snapshot.soc_max_kwh)
    rows: list[dict[int, float]] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add(row: dict[int, float], lo: float, hi: float) -> None:
        rows.append(row)
        lbs.append(lo)
        ubs.append(hi)

    for k in range(H):
        # 能量平衡（与主 LP / env 一致）：
        # P_grid + pv_used + wind_used + discharge (+ unserved) = P_idc + charge
        row = {
            off_pgrid + k: 1.0, off_pv + k: 1.0, off_wind + k: 1.0,
            off_discharge + k: 1.0, off_charge + k: -1.0,
        }
        const = float(pf.base_idc_power[k])
        if with_shortfall_slack:
            row[off_unserved + k] = 1.0
        add(row, const, const)
        # 弃电定义：curtail + pv_used + wind_used = pv + wind
        add(
            {off_curtail + k: 1.0, off_pv + k: 1.0, off_wind + k: 1.0},
            float(pf.pv[k]) + float(pf.wind[k]),
            float(pf.pv[k]) + float(pf.wind[k]),
        )
        # SOC 动态
        add(
            {
                off_soc + k + 1: 1.0, off_soc + k: -1.0,
                off_charge + k: charge_coefficient,
                off_discharge + k: discharge_coefficient,
            },
            0.0, 0.0,
        )
    add({off_soc: 1.0}, float(snapshot.soc_kwh), float(snapshot.soc_kwh))

    A_mat = lil_matrix((len(rows), n_vars))
    for r, row in enumerate(rows):
        for col, val in row.items():
            A_mat[r, col] = val
    return _BaseOnlyModel(
        c=c, a_eq=csr_matrix(A_mat), b_eq=np.array(ubs), lb=lb, ub=ub, n_vars=n_vars
    )


def diagnose_base_feasibility(
    snapshot: SystemSnapshot, *, time_limit_s: float | None = None
) -> BaseFeasibilityDiagnostic:
    """基础负载专用可行性诊断（M4.3a1 / M4.4a2）。

    用与主 LP **相同的物理约束**（接入、PV/wind 使用与弃电、充放电、SOC、效率、无反送电、
    能量平衡）判定「仅基础负载」是否可服务；不含任何任务变量、任务 slack 或未来真实任务。

    `time_limit_s` 为**诊断可用的剩余预算**：内部两次 LP **共享同一 deadline**，
    不会各自重新获得完整预算；任一次超时 → solver_status="time_limit"。
    只有原 base LP 明确报告 infeasible 才量化缺口；其他失败不能据此报 base_shortage。
    """
    import time

    _validate_time_limit_s(time_limit_s)
    H = int(snapshot.planning_horizon_steps)
    t0 = time.perf_counter()
    deadline = None if time_limit_s is None else _monotonic() + float(time_limit_s)

    def _remaining() -> float | None:
        if deadline is None:
            return None
        return max(deadline - _monotonic(), 0.0)

    def _lp_options() -> dict:
        rem = _remaining()
        return {} if rem is None else {"time_limit": float(rem)}

    if H <= 0:
        return BaseFeasibilityDiagnostic(True, "trivial_empty_horizon", 0.0, 0.0, SOLVER_OPTIMAL)

    rem0 = _remaining()
    if rem0 is not None and rem0 <= 0.0:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_not_started", 0.0, float("nan"), SOLVER_TIME_LIMIT)

    model = _base_only_lp(snapshot, H, with_shortfall_slack=False)
    options = _lp_options()
    if options.get("time_limit", np.inf) <= 0.0:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_time_limit", time.perf_counter() - t0,
            float("nan"), SOLVER_TIME_LIMIT)
    res = linprog(
        c=model.c, A_eq=model.a_eq, b_eq=model.b_eq,
        bounds=list(zip(model.lb, model.ub, strict=True)),
        method="highs", options=options,
    )
    native_status = int(getattr(res, "status", 4))
    if native_status == 0 and res.success:
        return BaseFeasibilityDiagnostic(
            True, str(res.message), time.perf_counter() - t0, 0.0, SOLVER_OPTIMAL
        )
    if native_status == 1:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_time_limit", time.perf_counter() - t0,
            float("nan"), SOLVER_TIME_LIMIT
        )
    if native_status != 2:
        return BaseFeasibilityDiagnostic(
            False, f"diagnostic_solver_failure ({res.message})", time.perf_counter() - t0,
            float("nan"), SOLVER_FAILURE)

    # 不可行：用松弛量量化最小未服务基础能量（kWh）——仍受同一 deadline 约束
    rem1 = _remaining()
    if rem1 is not None and rem1 <= 0.0:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_time_limit", time.perf_counter() - t0,
            float("nan"), SOLVER_TIME_LIMIT
        )
    model2 = _base_only_lp(snapshot, H, with_shortfall_slack=True)
    options = _lp_options()
    if options.get("time_limit", np.inf) <= 0.0:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_time_limit", time.perf_counter() - t0,
            float("nan"), SOLVER_TIME_LIMIT)
    res2 = linprog(
        c=model2.c, A_eq=model2.a_eq, b_eq=model2.b_eq,
        bounds=list(zip(model2.lb, model2.ub, strict=True)),
        method="highs", options=options,
    )
    if int(getattr(res2, "status", 4)) == 1:
        return BaseFeasibilityDiagnostic(
            False, "diagnostic_time_limit", time.perf_counter() - t0,
            float("nan"), SOLVER_TIME_LIMIT
        )
    shortfall = float(res2.fun) if res2.success else float("nan")
    status = (f"infeasible ({res.message})" if res2.success else
              f"infeasible ({res.message}); shortfall_quantification_failed ({res2.message})")
    return BaseFeasibilityDiagnostic(
        False, status, time.perf_counter() - t0, shortfall, SOLVER_INFEASIBLE)


def _add_core_constraints(
    add, snapshot, pf, *, H, n_task, n_group, dt, a, off, mutual_exclusion
) -> None:
    """H 步时间索引模型的核心约束（LP/MIP/投影共用，避免模型分叉）。

    含：功率定义、能量平衡、弃电定义、SOC 动力学与初值、储能互斥（可选）、
    逐任务速率、逐组容量、任务剩余工作 + business slack、期限 slack。
    """
    charge_coefficient, discharge_coefficient = _storage_energy_coefficients(snapshot, dt)
    current = snapshot.current_execution_power
    if current is not None:
        # This is the executed step's nonlinear physical majorant, independent
        # of the charging-only service reserve and the forecast power equality.
        row = {off['charge']: 1., off['discharge']: -1.}
        for g, coefficient in enumerate(current.group_power_coeff_kw_per_work):
            if coefficient:
                for i in range(n_task):
                    row[a(i, g, 0)] = coefficient
        headroom = math.fsum((snapshot.access_limit_kw, current.pv_available_kw,
                             current.wind_available_kw, -current.base_idc_power_kw))
        add(row, -np.inf, headroom, 'current_execution_power[0]')
    # 功率等式：P_idc[k] - sum_g coeff[g] * sum_i A = base_idc_power[k]
    for k in range(H):
        row = {off["pidc"] + k: 1.0}
        for g in range(n_group):
            coeff = float(snapshot.group_power_coeff_kw_per_work[g])
            if coeff:
                for i in range(n_task):
                    row[a(i, g, k)] = -coeff
        base_kw = float(pf.base_idc_power[k])
        add(row, base_kw, base_kw, f"power_definition[{k}]")

    # 能量平衡（与 env M3.5 一致）：P_grid + pv_used + wind_used + discharge = P_idc + charge
    # 注：弃电是**未被消费**的可再生，不得出现在需求侧（否则等于双重计数）。
    for k in range(H):
        row = {
            off["pgrid"] + k: 1.0, off["pv"] + k: 1.0, off["wind"] + k: 1.0,
            off["discharge"] + k: 1.0, off["pidc"] + k: -1.0, off["charge"] + k: -1.0,
        }
        add(row, 0.0, 0.0, f"energy_balance[{k}]")

    # 弃电定义：curtail[k] + pv_used[k] + wind_used[k] = pv[k] + wind[k]
    for k in range(H):
        row = {off["curtail"] + k: 1.0, off["pv"] + k: 1.0, off["wind"] + k: 1.0}
        avail = float(pf.pv[k]) + float(pf.wind[k])
        add(row, avail, avail, f"curtailment_definition[{k}]")

    # 储能动态：SOC[k+1] - SOC[k] - eta_c*dt*charge + (dt/eta_d)*discharge = 0
    for k in range(H):
        row = {
            off["soc"] + k + 1: 1.0, off["soc"] + k: -1.0,
            off["charge"] + k: charge_coefficient,
            off["discharge"] + k: discharge_coefficient,
        }
        add(row, 0.0, 0.0, f"soc_dynamics[{k}]")

    # 初始 SOC
    add({off["soc"]: 1.0}, float(snapshot.soc_kwh), float(snapshot.soc_kwh), "soc_initial")

    # 储能互斥（仅 MIP）：charge <= charge_max*z；discharge <= discharge_max*(1-z)
    if mutual_exclusion:
        charge_max = float(snapshot.bess_charge_power_max_kw)
        discharge_max = float(snapshot.bess_discharge_power_max_kw)
        for k in range(H):
            add(
                {off["charge"] + k: 1.0, off["z"] + k: -charge_max},
                -np.inf, 0.0, f"storage_excl_charge[{k}]",
            )
            add(
                {off["discharge"] + k: 1.0, off["z"] + k: discharge_max},
                -np.inf, discharge_max, f"storage_excl_discharge[{k}]",
            )

    # 每任务每步速率
    for i, task in enumerate(snapshot.tasks):
        rate = float(task.max_rate_work_per_step)
        for k in range(H):
            row = {a(i, g, k): 1.0 for g in range(n_group)}
            add(row, -np.inf, rate, f"task_rate[{i},{k}]")

    # 每组每步容量
    for g in range(n_group):
        cap = float(snapshot.group_work_capacity[g])
        for k in range(H):
            row = {a(i, g, k): 1.0 for i in range(n_task)}
            add(row, -np.inf, cap, f"group_capacity[{g},{k}]")

    # 每任务全时域剩余工作 + business slack
    for i, task in enumerate(snapshot.tasks):
        row = {off["bus"] + i: 1.0}
        for g in range(n_group):
            for k in range(H):
                row[a(i, g, k)] = 1.0
        remaining = float(task.remaining_work)
        add(row, remaining, remaining, f"business_balance[{i}]")

    # 期限：deadline 落在时域内的任务建 deadline slack
    for i, task in enumerate(snapshot.tasks):
        kd = int(task.deadline) - int(snapshot.step)
        if kd < 0:
            kd = 0
        if kd > H:
            kd = H
        if kd >= H:
            continue  # 期限在时域之外
        row = {off["dls"] + i: 1.0}
        for g in range(n_group):
            for k in range(kd):
                row[a(i, g, k)] = 1.0
        remaining = float(task.remaining_work)
        add(row, remaining, np.inf, f"deadline_balance[{i}]")


def solve_time_indexed_lp(
    snapshot: SystemSnapshot,
    *,
    business_penalty_sgd_per_work: float = BUSINESS_SHORTFALL_PENALTY_SGD_PER_WORK[0],
    deadline_penalty_sgd_per_work: float = DEADLINE_SHORTFALL_PENALTY_SGD_PER_WORK[0],
) -> LPPlanResult:
    """求解 H 步时间索引 **LP**（连续松弛）。

    仅作为**诊断与松弛下界**：允许同一时刻同时充放电，不得作为执行候选；
    可执行候选须用 `solve_time_indexed_mip`。
    """
    return _solve_time_indexed(
        snapshot, backend="lp", mutual_exclusion=False, time_limit_s=None,
        business_penalty_sgd_per_work=business_penalty_sgd_per_work,
        deadline_penalty_sgd_per_work=deadline_penalty_sgd_per_work,
    )


def solve_time_indexed_mip(
    snapshot: SystemSnapshot,
    *,
    time_limit_s: float | None = None,
    business_penalty_sgd_per_work: float = BUSINESS_SHORTFALL_PENALTY_SGD_PER_WORK[0],
    deadline_penalty_sgd_per_work: float = DEADLINE_SHORTFALL_PENALTY_SGD_PER_WORK[0],
) -> LPPlanResult:
    """求解 H 步时间索引 **MIP**：逐步强制储能充/放电互斥。

    每步 k 引入二元变量 `z[k]`：`z[k]=1` 允许充电（放电=0），`z[k]=0` 允许放电（充电=0）：
        charge[k]    <= charge_max    * z[k]
        discharge[k] <= discharge_max * (1 - z[k])
    因此 `charge[k] * discharge[k] == 0` 对每个 k 严格成立。

    这是**唯一允许在后续接线时作为执行候选**的规划后端。
    """
    return _solve_time_indexed(
        snapshot, backend="mip", mutual_exclusion=True, time_limit_s=time_limit_s,
        business_penalty_sgd_per_work=business_penalty_sgd_per_work,
        deadline_penalty_sgd_per_work=deadline_penalty_sgd_per_work,
    )


def _solve_time_indexed(
    snapshot: SystemSnapshot,
    *,
    backend: str,
    mutual_exclusion: bool,
    time_limit_s: float | None,
    business_penalty_sgd_per_work: float,
    deadline_penalty_sgd_per_work: float,
) -> LPPlanResult:
    """LP/MIP 共用的 H 步时间索引求解器。不可行/超时显式分类并返回零分配（不伪造完成）。"""
    import time

    _validate_time_limit_s(time_limit_s)
    t0 = time.perf_counter()
    deadline = None if time_limit_s is None else _monotonic() + float(time_limit_s)
    validate_snapshot(snapshot)
    H = int(snapshot.planning_horizon_steps)
    n_task = len(snapshot.tasks)
    n_group = len(snapshot.group_work_capacity)
    dt = float(snapshot.delta_t_hours)
    pf = snapshot.planning_forecast

    n_a = n_task * n_group * H

    def a(i: int, g: int, k: int) -> int:
        return (i * n_group + g) * H + k

    off_pidc = n_a
    off_pgrid = off_pidc + H
    off_pv = off_pgrid + H
    off_wind = off_pv + H
    off_curtail = off_wind + H
    off_charge = off_curtail + H
    off_discharge = off_charge + H
    off_soc = off_discharge + H
    off_bus = off_soc + (H + 1)
    off_dls = off_bus + n_task
    off_z = off_dls + n_task  # 储能互斥二元变量（仅 MIP 使用）
    n_z = H if mutual_exclusion else 0
    task_domain = TaskExecutionDomain(snapshot, off_z + n_z)
    n_vars = task_domain.n_variables

    c = np.zeros(n_vars)
    for k in range(H):
        c[off_pgrid + k] = dt * pf.price[k]
        c[off_charge + k] = dt * snapshot.bess_degradation_cost_per_kwh
        c[off_discharge + k] = dt * snapshot.bess_degradation_cost_per_kwh
    for i in range(n_task):
        c[off_bus + i] = business_penalty_sgd_per_work
        c[off_dls + i] = deadline_penalty_sgd_per_work

    lb = np.full(n_vars, 0.0)
    ub = np.full(n_vars, np.inf)
    lb[off_pidc:off_pidc + H] = -np.inf  # 由功率等式决定
    ub[off_pgrid:off_pgrid + H] = max(float(snapshot.access_limit_kw), 0.0)
    for k in range(H):
        ub[off_pv + k] = max(float(pf.pv[k]), 0.0)
        ub[off_wind + k] = max(float(pf.wind[k]), 0.0)
        ub[off_charge + k] = float(snapshot.bess_charge_power_max_kw)
        ub[off_discharge + k] = float(snapshot.bess_discharge_power_max_kw)
    lb[off_soc:off_soc + H + 1] = float(snapshot.soc_min_kwh)
    ub[off_soc:off_soc + H + 1] = float(snapshot.soc_max_kwh)
    if mutual_exclusion:
        lb[off_z:off_z + H] = 0.0
        ub[off_z:off_z + H] = 1.0

    rows: list[dict[int, float]] = []
    lbs: list[float] = []
    ubs: list[float] = []
    names: list[str] = []

    def add(row: dict[int, float], lo: float, hi: float, name: str) -> None:
        rows.append(row)
        lbs.append(lo)
        ubs.append(hi)
        names.append(name)

    _add_core_constraints(
        add, snapshot, pf, H=H, n_task=n_task, n_group=n_group, dt=dt, a=a,
        off={
            "pidc": off_pidc, "pgrid": off_pgrid, "pv": off_pv, "wind": off_wind,
            "curtail": off_curtail, "charge": off_charge, "discharge": off_discharge,
            "soc": off_soc, "bus": off_bus, "dls": off_dls, "z": off_z,
        },
        mutual_exclusion=mutual_exclusion,
    )

    task_domain.configure(lb, ub, add, a)

    A_mat = lil_matrix((len(rows), n_vars))
    for r, row in enumerate(rows):
        for col, val in row.items():
            A_mat[r, col] = val
    A_csr = csr_matrix(A_mat)

    # 拆分等式与不等式（linprog 接口）
    eq_idx, ub_idx, lb_idx = [], [], []
    for r in range(len(rows)):
        if np.isneginf(lbs[r]):
            ub_idx.append(r)
        elif np.isposinf(ubs[r]):
            lb_idx.append(r)
        else:
            eq_idx.append(r)
    a_eq = A_csr[eq_idx] if eq_idx else None
    b_eq = np.array([ubs[r] for r in eq_idx]) if eq_idx else None
    if ub_idx or lb_idx:
        blocks = []
        b_ub_list = []
        for r in ub_idx:
            blocks.append(A_csr[r])
            b_ub_list.append(ubs[r])
        for r in lb_idx:
            blocks.append(-A_csr[r])
            b_ub_list.append(-lbs[r])
        a_ub = csr_matrix(np.vstack([b.toarray() for b in blocks]))
        b_ub = np.array(b_ub_list)
    else:
        a_ub, b_ub = None, None

    def _remaining() -> float | None:
        if deadline is None:
            return None
        return max(deadline - _monotonic(), 0.0)

    if backend == "mip":
        from scipy.optimize import milp as _milp

        integrality = np.zeros(n_vars)
        integrality[off_z:off_z + H] = 1
        integrality[task_domain.offset:] = 1
        rem = _remaining()
        if rem is not None and rem <= 0.0:
            return _empty_result(
                snapshot, H, n_vars, len(rows), SOLVER_TIME_LIMIT,
                time.perf_counter() - t0, FAILURE_TIMEOUT,
                backend=backend, n_integer_variables=n_z + n_vars - task_domain.offset)
        # M5.4f：固定确定性选项（不改可行域与目标，只固定求解路径）
        options = deterministic_mip_options(time_limit_s=rem)
        res = _milp(
            c=c,
            constraints=[LinearConstraint(A_csr, np.array(lbs), np.array(ubs))],
            integrality=integrality,
            bounds=Bounds(lb=lb, ub=ub),
            options=options,
        )
    else:
        res = linprog(
            c=c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
            bounds=list(zip(lb, ub, strict=True)), method="highs",
        )
    solve_time = time.perf_counter() - t0

    # 结构化状态：optimal / time_limit / infeasible / solver_failure（不得包装成成功）
    status_code = int(getattr(res, "status", 4))
    if status_code == 0:
        solver_status = SOLVER_OPTIMAL
    elif status_code == 1:
        solver_status = SOLVER_TIME_LIMIT
    elif status_code == 2:
        solver_status = SOLVER_INFEASIBLE
    else:
        solver_status = SOLVER_FAILURE

    n_int = n_z + n_vars - task_domain.offset if backend == 'mip' else 0
    if solver_status != SOLVER_OPTIMAL:
        if solver_status == SOLVER_TIME_LIMIT:
            # 超时：立即返回零执行量 + 全部剩余业务缺口；
            # **不调用 diagnose_base_feasibility**（不得为失败分类再启动第二次求解），
            # 也不得使用超时 incumbent 作为结果。
            return _empty_result(
                snapshot, H, n_vars, len(rows), solver_status, solve_time,
                FAILURE_TIMEOUT, None,
                backend=backend, n_integer_variables=n_int,
            )
        base_diag = None
        failure = FAILURE_SOLVER_FAILURE
        if solver_status == SOLVER_INFEASIBLE:
            rem = _remaining()
            if rem is not None and rem <= 0.0:
                # 预算耗尽 → 不启动诊断，整体 timeout（不得误报 base_shortage）
                return _empty_result(
                    snapshot, H, n_vars, len(rows), SOLVER_TIME_LIMIT, solve_time,
                    FAILURE_TIMEOUT, None,
                    backend=backend, n_integer_variables=n_int,
                )
            base_diag = diagnose_base_feasibility(snapshot, time_limit_s=rem)
            if base_diag.solver_status == SOLVER_TIME_LIMIT:
                return _empty_result(
                    snapshot, H, n_vars, len(rows), SOLVER_TIME_LIMIT, solve_time,
                    FAILURE_TIMEOUT, base_diag,
                    backend=backend, n_integer_variables=n_int,
                )
            failure = (
                FAILURE_BASE_SHORTAGE if base_diag.solver_status == SOLVER_INFEASIBLE
                else FAILURE_SOLVER_FAILURE
            )
        return _empty_result(
            snapshot, H, n_vars, len(rows), solver_status, solve_time, failure,
            base_diag, backend=backend, n_integer_variables=n_int,
        )

    x = getattr(res, 'x', None)
    candidate_check = check_projection_candidate(
        x, lb, ub, integrality if backend == 'mip' else np.zeros(n_vars),
        A_csr, np.asarray(lbs), np.asarray(ubs))
    candidate_check = _with_task_execution_check(candidate_check, snapshot, x)
    if x is None or not candidate_check['passed']:
        rejected = _empty_result(snapshot, H, n_vars, len(rows), SOLVER_FAILURE, solve_time,
                                 FAILURE_SOLVER_FAILURE, backend=backend,
                                 n_integer_variables=n_int)
        rejected.candidate_check = candidate_check
        return rejected
    allocation = np.zeros((n_task, n_group, H))
    for i in range(n_task):
        for g in range(n_group):
            for k in range(H):
                allocation[i, g, k] = x[a(i, g, k)]

    p_idc = [float(x[off_pidc + k]) for k in range(H)]
    p_grid = [float(x[off_pgrid + k]) for k in range(H)]
    pv_used = [float(x[off_pv + k]) for k in range(H)]
    wind_used = [float(x[off_wind + k]) for k in range(H)]
    charge = [float(x[off_charge + k]) for k in range(H)]
    discharge = [float(x[off_discharge + k]) for k in range(H)]
    curtail = [float(x[off_curtail + k]) for k in range(H)]
    soc = [float(x[off_soc + k]) for k in range(H + 1)]
    business_slack = [float(x[off_bus + i]) for i in range(n_task)]
    deadline_slack = [float(x[off_dls + i]) for i in range(n_task)]

    electricity_cost = sum(
        p_grid[k] * dt * pf.price[k] for k in range(H)
    )
    degradation_cost = sum(
        (charge[k] + discharge[k]) * dt * snapshot.bess_degradation_cost_per_kwh
        for k in range(H)
    )
    business_cost = sum(business_slack) * business_penalty_sgd_per_work
    deadline_cost = sum(deadline_slack) * deadline_penalty_sgd_per_work

    ax = np.asarray(A_csr.dot(x)).ravel()
    residuals = {}
    for r, name in enumerate(names):
        value = float(ax[r])
        if np.isneginf(lbs[r]):
            residuals[name] = max(value - ubs[r], 0.0)
        elif np.isposinf(ubs[r]):
            residuals[name] = max(lbs[r] - value, 0.0)
        else:
            residuals[name] = abs(value - lbs[r])
    max_residual = max(residuals.values()) if residuals else 0.0

    storage_relaxation = any(
        c_k > _TOL and d_k > _TOL for c_k, d_k in zip(charge, discharge, strict=True)
    )
    total_business = float(sum(business_slack))
    total_deadline = float(sum(deadline_slack))
    if total_deadline > _TOL:
        failure = FAILURE_DEADLINE_SHORTFALL
    else:
        failure = FAILURE_NONE

    dispatch = None
    if backend == 'mip':
        storage = (discharge[0] / snapshot.bess_discharge_power_max_kw
                   if snapshot.bess_discharge_power_max_kw > 0. else 0.)
        storage -= (charge[0] / snapshot.bess_charge_power_max_kw
                    if snapshot.bess_charge_power_max_kw > 0. else 0.)
        try:
            dispatch = build_task_dispatch(snapshot, allocation.transpose(2, 0, 1),
                                           storage_action=float(storage))
        except ValueError as error:
            rejected = _empty_result(snapshot, H, n_vars, len(rows), SOLVER_FAILURE, solve_time,
                FAILURE_SOLVER_FAILURE, backend=backend, n_integer_variables=n_int)
            rejected.candidate_check = {**candidate_check, 'passed': False,
                                       'dispatch_error': str(error)}
            return rejected

    return LPPlanResult(
        solver_status=SOLVER_OPTIMAL,
        solve_time_s=solve_time,
        horizon_steps=H,
        n_variables=n_vars,
        n_constraints=len(rows),
        allocation=allocation,
        business_shortfall_work=total_business,
        deadline_shortfall_work=total_deadline,
        p_idc_kw=p_idc,
        p_grid_kw=p_grid,
        pv_used_kw=pv_used,
        wind_used_kw=wind_used,
        charge_kw=charge,
        discharge_kw=discharge,
        curtail_kw=curtail,
        soc_kwh=soc,
        electricity_cost_sgd=electricity_cost,
        degradation_cost_sgd=degradation_cost,
        business_shortfall_cost_sgd=business_cost,
        deadline_shortfall_cost_sgd=deadline_cost,
        total_objective_sgd=electricity_cost + degradation_cost + business_cost + deadline_cost,
        max_constraint_residual=max_residual,
        residuals_by_constraint=residuals,
        power_approximation_used=True,
        storage_relaxation_active=storage_relaxation,
        failure_class=failure,
        backend=backend,
        n_integer_variables=n_int,
        base_diagnostic_status="not_required_optimal",
        base_diagnostic_solve_time_s=0.0,
        base_shortfall_kwh=0.0,
        candidate_check=candidate_check, task_dispatch=dispatch,
    )


# --- M4.4a 原始动作最小偏移投影（两阶段，仅 MIP） ---

RAW_STAGE_B_TOL = 1e-6  # 阶段 B 的偏移容差（无量纲）


def check_projection_candidate(x, lb, ub, integrality, matrix, row_lb, row_ub):
    """Independent primal check, including ranged rows and integer variables."""
    arrays = [np.asarray(v) for v in (x, lb, ub, integrality, row_lb, row_ub)]
    if x is None or any(value.dtype.kind not in 'fiub' for value in arrays):
        return {"passed": False, "reason": "nonreal_or_missing_candidate_or_model"}
    x, lb, ub, integrality, row_lb, row_ub = arrays
    if (lb.ndim != 1 or ub.shape != lb.shape or integrality.shape != lb.shape
            or row_lb.ndim != 1 or row_ub.shape != row_lb.shape
            or getattr(matrix, 'shape', None) != (row_lb.size, lb.size)):
        return {"passed": False, "reason": "invalid_model_shape"}
    coefficients = np.asarray(matrix.data if issparse(matrix) else matrix)
    if (coefficients.dtype.kind not in 'fiub' or not np.all(np.isfinite(coefficients))
            or any(np.any(np.isnan(v)) for v in (lb, ub, row_lb, row_ub))
            or np.any(np.isposinf(lb)) or np.any(np.isneginf(ub))
            or np.any(np.isposinf(row_lb)) or np.any(np.isneginf(row_ub))
            or np.any(lb > ub) or np.any(row_lb > row_ub)
            or not np.all(np.isfinite(integrality))
            or not np.all(np.isin(integrality, (0, 1)))):
        return {"passed": False, "reason": "invalid_model_values_or_domain"}
    if x is None or np.shape(x) != np.shape(lb) or not np.all(np.isfinite(x)):
        return {"passed": False, "reason": "missing_shape_or_nonfinite"}
    bound = float(max(np.max(np.maximum(lb - x, 0.), initial=0.),
                      np.max(np.maximum(x - ub, 0.), initial=0.)))
    integers = np.asarray(x)[np.asarray(integrality) != 0]
    integer = float(np.max(np.abs(integers - np.rint(integers)), initial=0.))
    ax = np.asarray(matrix @ x).ravel()
    if not np.all(np.isfinite(ax)):
        return {"passed": False, "reason": "nonfinite_row_activity"}
    row = float(max(np.max(np.maximum(row_lb - ax, 0.), initial=0.),
                    np.max(np.maximum(ax - row_ub, 0.), initial=0.)))
    passed = bool(max(bound, integer, row) <= _TOL)
    return {"passed": passed, "reason": "certified" if passed else "primal_infeasible",
            "bound_residual": bound, "integer_residual": integer,
            "row_residual": row, "tolerance": _TOL}


@dataclass
class RawProjectionResult:
    """第 0 步原始动作投影结果（全部单位显式、可审计）。"""

    backend: str
    solver_status: str
    failure_class: str
    horizon_steps: int
    n_variables: int
    n_integer_variables: int
    n_constraints: int

    # 两阶段审计
    stage_a_status: str
    stage_b_status: str
    stage_a_solve_time_s: float
    stage_b_solve_time_s: float
    stage_a_objective: float
    stage_b_objective: float
    projection_offset: float

    # 诊断审计（M4.4a2）：not_run / not_started / diagnostic_time_limit / infeasible(...)
    diagnostic_status: str
    diagnostic_solve_time_s: float

    # 第 0 步 exec action
    exec_compute_actions: list[float]
    exec_storage_action: float

    # 业务缺口（work-units）
    business_gap_work: float
    deadline_shortfall_work: float

    # 逐时域解（供审计；功率为规划近似）
    allocation: np.ndarray
    charge_kw: list[float]
    discharge_kw: list[float]
    soc_kwh: list[float]
    residuals_by_constraint: dict[str, float]
    max_constraint_residual: float
    power_approximation_used: bool

    # M6-P1-F3-R1：**只读**审计导出——阶段 A 自身的第 0 步逐组 exec 动作。
    # 用于判定稀疏分配究竟产生于阶段 A 还是阶段 B；**不参与**任何求解语义。
    stage_a_exec_compute_actions: list[float] = field(default_factory=list)
    # 只读：阶段 A 自身解在**第 0 步**给每个任务的分配量（work-units）与其 deadline slack
    stage_a_task_step0_work: list[float] = field(default_factory=list)
    stage_a_deadline_slack: list[float] = field(default_factory=list)
    inventory_audit: dict = field(default_factory=dict)
    execution_source: str = "none"
    candidate_check: dict = field(default_factory=dict)
    task_dispatch: TaskDispatch | None = field(default=None, repr=False)


def _projection_empty(
    snapshot: SystemSnapshot, status: str, failure: str, audit: dict | None = None
) -> RawProjectionResult:
    """失败/timeout 结果：仍保留已知结构审计信息（不得用全 0 掩盖求解规模）。"""
    audit = audit or {}
    n_group = len(snapshot.group_work_capacity)
    H = int(snapshot.planning_horizon_steps)
    return RawProjectionResult(
        backend="mip", solver_status=status, failure_class=failure,
        horizon_steps=H,
        n_variables=int(audit.get("n_variables", 0)),
        n_integer_variables=int(audit.get("n_integer_variables", H)),
        n_constraints=int(audit.get("n_constraints", 0)),
        stage_a_status=str(audit.get("stage_a_status", status)),
        stage_b_status=str(audit.get("stage_b_status", "not_run")),
        stage_a_solve_time_s=float(audit.get("stage_a_solve_time_s", 0.0)),
        stage_b_solve_time_s=float(audit.get("stage_b_solve_time_s", 0.0)),
        stage_a_objective=0.0, stage_b_objective=0.0, projection_offset=0.0,
        diagnostic_status=str(audit.get("diagnostic_status", "not_run")),
        diagnostic_solve_time_s=float(audit.get("diagnostic_solve_time_s", 0.0)),
        exec_compute_actions=[0.0] * n_group, exec_storage_action=0.0,
        business_gap_work=float(sum(t.remaining_work for t in snapshot.tasks)),
        deadline_shortfall_work=0.0,
        allocation=np.zeros((len(snapshot.tasks), n_group, H)),
        charge_kw=[0.0] * H, discharge_kw=[0.0] * H,
        soc_kwh=[float(snapshot.soc_kwh)] * (H + 1),
        residuals_by_constraint={}, max_constraint_residual=0.0,
        power_approximation_used=True,
        inventory_audit=({"target_reachable": None, "band_reachable": None,
                         "target_gap_kwh": None, "band_gap_kwh": None,
                         "predicted_terminal_kwh": None, "status": "unproven",
                         "reachability_solve_time_s": 0.0,
                         **audit.get("inventory_audit", {})}
                        if isinstance(snapshot, InventorySnapshot) else {}),
    )


def _validate_raw(proposal, n_group: int) -> str | None:
    """raw proposal 维度/范围验证；返回失败原因或 None（合法）。合法时不得 clip。"""
    if len(proposal.compute_actions) != n_group:
        return f"compute_actions 维度 {len(proposal.compute_actions)} != 组数 {n_group}"
    if any((not np.isfinite(x) or x < 0.0 or x > 1.0) for x in proposal.compute_actions):
        return "compute_actions 存在超出 [0,1] 的取值"
    if not (-1.0 <= float(proposal.storage_action) <= 1.0):
        return f"storage_action {proposal.storage_action} 超出 [-1,1]"
    return None


def solve_time_indexed_mip_raw_projection(
    snapshot: SystemSnapshot,
    proposal,
    *,
    time_limit_s: float | None = None,
    business_penalty_sgd_per_work: float = BUSINESS_SHORTFALL_PENALTY_SGD_PER_WORK[0],
    deadline_penalty_sgd_per_work: float = DEADLINE_SHORTFALL_PENALTY_SGD_PER_WORK[0],
    stage_b_tolerance: float = RAW_STAGE_B_TOL,
) -> RawProjectionResult:
    """第 0 步原始动作最小偏移投影（两阶段确定性 MIP）。

    第 0 步映射（N = 组数）：
        u_g          = sum_i A[i,g,0] / group_work_capacity[g]      （capacity<=0 时 u_g=0）
        exec_storage = discharge[0]/discharge_max − charge[0]/charge_max   （>0 放电、<0 充电）

    投影目标（无量纲 L1）：
        offset = (1/N) * Σ_g |u_g − raw_compute_g| + |exec_storage − raw_storage|

    阶段 A：最小化 offset（不混入经济目标）；
    阶段 B：约束 offset <= 阶段A最优 + tolerance，再以规划经济/服务目标（SGD）确定性 tie-break。
    """
    import time

    _validate_time_limit_s(time_limit_s)
    model_build_started = time.perf_counter()
    call_deadline = (None if time_limit_s is None else _monotonic() + float(time_limit_s))
    inventory_enabled = isinstance(snapshot, InventorySnapshot)
    guard = snapshot.service_guard if isinstance(snapshot, InventorySnapshot) else None
    coupled = guard is not None and guard.version in (
        "arrived-service-reserve-v2", "arrived-service-reserve-v3")
    executor_consistent = guard is not None and guard.version == "arrived-service-reserve-v3"
    terminal = snapshot.terminal_inventory if isinstance(snapshot, InventorySnapshot) else None
    if (isinstance(stage_b_tolerance, (bool, np.bool_))
            or not isinstance(stage_b_tolerance, (int, float, np.integer, np.floating))
            or not np.isfinite(float(stage_b_tolerance)) or float(stage_b_tolerance) < 0.0):
        raise ValueError(
            f"stage_b_tolerance 必须是有限非负数，实际 {stage_b_tolerance!r}")
    if isinstance(snapshot, InventorySnapshot):
        validate_inventory_snapshot(snapshot)
    else:
        validate_snapshot(snapshot)
    H = int(snapshot.planning_horizon_steps)
    n_task = len(snapshot.tasks)
    n_group = len(snapshot.group_work_capacity)

    reason = _validate_raw(proposal, n_group)
    if reason is not None:
        return _projection_empty(snapshot, "invalid_proposal", FAILURE_PROPOSAL_INVALID)
    if H <= 0:
        return _projection_empty(snapshot, "optimal", FAILURE_NONE)

    dt = float(snapshot.delta_t_hours)
    pf = snapshot.planning_forecast
    raw_compute = [float(x) for x in proposal.compute_actions]
    raw_storage = float(proposal.storage_action)
    cap = [float(c) for c in snapshot.group_work_capacity]
    dmax = _storage_action_power_scale(float(snapshot.bess_discharge_power_max_kw))
    cmax = _storage_action_power_scale(float(snapshot.bess_charge_power_max_kw))

    n_a = n_task * n_group * H

    def a(i: int, g: int, k: int) -> int:
        return (i * n_group + g) * H + k

    off_pidc = n_a
    off_pgrid = off_pidc + H
    off_pv = off_pgrid + H
    off_wind = off_pv + H
    off_curtail = off_wind + H
    off_charge = off_curtail + H
    off_discharge = off_charge + H
    off_soc = off_discharge + H
    off_bus = off_soc + (H + 1)
    off_dls = off_bus + n_task
    off_z = off_dls + n_task
    off_d = off_z + H          # 逐组 |u_g - raw_compute_g|
    off_e = off_d + n_group    # |exec_storage - raw_storage|
    off_inventory_gap = off_e + 1
    off_aggregate_work = off_inventory_gap + (1 if inventory_enabled else 0)
    off_aggregate_backlog = off_aggregate_work + (H if coupled else 0)
    off_prefix = off_aggregate_backlog + (H + 1 if coupled else 0)
    off_aggregate_busy = off_prefix + (n_task if coupled and not executor_consistent else 0)
    task_domain = TaskExecutionDomain(snapshot, off_aggregate_busy + (H if coupled else 0))
    n_vars = task_domain.n_variables

    def _normalize_execution(v, lower, upper):
        return normalize_execution_witness(
            snapshot, v, lower, upper, task_domain=task_domain,
            power_offsets={'pgrid': off_pgrid, 'pv': off_pv, 'wind': off_wind,
                           'curtail': off_curtail, 'pidc': off_pidc,
                           'charge': off_charge, 'discharge': off_discharge},
            pv_available=pf.pv, wind_available=pf.wind,
            original_task_rows={'rows': rows, 'names': names, 'lower': lbs, 'upper': ubs})

    def _construct_primary_execution(v, lower, upper):
        candidate, audit = _normalize_execution(v, lower, upper)
        if candidate is not None and check_execution_candidate(snapshot, candidate)['passed']:
            return candidate, audit
        from planning.future_service_witness import construct_future_service_witness
        future, proof = construct_future_service_witness(
            snapshot, v if candidate is None else candidate, lower, upper, task_domain=task_domain)
        if candidate is not None:
            proof['prior_execution_construction'] = audit
        return future, proof

    # 经济/服务目标（阶段 B 的 tie-break，单位 SGD）
    c_econ = np.zeros(n_vars)
    for k in range(H):
        c_econ[off_pgrid + k] = dt * pf.price[k]
        c_econ[off_charge + k] = dt * snapshot.bess_degradation_cost_per_kwh
        c_econ[off_discharge + k] = dt * snapshot.bess_degradation_cost_per_kwh
    for i in range(n_task):
        c_econ[off_bus + i] = business_penalty_sgd_per_work
        c_econ[off_dls + i] = deadline_penalty_sgd_per_work

    # 阶段 A 目标：无量纲 L1 偏移
    c_off = np.zeros(n_vars)
    for g in range(n_group):
        c_off[off_d + g] = 1.0 / max(n_group, 1)
    c_off[off_e] = 1.0

    lb = np.full(n_vars, 0.0)
    ub = np.full(n_vars, np.inf)
    lb[off_pidc:off_pidc + H] = -np.inf
    ub[off_pgrid:off_pgrid + H] = max(float(snapshot.access_limit_kw), 0.0)
    for k in range(H):
        ub[off_pv + k] = max(float(pf.pv[k]), 0.0)
        ub[off_wind + k] = max(float(pf.wind[k]), 0.0)
        ub[off_charge + k] = float(snapshot.bess_charge_power_max_kw)
        ub[off_discharge + k] = float(snapshot.bess_discharge_power_max_kw)
    lb[off_soc:off_soc + H + 1] = float(snapshot.soc_min_kwh)
    ub[off_soc:off_soc + H + 1] = float(snapshot.soc_max_kwh)
    lb[off_z:off_z + H] = 0.0
    ub[off_z:off_z + H] = 1.0
    if coupled and guard is not None:
        ub[off_aggregate_work:off_aggregate_work + H] = sum(cap)
        ub[off_aggregate_work] = 0.
        ub[off_aggregate_backlog:off_aggregate_backlog + H + 1] = sum(
            guard.aggregate_arrival_work)
        ub[off_aggregate_backlog] = 0.
        ub[off_aggregate_backlog + H] = guard.aggregate_backlog_work[-1]
        known_rate_upper = sum(min(task.remaining_work, task.max_rate_work_per_step)
                               for task in snapshot.tasks)
        backlog_upper = 0.
        for k in range(H):
            available_work_upper = backlog_upper + guard.aggregate_arrival_work[k]
            ub[off_aggregate_work + k] = min(sum(cap), available_work_upper)
            backlog_upper = max(available_work_upper - max(sum(cap) - known_rate_upper, 0.), 0.)
            ub[off_aggregate_backlog + k + 1] = min(
                ub[off_aggregate_backlog + k + 1], backlog_upper)
            ub[off_aggregate_busy + k] = int(backlog_upper > 0.)
        for i, task in enumerate(snapshot.tasks):
            if not executor_consistent:
                ub[off_prefix + i] = int(
                    min(task.remaining_work, task.max_rate_work_per_step) > 0.)
            ub[off_bus + i] = max(
                task.remaining_work - guard.known_service_required_end_work[i], 0.)
            ub[off_dls + i] = max(
                task.remaining_work - guard.known_service_required_due_work[i], 0.)

    rows: list[Mapping[int, float]] = []
    lbs: list[float] = []
    ubs: list[float] = []
    names: list[str] = []

    def add(row: Mapping[int, float], lo: float, hi: float, name: str) -> None:
        rows.append(row)
        lbs.append(lo)
        ubs.append(hi)
        names.append(name)

    _add_core_constraints(
        add, snapshot, pf, H=H, n_task=n_task, n_group=n_group, dt=dt, a=a,
        off={
            "pidc": off_pidc, "pgrid": off_pgrid, "pv": off_pv, "wind": off_wind,
            "curtail": off_curtail, "charge": off_charge, "discharge": off_discharge,
            "soc": off_soc, "bus": off_bus, "dls": off_dls, "z": off_z,
        },
        mutual_exclusion=True,
    )

    coupled_charge_upper: list[float] = []
    coupled_aggregate_lower: list[float] = []
    if inventory_enabled and terminal is not None:
        if guard is not None:
            if not coupled:
                for k, limit in enumerate(guard.charge_limits_kw):
                    ub[off_charge + k] = min(ub[off_charge + k], limit)
            else:
                for k in range(H):
                    coefficient = guard.reserve_power_coefficients_kw_per_work[k]
                    aggregate_coefficient = max(coefficient)
                    # Forecast work is a reservation only: conserve its queue,
                    # share physical compute capacity, retain unavoidable backlog.
                    add({off_aggregate_backlog + k + 1: 1.,
                         off_aggregate_backlog + k: -1., off_aggregate_work + k: 1.},
                        guard.aggregate_arrival_work[k], guard.aggregate_arrival_work[k],
                        f"aggregate_backlog_balance[{k}]")
                    capacity_row = {off_aggregate_work + k: 1.}
                    reserve_row = {off_charge + k: 1.,
                                   off_aggregate_work + k: aggregate_coefficient}
                    for g in range(n_group):
                        for i in range(n_task):
                            capacity_row[a(i, g, k)] = 1.
                            reserve_row[a(i, g, k)] = coefficient[g]
                    add(capacity_row, -np.inf, sum(cap), f"aggregate_shared_capacity[{k}]")
                    add({off_aggregate_backlog + k + 1: 1.,
                         off_aggregate_busy + k: -sum(guard.aggregate_arrival_work)},
                        -np.inf, 0., f"aggregate_backlog_nonempty[{k}]")
                    greedy_row = {**capacity_row, off_aggregate_busy + k: -sum(cap)}
                    add(greedy_row, 0., np.inf, f"aggregate_earliest_processing[{k}]")
                    headroom = max(snapshot.access_limit_kw - guard.reserve_base_power_kw[k], 0.)
                    big_m = cmax + sum(c * w for c, w in zip(coefficient, cap, strict=True))
                    big_m += aggregate_coefficient * sum(cap)
                    # Only charging invokes the zero-renewable reserve. Storage
                    # exclusion and the original physical constraints stay intact.
                    reserve_row[off_z + k] = big_m
                    encoded_upper = headroom + big_m
                    add(reserve_row, -np.inf, encoded_upper,
                        f"schedule_coupled_charging_reserve[{k}]")
                    from planning.numeric_contract import (
                        aggregate_service_floor,
                        coupled_charge_domain_upper,
                    )
                    # z=0 already forces charge=0. For z=1 the ORIGINAL reserve
                    # row bounds charging by network headroom minus nonnegative
                    # service power. The original k=0 total work floor gives a
                    # safe known-service minimum. The ORIGINAL queue balance
                    # and already encoded backlog bounds also force aggregate
                    # service, including future slots. This is not guessed work.
                    minimum_power = (min(coefficient) * sum(guard.group_work_floor)
                                     if k == 0 else 0.)
                    minimum_aggregate = aggregate_service_floor(
                        lb[off_aggregate_backlog + k], guard.aggregate_arrival_work[k],
                        ub[off_aggregate_backlog + k + 1])
                    aggregate_power = max(float(np.nextafter(
                        aggregate_coefficient * minimum_aggregate, -np.inf)), 0.)
                    minimum_power = math.fsum([minimum_power, aggregate_power])
                    minimum_power = max(float(np.nextafter(minimum_power, -np.inf)), 0.)
                    tight_charge = coupled_charge_domain_upper(
                        ub[off_charge + k], encoded_upper - big_m, minimum_power)
                    ub[off_charge + k] = min(ub[off_charge + k], tight_charge)
                    coupled_charge_upper.append(tight_charge)
                    coupled_aggregate_lower.append(minimum_aggregate)
                    # Keep the hardware exclusion AND the original reserve row;
                    # this is an integer-equivalent cut, a tighter LP relaxation.
                    add({off_charge + k: 1., off_z + k: -tight_charge}, -np.inf, 0.,
                        f"storage_excl_charge_derived[{k}]")
                if not executor_consistent:
                    previous = None
                    for i in guard.known_service_order:
                        demand = min(snapshot.tasks[i].remaining_work,
                                     snapshot.tasks[i].max_rate_work_per_step)
                        if demand <= 0.:
                            continue
                        row = {a(i, g, 0): 1. for g in range(n_group)}
                        row[off_prefix + i] = -demand
                        add(row, -np.inf, 0., f"executor_prefix_active[{i}]")
                        if previous is not None:
                            j, preceding = previous
                            row = {a(j, g, 0): 1. for g in range(n_group)}
                            row[off_prefix + i] = -preceding
                            add(row, 0., np.inf, f"executor_prefix_preceding[{i}]")
                        previous = (i, demand)
            if coupled and guard is not None:
                add({a(i, g, 0): 1. for i in range(n_task) for g in range(n_group)},
                    sum(guard.group_work_floor), np.inf, "arrived_service_prefix_floor")
            else:
                for g, work in enumerate(guard.group_work_floor):
                    add({a(i, g, 0): 1.0 for i in range(n_task)}, work, np.inf,
                        f"arrived_service_floor[{g}]")
        add({off_inventory_gap: 1.0, off_soc + H: -1.0},
            -terminal.target_kwh, np.inf, "terminal_gap_below")
        add({off_inventory_gap: 1.0, off_soc + H: 1.0},
            terminal.target_kwh, np.inf, "terminal_gap_above")

    # Complete task support is shared with the standalone LP/MIP. The old
    # greedy full-rate prefix is not equivalent to the hard running-job allocator.
    task_domain.configure(lb, ub, add, a, prefix_factory=lambda i, steps, column, coefficient:
        _FinishedTaskPrefixRow(_GroupPrefixRow(i, n_group, H, steps), column, coefficient))
    current_task_lower = [0.] * n_task
    if executor_consistent and guard is not None:
        from planning.service_guard import service_progress_bounds
        for i, task in enumerate(snapshot.tasks):
            due = max(0, min(H, task.deadline - snapshot.step))
            for k in range(H):
                cumulative = _GroupPrefixRow(i, n_group, H, k+1)
                lower, upper = service_progress_bounds(
                    task.remaining_work, task.max_rate_work_per_step,
                    guard.known_service_required_end_work[i],
                    guard.known_service_required_due_work[i], H, due, k)
                if k == 0:
                    current_task_lower[i] = lower
                add(cumulative, lower, upper, f"known_service_progress_bounds[{i},{k}]")
                if guard.known_service_required_due_work[i] >= task.remaining_work and k >= due:
                    for g in range(n_group):
                        ub[a(i, g, k)] = 0.

    task_domain.normalize_zero_service_selectors(ub, a)
    if executor_consistent and guard is not None:
        completion_steps = {
            i: max(0, min(H, snapshot.tasks[i].deadline - snapshot.step))
            for i in task_domain.continuous
            if (guard.known_service_required_due_work[i] >= snapshot.tasks[i].remaining_work
                and snapshot.tasks[i].deadline > snapshot.step)
        }
        task_domain.normalize_required_completion_tail(
            lb, ub, a, completion_steps=completion_steps)
        if 'arrived_service_prefix_floor' in names:
            current_domain = task_domain.strengthen_current_group_domain(
                lb, ub, add, a,
                total_lower=lbs[names.index('arrived_service_prefix_floor')],
                task_lower=current_task_lower)
        else:
            current_domain = None
    else:
        current_domain = None

    # 投影绝对值线性化：d_g >= |u_g - raw_g|（cap<=0 时 u_g=0）
    for g in range(n_group):
        row_ge = {off_d + g: 1.0}
        row_le = {off_d + g: 1.0}
        if cap[g] > 0.0:
            inv = 1.0 / cap[g]
            for i in range(n_task):
                row_ge[a(i, g, 0)] = -inv
                row_le[a(i, g, 0)] = inv
        add(row_ge, -raw_compute[g], np.inf, f"proj_ge[{g}]")
        add(row_le, raw_compute[g], np.inf, f"proj_le[{g}]")

    # e >= |exec_storage - raw_storage|
    add(
        {off_e: 1.0, off_discharge: -1.0 / dmax, off_charge: 1.0 / cmax},
        -raw_storage, np.inf, "proj_ge_storage",
    )
    add(
        {off_e: 1.0, off_discharge: 1.0 / dmax, off_charge: -1.0 / cmax},
        raw_storage, np.inf, "proj_le_storage",
    )

    if inventory_enabled:
        A_csr = _sparse_rows(rows, n_vars)
    else:
        row_mat = lil_matrix((len(rows), n_vars))
        for r, source_row in enumerate(rows):
            for col, val in source_row.items():
                row_mat[r, col] = val
        A_csr = csr_matrix(row_mat)
    bounds_vec = Bounds(lb=lb, ub=ub)
    storage_modes = (range(off_z, off_z + H), range(off_charge, off_charge + H),
                     range(off_discharge, off_discharge + H))
    def storage_requirements():
        return (snapshot.soc_kwh < bounds_vec.lb[off_soc + H],
                snapshot.soc_kwh > bounds_vec.ub[off_soc + H])
    def storage_required_power():
        from planning.numeric_contract import inventory_mode_cover
        requirement = inventory_mode_cover(
            snapshot.soc_kwh, bounds_vec.lb[off_soc + H], bounds_vec.ub[off_soc + H],
            dt, snapshot.bess_charge_efficiency, snapshot.bess_discharge_efficiency,
            bounds_vec.ub[off_charge:off_charge + H],
            bounds_vec.ub[off_discharge:off_discharge + H])
        return requirement['charge_required_kw'], requirement['discharge_required_kw']
    integrality = np.zeros(n_vars)
    integrality[off_z:off_z + H] = 1
    if coupled and guard is not None:
        if not executor_consistent:
            integrality[off_prefix:off_prefix + n_task] = 1
        integrality[off_aggregate_busy:off_aggregate_busy + H] = 1
    integrality[task_domain.offset:] = 1
    # 全局 deadline：阶段 A 与 B 共享同一次调用的总预算
    deadline = call_deadline

    def _remaining() -> float | None:
        if deadline is None:
            return None
        return max(deadline - _monotonic(), 0.0)

    def _options(*, stage_b: bool = False, primary: bool = False) -> dict:
        # M5.4g：阶段 A/B 也必须走同一份确定性选项构造。
        # **只替换 options 构造**：time_limit 仍来自上面这个共享 deadline 的剩余预算，
        # remaining-budget 算法未变；不触碰目标、约束、边界。
        options = deterministic_mip_options(time_limit_s=_remaining())
        if inventory_enabled:
            # Two recorded seed1 inputs expose near-zero charging-mode integers
            # at 1e-8/1e-9 and an offset bound infeasible for B. Both stages at
            # 1e-10 solve these inputs with zero integer residual; tightening B
            # alone cannot correct A's inaccurate offset witness.
            # Keep all physical/offset bounds and the shared deadline unchanged.
            tolerance = INVENTORY_SOLVER_FEASIBILITY_TOLERANCE
            options.update(mip_feasibility_tolerance=tolerance,
                           primal_feasibility_tolerance=tolerance,
                           dual_feasibility_tolerance=tolerance)
            if primary:
                # An economic relative MIP gap is not a certificate for the
                # absolute 1e-6 lexicographic bound of the subsequent stage.
                options.update(mip_rel_gap=0., mip_abs_gap=0.)
            if stage_b:
                # The current conserved-service/essential-mode domain passes
                # the historical 7584 input with native presolve enabled. The
                # 3072 input has a certified A witness but the disabled native
                # path reports B infeasible. Freeze ONE path for all inputs;
                # all original rows/bounds/objectives and deadline remain.
                options['presolve'] = INVENTORY_STAGE_B_PRESOLVE
        return options

    offset_row = {**{off_d + g: 1.0 / max(n_group, 1) for g in range(n_group)}, off_e: 1.0}
    _audit: dict = {
        "n_variables": n_vars, "n_integer_variables": int(np.count_nonzero(integrality)),
        "n_constraints": len(rows) + 1,
    }

    def _status(res) -> str:
        code = int(getattr(res, "status", 4))
        return (
            SOLVER_OPTIMAL if code == 0
            else SOLVER_TIME_LIMIT if code == 1
            else SOLVER_INFEASIBLE if code == 2
            else SOLVER_FAILURE
        )

    # --- 阶段 A：最小化原始动作偏移 ---
    from scipy.optimize import milp as _milp

    model_build_time_s = time.perf_counter() - model_build_started
    inventory_audit: dict = {
        'stage_a_mip_node_count': None, 'stage_b_mip_node_count': None,
        'stage_a_message': None, 'stage_b_message': None,
    }
    if current_domain is not None:
        inventory_audit['current_service_group_domain'] = current_domain
    if coupled_charge_upper:
        inventory_audit['coupled_charge_domain_upper_kw'] = coupled_charge_upper
        inventory_audit['coupled_aggregate_service_lower_work'] = coupled_aggregate_lower
    inventory_witness = None
    if inventory_enabled:
        _audit['inventory_audit'] = inventory_audit
    if inventory_enabled and terminal is not None:
        rem = _remaining()
        if rem is not None and rem <= 0:
            return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT, {
                **_audit, "stage_a_status": "not_run",
                "inventory_audit": {"timeout_phase": "model_assembly"},
            })
        c_inventory = np.zeros(n_vars)
        c_inventory[off_inventory_gap] = 1.0
        t_inventory = time.perf_counter()
        certificate = (_base_only_terminal_certificate(snapshot)
                       if isinstance(snapshot, InventorySnapshot) else None)
        certified_x = None
        witness = None
        mixed_inventory_proof = {'verified': False}
        if certificate is not None:
            witness = np.zeros(n_vars)
            if guard is not None:
                for i in range(n_task):
                    for g in range(n_group):
                        if coupled and guard is not None:
                            for k in range(H):
                                witness[a(i, g, k)] = guard.known_service_allocation[k][i][g]
                        else:
                            witness[a(i, g, 0)] = guard.current_allocation[i][g]
            if coupled and guard is not None:
                witness[off_aggregate_work:off_aggregate_work + H] = guard.aggregate_service_work
                witness[off_aggregate_backlog:off_aggregate_backlog + H + 1] = (
                    guard.aggregate_backlog_work)
                for k in range(H):
                    witness[off_aggregate_busy + k] = int(
                        guard.aggregate_backlog_work[k + 1] > 0.)
                for i in ([] if executor_consistent else range(n_task)):
                    witness[off_prefix + i] = int(sum(
                        guard.known_service_allocation[0][i]) > 0.)
            task_domain.fill_witness(witness)
            witness[off_soc:off_soc + H + 1] = certificate["energy_kwh"]
            witness[off_charge:off_charge + H] = certificate["charge_kw"]
            witness[off_discharge:off_discharge + H] = certificate["discharge_kw"]
            for k in range(H):
                task_power = sum(snapshot.group_power_coeff_kw_per_work[g]
                                 * sum(witness[a(i, g, k)] for i in range(n_task))
                                 for g in range(n_group))
                idc_power = pf.base_idc_power[k] + task_power
                demand = (idc_power + certificate["charge_kw"][k]
                          - certificate["discharge_kw"][k])
                pv_used = min(pf.pv[k], max(demand, 0.))
                wind_used = min(pf.wind[k], max(demand - pv_used, 0.))
                witness[off_pidc + k] = idc_power
                witness[off_pgrid + k] = demand - pv_used - wind_used
                witness[off_pv + k], witness[off_wind + k] = pv_used, wind_used
                witness[off_curtail + k] = pf.pv[k] + pf.wind[k] - pv_used - wind_used
                witness[off_z + k] = int(certificate["charge_kw"][k] > 0)
            for i, task in enumerate(snapshot.tasks):
                witness[off_bus + i] = task.remaining_work - sum(
                    witness[a(i, g, k)] for g in range(n_group) for k in range(H))
                due = max(0, min(H, task.deadline - snapshot.step))
                witness[off_dls + i] = max(task.remaining_work - sum(
                    witness[a(i, g, k)] for g in range(n_group) for k in range(due)), 0.)
            witness[off_d:off_d + n_group] = [
                abs(sum(witness[a(i, g, 0)] for i in range(n_task)) / cap[g]
                    - raw_compute[g]) if cap[g] > 0 else abs(raw_compute[g])
                for g in range(n_group)]
            witness[off_e] = abs(witness[off_discharge] / dmax
                                     - witness[off_charge] / cmax - raw_storage)
            lhs = A_csr @ witness
            # Check ALL actual constraints/bounds, rather than trusting a relaxed
            # interval model. 1e-8 covers floating arithmetic, below physics 1e-6.
            if (np.all(lhs >= np.array(lbs) - 1e-8)
                    and np.all(lhs <= np.array(ubs) + 1e-8)
                    and np.all(witness >= lb - 1e-8)
                    and np.all(witness <= ub + 1e-8)):
                certified_x = witness
        if certified_x is None and witness is not None:
            certified_x, mixed_inventory_proof = propose_mixed_current_witness(
                snapshot=snapshot, proposal=proposal, template=witness,
                bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
                row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
                task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance)
            inventory_audit['mixed_current_inventory_candidate'] = mixed_inventory_proof
        reachability_method = "mip"
        if certified_x is not None:
            from types import SimpleNamespace
            # Feasible objective 0 + global nonnegative gap bound proves optimality.
            res_inventory = SimpleNamespace(status=0, x=certified_x)
            reachability_method = ("complete_service_zero_gap_certificate" if coupled else
                                   "arrived_service_zero_gap_certificate" if guard is not None
                                   else "base_only_zero_gap_certificate")
            if mixed_inventory_proof['verified']:
                reachability_method = 'mixed_current_zero_gap_certificate'
        else:
            rem = _remaining()
            if rem is not None and rem <= 0:
                return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT, {
                    **_audit, "stage_a_status": "not_run",
                    "inventory_audit": {"timeout_phase": "inventory_certificate"},
                })
            inventory_native = compact_zero_fixed_columns(
                c_inventory, A_csr, integrality, bounds_vec)
            inventory_audit['reachability_native_columns'] = inventory_native.audit
            from planning.fixed_zero_columns import strip_vacuous_native_rows
            inventory_native_rows = strip_vacuous_native_rows(
                inventory_native.matrix, np.array(lbs), np.array(ubs))
            inventory_audit['reachability_native_rows'] = inventory_native_rows.audit
            inventory_options = _options(primary=True)
            rem = inventory_options.get('time_limit')
            if rem is not None and rem <= 0.:
                inventory_audit['timeout_phase'] = 'inventory_native_preparation'
                return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
                                         {**_audit, 'stage_a_status': 'not_run'})
            res_inventory = _milp(
                c=inventory_native.objective,
                constraints=[LinearConstraint(inventory_native_rows.matrix,
                                              inventory_native_rows.lower,
                                              inventory_native_rows.upper)],
                integrality=inventory_native.integrality, bounds=inventory_native.bounds,
                options=inventory_options,
            )
            try:
                res_inventory.x = inventory_native.expand(res_inventory.x)
            except (TypeError, ValueError) as error:
                inventory_audit['native_candidate_error'] = {
                    'stage': 'inventory', 'reason': str(error)}
                return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                         {**_audit, 'stage_a_status': 'not_run'})
        elapsed_inventory = time.perf_counter() - t_inventory
        inventory_status = _status(res_inventory)
        if inventory_status != SOLVER_OPTIMAL:
            failure = (FAILURE_TIMEOUT if inventory_status == SOLVER_TIME_LIMIT
                       else FAILURE_SOLVER_FAILURE)
            result = _projection_empty(snapshot, inventory_status, failure, {
                **_audit, "stage_a_status": "not_run",
            })
            result.inventory_audit.update(
                status="unproven", reachability_solve_time_s=elapsed_inventory,
                **({"timeout_phase": "inventory_reachability"}
                   if inventory_status == SOLVER_TIME_LIMIT else {}))
            return result
        from planning.numeric_contract import certify_or_polish_witness
        inventory_witness, inventory_certificate = certify_or_polish_witness(
            res_inventory.x, lb, ub, integrality, A_csr, np.array(lbs), np.array(ubs),
            objective=c_inventory, remaining=_remaining, storage_modes=storage_modes,
            storage_requirements=storage_requirements(),
            storage_required_power=storage_required_power(),
            witness_validator=lambda v: check_task_execution_candidate(snapshot, v),
            witness_normalizer=lambda v: _normalize_execution(v, lb, ub))
        elapsed_inventory = time.perf_counter() - t_inventory
        if inventory_witness is None:
            return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE, {
                **_audit, "stage_a_status": "not_run",
                "inventory_audit": {"reachability_witness": inventory_certificate}})
        task_check = check_task_execution_candidate(snapshot, inventory_witness)
        inventory_audit['reachability_task_execution'] = task_check
        if not task_check['passed']:
            return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE, {
                **_audit, 'stage_a_status': 'not_run',
                'inventory_audit': {**inventory_audit,
                                    'reachability_witness': inventory_certificate}})
        from planning.numeric_contract import PRIMAL_WITNESS_TOLERANCE, certify_primary_objective
        if reachability_method == 'mip':
            objective_reference = res_inventory
            bound_source = 'native_dual_bound'
        else:
            from types import SimpleNamespace
            # A feasible zero-gap construction and the ORIGINAL gap >= 0
            # domain provide the mathematical bound; this is not native output.
            objective_reference = SimpleNamespace(fun=0., mip_dual_bound=0.)
            bound_source = 'original_nonnegative_gap_variable'
        inventory_objective_certificate = certify_primary_objective(
            objective_reference, inventory_witness, c_inventory,
            tolerance=PRIMAL_WITNESS_TOLERANCE)
        inventory_objective_certificate['bound_source'] = bound_source
        inventory_audit['reachability_objective_certificate'] = inventory_objective_certificate
        elapsed_inventory = time.perf_counter() - t_inventory
        if not inventory_objective_certificate['passed']:
            return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE, {
                **_audit, "stage_a_status": "not_run",
                "inventory_audit": {**inventory_audit,
                                    "reachability_witness": inventory_certificate,
                                    "reachability_solve_time_s": elapsed_inventory}})
        res_inventory.x = inventory_witness
        minimum_gap = max(float(res_inventory.x[off_inventory_gap]), 0.0)
        # Preserve the measured gap, including sub-micro-kWh positive deficits.
        # Rounding it to zero can make A infeasible at an attained capacity bound.
        # Bind the terminal energy directly; constraining a tiny auxiliary gap
        # upper bound causes an observed HiGHS presolve infeasibility at t=43.
        bounds_vec.lb[off_soc + H] = max(
            float(snapshot.soc_min_kwh), terminal.target_kwh - minimum_gap
            - (1e-7 if minimum_gap > 0 else 0))
        bounds_vec.ub[off_soc + H] = min(
            float(snapshot.soc_max_kwh), terminal.target_kwh + minimum_gap
            + (1e-7 if minimum_gap > 0 else 0))
        attainable = float(res_inventory.x[off_soc + H])
        band_gap = max(terminal.lower_kwh - attainable, attainable - terminal.upper_kwh, 0.0)
        inventory_audit = {
            **inventory_audit,
            "model_build_time_s": model_build_time_s,
            "version": terminal.version, "episode_end_step": terminal.episode_end_step,
            "remaining_steps": terminal.remaining_steps, "target_kwh": terminal.target_kwh,
            "lower_kwh": terminal.lower_kwh, "upper_kwh": terminal.upper_kwh,
            "target_reachable": bool(minimum_gap <= 1e-6),
            "band_reachable": bool(band_gap <= 1e-6),
            "target_gap_kwh": minimum_gap, "band_gap_kwh": float(band_gap),
            "reachability_solve_time_s": elapsed_inventory,
            "reachability_method": reachability_method,
            "reachability_witness": inventory_certificate,
            "reachability_scope": "registered planning assumptions; not realized physical proof",
            "physical_unreachability_proven": False,
            "service_guard": (guard.model_dump()
                              if guard is not None else None),
            "known_service_compatible": (guard.known_service_shortfall_work <= 1e-6
                                         if coupled and guard is not None else None),
            "inventory_numerical_allowance_kwh": 1e-7,
            "status": "target_reachable" if minimum_gap <= 1e-6 else "target_unreachable",
        }
        if coupled_charge_upper:
            inventory_audit['coupled_charge_domain_upper_kw'] = coupled_charge_upper
            inventory_audit['coupled_aggregate_service_lower_work'] = coupled_aggregate_lower
        from planning.numeric_contract import inventory_mode_cover
        cover = inventory_mode_cover(
            snapshot.soc_kwh, bounds_vec.lb[off_soc + H], bounds_vec.ub[off_soc + H],
            dt, snapshot.bess_charge_efficiency, snapshot.bess_discharge_efficiency,
            bounds_vec.ub[off_charge:off_charge + H],
            bounds_vec.ub[off_discharge:off_discharge + H])
        inventory_audit['inventory_mode_cover'] = cover
        for k in cover['essential_charge_modes']:
            bounds_vec.lb[off_z + k] = max(bounds_vec.lb[off_z + k], 1.)
        for k in cover['essential_discharge_modes']:
            bounds_vec.ub[off_z + k] = min(bounds_vec.ub[off_z + k], 0.)
        for key, lower, upper in (
                ('charge', 1., np.inf),
                ('discharge', -np.inf, cover['discharge_mode_upper'])):
            if cover[key+'_required_kw'] > 0.:
                row = {off_z + k: w for k, w in enumerate(cover[key+'_weights']) if w > 0.}
                add(row, lower, upper, f'inventory_{key}_mode_cover')
                A_csr = _append_sparse_row(A_csr, row)
        _audit['n_constraints'] = len(rows) + 1
        if H == 1:
            from planning.numeric_contract import one_step_storage_bounds
            tail_bounds = one_step_storage_bounds(
                snapshot.soc_kwh, bounds_vec.lb[off_soc + 1], bounds_vec.ub[off_soc + 1],
                dt, snapshot.bess_charge_efficiency, snapshot.bess_discharge_efficiency)
            # These bounds follow from the original balance, terminal interval
            # and binary exclusion. Avoid fragile MIP propagation of a tiny SOC
            # difference; keep the actual nonzero power, rows and objective.
            bounds_vec.lb[off_charge] = max(bounds_vec.lb[off_charge],
                                            tail_bounds['charge_lower_kw'])
            bounds_vec.ub[off_charge] = min(bounds_vec.ub[off_charge],
                                            tail_bounds['charge_upper_kw'])
            bounds_vec.lb[off_discharge] = max(bounds_vec.lb[off_discharge],
                                               tail_bounds['discharge_lower_kw'])
            bounds_vec.ub[off_discharge] = min(bounds_vec.ub[off_discharge],
                                               tail_bounds['discharge_upper_kw'])
            bounds_vec.lb[off_z] = max(bounds_vec.lb[off_z], tail_bounds['mode_lower'])
            bounds_vec.ub[off_z] = min(bounds_vec.ub[off_z], tail_bounds['mode_upper'])
            inventory_audit['one_step_storage_bounds'] = tail_bounds
        _audit["inventory_audit"] = inventory_audit
        rem = _remaining()
        if rem is not None and rem <= 0:
            result = _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT, {
                **_audit, "stage_a_status": "not_run",
                "inventory_audit": {**inventory_audit, "timeout_phase": "before_stage_a"},
            })
            return result

    tA0 = time.perf_counter()
    reserve_proof, mode_objective_proof = {}, {}
    primary_matrix, primary_lower, primary_upper = A_csr, np.array(lbs), np.array(ubs)
    if inventory_enabled and executor_consistent:
        from planning.task_symmetry import verified_primary_task_symmetry
        symmetry_started = time.perf_counter()
        symmetry_row, symmetry_audit = verified_primary_task_symmetry(
            snapshot=snapshot, task_domain=task_domain, rows=rows,
            row_lower=primary_lower, row_upper=primary_upper, lb=bounds_vec.lb, ub=bounds_vec.ub,
            integrality=integrality, objectives=(c_off, c_econ, c_inventory),
            business_offset=off_bus, deadline_offset=off_dls, matrix=A_csr)
        symmetry_audit['verification_time_s'] = time.perf_counter() - symmetry_started
        inventory_audit['primary_task_symmetry'] = symmetry_audit
        if symmetry_row is not None:
            primary_matrix = _append_sparse_row(primary_matrix, symmetry_row)
            primary_lower = np.append(primary_lower, -np.inf)
            primary_upper = np.append(primary_upper, 0.)
    primary_bounds = bounds_vec
    if inventory_enabled:
        from planning.native_storage_modes import (
            verified_terminal_discharge_bound,
            verified_zero_charge_mode_bounds,
        )
        terminal_bound_started = time.perf_counter()
        primary_bounds, terminal_bound_proof = verified_terminal_discharge_bound(
            snapshot=snapshot, matrix=A_csr, row_names=names,
            row_lower=np.array(lbs), row_upper=np.array(ubs),
            bounds=primary_bounds, integrality=integrality)
        terminal_bound_proof['verification_time_s'] = time.perf_counter()-terminal_bound_started
        inventory_audit['primary_terminal_discharge_bound'] = terminal_bound_proof
        mode_proof_started = time.perf_counter()
        primary_bounds, mode_proof = verified_zero_charge_mode_bounds(
            matrix=primary_matrix, row_lower=primary_lower, row_upper=primary_upper,
            bounds=primary_bounds, integrality=integrality, objectives=(c_off, c_econ, c_inventory),
            charge_columns=list(range(off_charge, off_charge+H)),
            mode_columns=list(range(off_z, off_z+H)))
        mode_proof['verification_time_s'] = time.perf_counter() - mode_proof_started
        inventory_audit['primary_zero_charge_modes'] = mode_proof
    capacity_facts: list[CurrentCapacityFacts] = []
    if inventory_enabled and executor_consistent:
        from planning.current_capacity_domain import verified_current_capacity_domain
        capacity_started = time.perf_counter()
        primary_bounds, capacity_cuts, capacity_proof = verified_current_capacity_domain(
            snapshot=snapshot, task_domain=task_domain, matrix=A_csr, row_names=names,
            row_lower=np.array(lbs), row_upper=np.array(ubs), bounds=primary_bounds,
            integrality=integrality, fact_sink=capacity_facts.append)
        capacity_proof['verification_time_s'] = time.perf_counter() - capacity_started
        inventory_audit['primary_current_capacity_domain'] = capacity_proof
        if capacity_cuts:
            primary_matrix = vstack((primary_matrix, _sparse_rows(
                [cut['row'] for cut in capacity_cuts], n_vars)), format='csr')
            primary_lower = np.r_[primary_lower, [-np.inf]*len(capacity_cuts)]
            primary_upper = np.r_[primary_upper, [cut['row_upper'] for cut in capacity_cuts]]
    if inventory_enabled and executor_consistent:
        from planning.two_step_start_covers import verified_two_step_start_covers
        start_cover_started = time.perf_counter()
        start_cuts, start_proof = verified_two_step_start_covers(
            snapshot=snapshot, task_domain=task_domain, matrix=A_csr, row_names=names,
            row_lower=np.array(lbs), row_upper=np.array(ubs), bounds=primary_bounds,
            integrality=integrality)
        start_proof['verification_time_s'] = time.perf_counter() - start_cover_started
        inventory_audit['primary_two_step_start_covers'] = start_proof
        if start_cuts:
            primary_matrix = vstack((primary_matrix, _sparse_rows(
                [cut['row'] for cut in start_cuts], n_vars)), format='csr')
            primary_lower = np.r_[primary_lower, [-np.inf]*len(start_cuts)]
            primary_upper = np.r_[primary_upper, [cut['row_upper'] for cut in start_cuts]]
    primal_point, primal_proof = None, {'verified': False, 'reason': 'unavailable_original_anchor'}
    mandatory_current_proposed = False
    mandatory_domain_direct = False
    mandatory_domains: list[MandatoryCurrentDomain] = []
    mandatory_relaxations: list[CheckedCurrentRelaxation] = []
    mandatory_attempted = False
    if inventory_enabled and executor_consistent and inventory_witness is not None:
        from planning.primal_projection import (
            CERTIFIED_PRIMAL_DOMAIN_VERSION,
            propose_current_projection_witness,
        )
        def request_mandatory_primal(*, price_original_current_floor=False):
            from planning.mandatory_current_primal import propose_mandatory_current_witness
            started = time.perf_counter()
            point, proof = propose_mandatory_current_witness(
                snapshot=snapshot, proposal=proposal, anchor=inventory_witness,
                bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
                row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
                task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance,
                relaxation_fact_sink=mandatory_relaxations.append,
                price_original_current_floor=price_original_current_floor)
            proof['construction_time_s'] = time.perf_counter()-started
            return point, proof

        # A fresh noninterruptible job larger than any group must split its
        # work over both steps. Prefer the bounded original-floor construction
        # for the three-started-job class, or without a coupled-capacity proof.
        complete_started = sum(
            task_domain.states[i].remaining_work > 0.
            and task_domain.states[i].start_time is not None
            for i in task_domain.continuous)
        prefer_mandatory = (not capacity_facts or complete_started == 3) and any(
            task_domain.states[i].start_time is None
            and task_domain.states[i].remaining_work > max(snapshot.group_work_capacity)
            for i in task_domain.continuous)
        if prefer_mandatory:
            primal_point, primal_proof = request_mandatory_primal()
            mandatory_attempted = True
            mandatory_current_proposed = primal_point is not None and primal_proof['verified']
            inventory_audit['primary_mandatory_primal_preferred'] = {
                **primal_proof, 'selected': mandatory_current_proposed}
        if primal_point is None:
            primal_started = time.perf_counter()
            primal_point, primal_proof = propose_mixed_current_witness(
                snapshot=snapshot, proposal=proposal, template=inventory_witness,
                bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
                row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
                task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance)
            if primal_point is None:
                primal_point, primal_proof = propose_current_projection_witness(
                    snapshot=snapshot, proposal=proposal, anchor=inventory_witness, lb=lb, ub=ub,
                    integrality=integrality, matrix=A_csr,
                    row_lower=np.array(lbs), row_upper=np.array(ubs),
                    objective=c_off, task_domain=task_domain,
                    power_offsets={'pidc': off_pidc, 'pgrid': off_pgrid,
                                   'pv': off_pv, 'wind': off_wind,
                                   'curtail': off_curtail, 'charge': off_charge,
                                   'discharge': off_discharge, 'soc': off_soc, 'mode': off_z},
                    projection_offsets={'compute': off_d, 'storage': off_e},
                    base_power_kw=float(pf.base_idc_power[0]), pv_available=float(pf.pv[0]),
                    wind_available=float(pf.wind[0]), primary_offset_tolerance=stage_b_tolerance)
            primal_proof['construction_time_s'] = time.perf_counter() - primal_started
        if primal_point is None and capacity_facts:
            from planning.coupled_primal_projection import propose_coupled_current_witness
            primal_started = time.perf_counter()
            primal_point, primal_proof = propose_coupled_current_witness(
                snapshot=snapshot, proposal=proposal, anchor=inventory_witness,
                bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
                row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
                task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance,
                facts=capacity_facts[0])
            primal_proof['construction_time_s'] = time.perf_counter() - primal_started
        # An existing complete original sparse primal already supplies a valid
        # upper when the original prefix floor nearly equals all arrived work.
        # Request a separately verified priced domain directly, instead of
        # spending the shared budget proposing under-floor target schedules.
        mandatory_domain_direct = (
            primal_point is not None and primal_proof.get('verified') is True
            and primal_proof.get('version') == CERTIFIED_PRIMAL_DOMAIN_VERSION
            and 'arrived_service_prefix_floor' in names
            and lbs[names.index('arrived_service_prefix_floor')]
            >= math.fsum(task.remaining_work for task in snapshot.tasks)
            - PRIMAL_WITNESS_TOLERANCE)
        if mandatory_domain_direct:
            # TD's complete original-floor constructor supersedes the older
            # target-only failure that motivated TA's direct-domain shortcut.
            # Reuse this ONE priced verification even if no better point exists.
            refined_point, refined_proof = request_mandatory_primal(
                price_original_current_floor=True)
            mandatory_attempted = True
            selected = (refined_point is not None and refined_proof.get('verified') is True
                        and refined_proof['objective_upper'] < primal_proof['objective_upper'])
            inventory_audit['primary_mandatory_primal_floor_refinement'] = {
                **refined_proof, 'selected': selected,
                'prior_objective_upper': primal_proof.get('objective_upper')}
            if selected:
                primal_point, primal_proof = refined_point, refined_proof
                mandatory_current_proposed = True
        if (not mandatory_attempted and not mandatory_domain_direct and (primal_point is None
                or primal_proof.get('version') == CERTIFIED_PRIMAL_DOMAIN_VERSION)):
            refined_point, refined_proof = request_mandatory_primal()
            mandatory_attempted = True
            mandatory_current_proposed = (
                refined_point is not None and refined_proof.get('verified') is True
                and (primal_point is None or not primal_proof.get('verified')
                     or refined_proof['objective_upper'] < primal_proof['objective_upper']))
            inventory_audit['primary_mandatory_primal_refinement'] = {
                **refined_proof, 'selected': mandatory_current_proposed,
                'prior_objective_upper': primal_proof.get('objective_upper')}
            if mandatory_current_proposed or primal_point is None:
                primal_point, primal_proof = refined_point, refined_proof
    inventory_audit['primary_primal_candidate'] = primal_proof
    if inventory_enabled and executor_consistent:
        from planning.charging_reserve_cuts import verified_current_reserve_cuts
        reserve_proof_started = time.perf_counter()
        reserve_cut, reserve_proof, mode_objective_cut, mode_objective_proof = (
            verified_current_reserve_cuts(
                proposal=proposal, objective=c_off,
                task_domain=task_domain if primal_point is not None else None,
                snapshot=snapshot, rows=rows, names=names, row_lower=lbs, row_upper=ubs,
                lb=primary_bounds.lb, ub=primary_bounds.ub, integrality=integrality,
                offsets={'business': off_bus, 'charge': off_charge, 'mode': off_z,
                         'aggregate': off_aggregate_work, 'backlog': off_aggregate_backlog,
                         'discharge': off_discharge, 'deviation': off_d,
                         'storage_deviation': off_e}))
        reserve_proof['verification_time_s'] = time.perf_counter() - reserve_proof_started
        inventory_audit['primary_current_reserve_cut'] = reserve_proof
        group_cost_cuts = mode_objective_proof.pop('group_cost_cuts', [])
        inventory_audit['primary_group_cost_cuts'] = {
            **mode_objective_proof.get('group_cost_proof', {}),
            'proposed_dense_rows': len(group_cost_cuts), 'native_extra_rows': 0,
            'dense_rows_enabled': False}
        inventory_audit['primary_mode_objective_cut'] = {
            key: value for key, value in mode_objective_proof.items() if key != 'group_cost_proof'}
        if reserve_cut is not None:
            primary_matrix = _append_sparse_row(primary_matrix, reserve_cut)
            primary_lower = np.append(primary_lower, -np.inf)
            primary_upper = np.append(primary_upper, reserve_proof['row_upper'])
        if mode_objective_cut is not None:
            primary_matrix = _append_sparse_row(primary_matrix, mode_objective_cut)
            primary_lower = np.append(primary_lower, mode_objective_proof['row_lower'])
            primary_upper = np.append(primary_upper, np.inf)
        if primal_point is not None and primal_proof.get('verified') is True:
            from planning.primal_projection import derive_sparse_cost_domain
            native_bounds, sparse_cost_cuts, sparse_cost_proof = derive_sparse_cost_domain(
                snapshot=snapshot, task_domain=task_domain, bounds=primary_bounds,
                objective_upper=primal_proof['objective_upper'], reserve_proof=reserve_proof,
                mode_proof=mode_objective_proof,
                offsets={'charge': off_charge, 'discharge': off_discharge, 'mode': off_z})
            sparse_cost_proof['upper_source'] = 'certified_original_current_primal'
            inventory_audit['primary_sparse_cost_domain'] = sparse_cost_proof
            if sparse_cost_proof['enabled']:
                primary_bounds = native_bounds
                sparse_cost_rows = [dict(row=offset_row,
                    row_upper=primal_proof['objective_upper'])]+sparse_cost_cuts
                primary_matrix = vstack((primary_matrix, _sparse_rows(
                    [cut['row'] for cut in sparse_cost_rows], n_vars)), format='csr')
                primary_lower = np.r_[primary_lower, [cut.get('row_lower', -np.inf)
                                                      for cut in sparse_cost_rows]]
                primary_upper = np.r_[primary_upper, [cut.get('row_upper', np.inf)
                                                      for cut in sparse_cost_rows]]
    if (inventory_enabled and executor_consistent and capacity_facts
            and primal_point is not None and primal_proof.get('verified') is True):
        from planning.coupled_primal_projection import (
            COUPLED_PRIMAL_VERSION,
            derive_coupled_current_cost_domain,
        )
        if primal_proof.get('version') == COUPLED_PRIMAL_VERSION:
            coupled_started = time.perf_counter()
            cost_bounds, cost_cuts, cost_proof = derive_coupled_current_cost_domain(
                snapshot=snapshot, proposal=proposal, primal=primal_point,
                bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
                row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
                task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance,
                facts=capacity_facts[0])
            cost_proof['verification_time_s'] = time.perf_counter() - coupled_started
            inventory_audit['primary_coupled_cost_domain'] = cost_proof
            if cost_proof['verified']:
                primary_bounds = Bounds(np.maximum(primary_bounds.lb, cost_bounds.lb),
                                        np.minimum(primary_bounds.ub, cost_bounds.ub))
                primary_matrix = vstack((primary_matrix, _sparse_rows(
                    [cut['row'] for cut in cost_cuts], n_vars)), format='csr')
                primary_lower = np.r_[primary_lower,
                                      [cut.get('row_lower', -np.inf) for cut in cost_cuts]]
                primary_upper = np.r_[primary_upper,
                                      [cut['row_upper'] for cut in cost_cuts]]
    if mandatory_current_proposed or mandatory_domain_direct:
        mandatory_started = time.perf_counter()
        from planning.mandatory_current_cost_domain import derive_mandatory_current_cost_domain
        mandatory_bounds, mandatory_cuts, mandatory_proof = derive_mandatory_current_cost_domain(
            snapshot=snapshot, proposal=proposal, primal=primal_point,
            bounds=Bounds(lb, ub), integrality=integrality, matrix=A_csr,
            row_names=names, row_lower=np.array(lbs), row_upper=np.array(ubs),
            task_domain=task_domain, objective=c_off, offset_tolerance=stage_b_tolerance,
            fact_sink=mandatory_domains.append,
            price_original_current_floor=mandatory_domain_direct,
            relaxation_facts=next((fact for fact in reversed(mandatory_relaxations)
                                   if fact.priced is mandatory_domain_direct), None))
        mandatory_proof['verification_time_s'] = time.perf_counter() - mandatory_started
        inventory_audit['primary_mandatory_current_domain'] = mandatory_proof
        if mandatory_proof['verified']:
            primary_bounds = Bounds(np.maximum(primary_bounds.lb, mandatory_bounds.lb),
                                    np.minimum(primary_bounds.ub, mandatory_bounds.ub))
            primary_matrix = vstack((primary_matrix, _sparse_rows(
                [cut['row'] for cut in mandatory_cuts], n_vars)), format='csr')
            primary_lower = np.r_[primary_lower,
                                  [cut.get('row_lower', -np.inf) for cut in mandatory_cuts]]
            primary_upper = np.r_[primary_upper,
                                  [cut['row_upper'] for cut in mandatory_cuts]]
    if (inventory_enabled and executor_consistent
            and inventory_audit.get('primary_sparse_cost_domain', {}).get('enabled') is True):
        from planning.current_assignment_bound import verified_current_assignment_lower_bound
        assignment_started = time.perf_counter()
        assignment_lower, assignment_proof = verified_current_assignment_lower_bound(
            snapshot=snapshot, proposal=proposal, task_domain=task_domain, objective=c_off,
            reserve_proof=reserve_proof, mode_proof=mode_objective_proof,
            sparse_proof=inventory_audit['primary_sparse_cost_domain'])
        assignment_proof['verification_time_s'] = time.perf_counter()-assignment_started
        inventory_audit['primary_assignment_lower_bound'] = assignment_proof
        pairs = assignment_proof.get('pruned_current_group_pairs', [])
        assignment_domain = {**assignment_proof, 'applied': False,
                             'native_lower_row_enabled': False}
        if (assignment_lower is not None and assignment_proof.get('verified') is True and pairs):
            columns = [column for pair in pairs for column in (
                a(pair['task'], pair['group'], 0),
                task_domain.group(pair['task'], pair['group'], 0))]
            if np.all(primary_bounds.lb[columns] == 0.):
                primary_bounds = Bounds(primary_bounds.lb.copy(), primary_bounds.ub.copy())
                primary_bounds.ub[columns] = 0.
                assignment_domain['applied'] = True
            else:
                assignment_domain['reason'] = 'positive_original_current_lower'
        inventory_audit['primary_assignment_domain'] = assignment_domain
    tiny_service_cuts = []
    primary_task_units = np.ones(n_vars)
    primary_solver_objective = c_off
    if inventory_enabled and executor_consistent:
        from planning.tiny_service_rows import verified_tiny_current_service_rows
        tiny_service_cuts, tiny_service_proof = verified_tiny_current_service_rows(
            snapshot=snapshot, task_domain=task_domain, matrix=A_csr, row_names=names,
            row_lower=np.asarray(lbs), row_upper=np.asarray(ubs),
            lb=lb, ub=ub, integrality=integrality)
        inventory_audit['primary_tiny_service_rows'] = tiny_service_proof
        if tiny_service_cuts:
            primary_matrix = vstack((primary_matrix, _sparse_rows(
                [cut['row'] for cut in tiny_service_cuts], n_vars)), format='csr')
            primary_lower = np.r_[primary_lower, [cut['row_lower'] for cut in tiny_service_cuts]]
            primary_upper = np.r_[primary_upper, [cut['row_upper'] for cut in tiny_service_cuts]]
            from planning.tiny_service_rows import scale_tiny_service_columns
            (primary_task_units, primary_solver_objective, primary_matrix,
             primary_bounds, task_unit_proof) = scale_tiny_service_columns(
                cuts=tiny_service_cuts, matrix=primary_matrix, objective=c_off,
                bounds=primary_bounds, integrality=integrality)
            inventory_audit['primary_tiny_service_units'] = task_unit_proof
    primary_native = compact_zero_fixed_columns(
        primary_solver_objective, primary_matrix, integrality, primary_bounds)
    inventory_audit['stage_a_native_columns'] = primary_native.audit
    from planning.fixed_zero_columns import strip_vacuous_native_rows
    primary_native_rows = strip_vacuous_native_rows(
        primary_native.matrix, primary_lower, primary_upper)
    inventory_audit['stage_a_native_rows'] = primary_native_rows.audit
    # This is the initial algorithm choice. A separately recorded, certified
    # false-infeasibility recovery may retry once within the same deadline below.
    # The source-bound complete original primal and verified near-full prefix
    # class expose HiGHS' integer-incumbent postsolve failure in TR. The saved
    # SAME model solves optimally without native presolve within its old budget.
    # Positive-storage TX instead needs the default presolve: one saved-model
    # changed-option diagnostic proves its A optimum in the SAME old budget.
    # Keep that route upfront; neither class retries based on solver status.
    # VC instead has a certified charging point with BOTH original energy and
    # sublevel modes still open. Its same native model is falsely declared
    # infeasible by presolve; disabling it solves within the captured budget.
    # The verified VC class has two mandatory and one optional current job.
    # VF's additional optional starts instead need presolve within its budget.
    # Positive single-mode TF and ordinary positive TX keep the default.
    # Selecting preprocessing proves nothing about feasibility or optimality.
    prefix_cost = inventory_audit.get('primary_mandatory_current_domain', {})
    # An exact empty no-overwork subset does not share the TR preprocessing
    # failure class. This selects an algorithm only; the original floating
    # model and every original acceptance certificate remain unchanged.
    prefix_row = (names.index('arrived_service_prefix_floor')
                  if 'arrived_service_prefix_floor' in names else None)
    exact_prefix_subset = (
        prefix_row is not None and math.isfinite(lbs[prefix_row])
        and Fraction(float(lbs[prefix_row])) <= sum(
            (Fraction(task.remaining_work) for task in snapshot.tasks), Fraction()))
    from planning.mandatory_current_primal import MANDATORY_CURRENT_PRIMAL_VERSION
    primal_certificate = primal_proof.get('original_certificate')
    charging_mandatory = prefix_cost.get('mandatory_tasks')
    charging_optional = prefix_cost.get('optional_tasks')
    positive_charging_primal = bool(
        proposal.storage_action > 0. and primal_point is not None
        and primal_proof.get('version') == MANDATORY_CURRENT_PRIMAL_VERSION
        and primal_proof.get('verified') is True
        and primal_proof.get('native_point_used') is False
        and isinstance(primal_certificate, Mapping)
        and primal_certificate.get('passed') is True
        and primal_proof.get('current_charging_proposal') is True
        and prefix_cost.get('original_energy_storage_modes') == [0, 1]
        and prefix_cost.get('surviving_storage_modes') == [0, 1]
        and isinstance(charging_mandatory, list) and len(charging_mandatory) == 2
        and isinstance(charging_optional, list) and len(charging_optional) == 1
        and float(primal_point[off_charge]) > 0.)
    no_primary_presolve = bool(
        inventory_enabled and executor_consistent
        and prefix_cost.get('verified') is True
        and prefix_cost.get('original_primal_certificate', {}).get('passed') is True
        and exact_prefix_subset
        and (positive_charging_primal
             or (proposal.storage_action <= 0.
                 and prefix_cost.get('original_current_floor_priced') is True)))
    native_start = None
    start_audit = dict(version=native_candidate_start.NATIVE_CANDIDATE_START_VERSION,
                       verified=False, reason='unsupported_callback_or_no_fresh_primal')
    if (native_candidate_start.supports_solver(_milp) and primal_point is not None
            and primal_proof.get('verified') is True and time_limit_s is not None):
        native_start, start_audit = native_candidate_start.prepare_native_candidate(
            point=primal_point, task_units=primary_task_units,
            kept_columns=primary_native.kept_columns, original_matrix=A_csr,
            original_bounds=Bounds(lb, ub), original_integrality=integrality,
            original_lower=np.array(lbs), original_upper=np.array(ubs),
            original_objective=c_off, native_matrix=primary_native_rows.matrix,
            native_bounds=primary_native.bounds, native_integrality=primary_native.integrality,
            native_lower=primary_native_rows.lower, native_upper=primary_native_rows.upper,
            native_objective=primary_native.objective,
            strict_check=lambda point: check_task_execution_candidate(snapshot, point))
    inventory_audit['primary_native_candidate_start'] = start_audit
    primary_options = _options(primary=True)
    if no_primary_presolve:
        primary_options['presolve'] = False
    inventory_audit['primary_presolve_policy'] = dict(
        version=PRIMARY_PRESOLVE_POLICY_VERSION,
        selected_without_native_presolve=no_primary_presolve, no_retry=True,
        basis=('verified_positive_raw_charging_original_primal' if positive_charging_primal
               else 'verified_nonpositive_full_prefix_exact_subset'),
        positive_raw_charging_primal=positive_charging_primal,
        raw_storage_nonpositive=proposal.storage_action <= 0.,
        exact_prefix_subset_available=exact_prefix_subset,
        original_model_unchanged=True, remaining_budget_unchanged=True)
    rem = primary_options.get('time_limit')
    if rem is not None and rem <= 0.:
        inventory_audit['timeout_phase'] = 'stage_a_native_preparation'
        return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
                                 {**_audit, 'stage_a_status': 'not_run'})
    native_kwargs = dict(
        c=primary_native.objective,
        constraints=[LinearConstraint(primary_native_rows.matrix,
                                      primary_native_rows.lower, primary_native_rows.upper)],
        integrality=primary_native.integrality, bounds=primary_native.bounds)
    if native_start is None:
        res_a = _milp(options=primary_options, **native_kwargs)
    else:
        try:
            res_a = native_candidate_start.run_native_with_start(
                _milp, native_start, remaining=_remaining, options=primary_options, **native_kwargs)
        except native_candidate_start.NativeStartError as error:
            start_audit['reason'] = str(error)
            expired = isinstance(error, native_candidate_start.NativeStartDeadlineExpired)
            inventory_audit['timeout_phase'] = 'stage_a_native_candidate_start'
            return _projection_empty(snapshot, SOLVER_TIME_LIMIT if expired else SOLVER_FAILURE,
                FAILURE_TIMEOUT if expired else FAILURE_SOLVER_FAILURE,
                {**_audit, 'stage_a_status': 'not_run'})
    # A saved formal batch has a fully certified original feasible primal but
    # native presolve reports infeasible; the SAME model without presolve proves
    # optimality. Permit one evidence-gated preprocessing retry in the shared
    # deadline. No returned point or objective bound is accepted without all
    # unchanged original certificates below. Other solver failures do not retry.
    if (_status(res_a) == SOLVER_INFEASIBLE and primary_options.get('presolve', True)
            and inventory_enabled and executor_consistent and primal_point is not None
            and primal_proof.get('verified') is True):
        from planning.certificates import certify_witness
        feasible, feasible_proof = certify_witness(
            primal_point, lb, ub, integrality, A_csr, np.array(lbs), np.array(ubs))
        strict_proof = (check_execution_candidate(snapshot, feasible)
                        if feasible is not None else {'passed': False})
        recovery = dict(version='certified-original-primal-infeasible-presolve-retry-v1',
            attempted=False, initial_status=_status(res_a),
            initial_message=getattr(res_a, 'message', None),
            original_primal_certificate=feasible_proof, strict_primal_check=strict_proof,
            same_native_model=True, shared_deadline=True, maximum_retries=1)
        inventory_audit['stage_a_preprocessing_recovery'] = recovery
        retry_options = _options(primary=True)
        retry_options['presolve'] = False
        budget = retry_options.get('time_limit')
        if feasible is not None and strict_proof.get('passed') is True and (
                budget is None or budget > 0.):
            recovery.update(attempted=True, remaining_budget_s=budget)
            inventory_audit['primary_presolve_policy']['no_retry'] = False
            res_a = _milp(options=retry_options, **native_kwargs)
            recovery.update(final_status=_status(res_a),
                            final_message=getattr(res_a, 'message', None))
    if getattr(res_a, 'x', None) is None and _status(res_a) == SOLVER_TIME_LIMIT:
        inventory_audit['native_candidate_error'] = {'stage': 'A', 'reason': 'no_native_incumbent'}
        return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
            {**_audit, 'stage_a_status': SOLVER_TIME_LIMIT,
             'stage_a_solve_time_s': time.perf_counter()-tA0})
    try:
        res_a.x = primary_native.expand(res_a.x)*primary_task_units
    except (TypeError, ValueError) as error:
        inventory_audit['native_candidate_error'] = {'stage': 'A', 'reason': str(error)}
        return _projection_empty(
            snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
            {**_audit, 'stage_a_status': _status(res_a),
             'stage_a_solve_time_s': time.perf_counter() - tA0})
    tA = time.perf_counter() - tA0
    status_a = _status(res_a)
    inventory_audit['stage_a_mip_node_count'] = getattr(res_a, 'mip_node_count', None)
    inventory_audit['stage_a_message'] = getattr(res_a, 'message', None)
    bounded_a_timeout = False
    if (status_a == SOLVER_TIME_LIMIT and inventory_enabled and executor_consistent
            and snapshot.current_execution_power is not None):
        from planning.bounded_primary_witness import certify_bounded_primary_gap
        preliminary_gap = certify_bounded_primary_gap(res_a, res_a.x, c_off)
        inventory_audit['bounded_primary_preliminary_gap'] = preliminary_gap
        bounded_a_timeout = preliminary_gap['passed']
    if status_a != SOLVER_OPTIMAL and not bounded_a_timeout:
        diag_audit = {"diagnostic_status": "not_run", "diagnostic_solve_time_s": 0.0}
        if status_a == SOLVER_TIME_LIMIT:
            failure = FAILURE_TIMEOUT  # timeout 路径不运行 base-only 诊断
        elif status_a == SOLVER_INFEASIBLE:
            rem = _remaining()
            if rem is not None and rem <= 0.0:
                # 预算耗尽 → 不启动诊断，直接 timeout
                diag_audit["diagnostic_status"] = "not_started"
                return _projection_empty(
                    snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
                    {**_audit, "stage_a_status": status_a, "stage_a_solve_time_s": tA,
                     "stage_b_status": "not_run", **diag_audit},
                )
            base_diag = diagnose_base_feasibility(snapshot, time_limit_s=rem)
            diag_audit = {
                "diagnostic_status": base_diag.status,
                "diagnostic_solve_time_s": base_diag.solve_time_s,
            }
            if base_diag.solver_status == SOLVER_TIME_LIMIT:
                # 诊断自身 timeout → 整体 timeout，不得误报 base_shortage
                return _projection_empty(
                    snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
                    {**_audit, "stage_a_status": status_a, "stage_a_solve_time_s": tA,
                     "stage_b_status": "not_run", **diag_audit},
                )
            failure = (
                FAILURE_BASE_SHORTAGE if base_diag.solver_status == SOLVER_INFEASIBLE
                else FAILURE_SOLVER_FAILURE
            )
        else:
            failure = FAILURE_SOLVER_FAILURE
        return _projection_empty(
            snapshot, status_a, failure,
            {**_audit, "stage_a_status": status_a, "stage_a_solve_time_s": tA, **diag_audit},
        )

    if inventory_enabled:
        from planning.numeric_contract import certify_or_polish_witness, certify_primary_objective
        certificate_started = time.perf_counter()
        witness_a, certificate_a = certify_or_polish_witness(
            res_a.x, lb, ub, integrality, A_csr, np.array(lbs), np.array(ubs),
            objective=c_off, remaining=(lambda: 0.) if bounded_a_timeout else _remaining,
            storage_modes=storage_modes, storage_requirements=storage_requirements(),
            storage_required_power=storage_required_power(),
            witness_validator=lambda v: check_execution_candidate(snapshot, v),
            witness_normalizer=lambda v: _construct_primary_execution(v, lb, ub))
        tA = time.perf_counter() - tA0
        inventory_audit['stage_a_witness'] = certificate_a
        inventory_audit['stage_a_certificate_time_s'] = time.perf_counter() - certificate_started
        if witness_a is None:
            return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                     {**_audit, "stage_a_status": status_a,
                                      "stage_a_solve_time_s": tA})
        primary_certificate = certify_primary_objective(
            res_a, witness_a, c_off, tolerance=stage_b_tolerance)
        inventory_audit['primary_objective_certificate'] = primary_certificate
        inventory_audit['stage_a_certificate_time_s'] = time.perf_counter() - certificate_started
        if bounded_a_timeout:
            bounded_gap = certify_bounded_primary_gap(res_a, witness_a, c_off)
            inventory_audit['bounded_primary_gap'] = bounded_gap
            primary_accepted = bounded_gap['passed']
        else:
            primary_accepted = primary_certificate['passed']
        if not primary_accepted:
            return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                     {**_audit, "stage_a_status": status_a,
                                      "stage_a_solve_time_s": tA})
        res_a.x = witness_a

    initial_check = check_projection_candidate(
        res_a.x, lb, ub, integrality, A_csr, np.array(lbs), np.array(ubs))
    initial_check = _with_task_execution_check(initial_check, snapshot, res_a.x)
    if not initial_check["passed"]:
        rejected = _projection_empty(
            snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
            {**_audit, "stage_a_status": status_a, "stage_a_solve_time_s": tA})
        rejected.candidate_check = initial_check
        return rejected

    offset_a = float(c_off @ res_a.x)

    # 只读审计：阶段 A 自身解的逐组 u（与最终 exec 公式逐字相同）
    def _exec_compute_from(vec) -> list[float]:
        out: list[float] = []
        for g in range(n_group):
            used = sum(max(float(vec[a(i, g, 0)]), 0.0) for i in range(n_task))
            out.append(float(used / cap[g]) if cap[g] > 0.0 else 0.0)
        return out

    stage_a_exec_compute = _exec_compute_from(res_a.x)
    stage_a_task_step0_work = [
        float(sum(max(float(res_a.x[a(i, g, 0)]), 0.0) for g in range(n_group)))
        for i in range(n_task)
    ]
    stage_a_deadline_slack = [float(res_a.x[off_dls + i]) for i in range(n_task)]
    if inventory_audit:
        inventory_audit["stage_a_terminal_kwh"] = float(res_a.x[off_soc + H])

    # B only adds the primary-offset bound; A itself satisfies that bound.
    rows_b = list(rows) + [offset_row]
    lbs_b = list(lbs) + [-np.inf]
    ubs_b = list(ubs) + [offset_a + stage_b_tolerance]
    A_b = _append_sparse_row(A_csr, offset_row)
    b_bounds = bounds_vec
    b_domain_names: list[str] = []
    if inventory_enabled:
        from planning.numeric_contract import projection_storage_power_bounds
        domain = projection_storage_power_bounds(
            raw_compute, [1. / c if c > 0. else 0. for c in cap],
            [task.remaining_work for task in snapshot.tasks], ubs_b[-1],
            1. / max(n_group, 1), raw_storage, 1. / cmax, 1. / dmax)
        inventory_audit['projection_storage_power_domain'] = domain
        b_bounds = Bounds(lb=np.array(lb, copy=True), ub=np.array(ub, copy=True))
        b_bounds.ub[off_charge] = min(b_bounds.ub[off_charge], domain['charge_upper_kw'])
        b_bounds.ub[off_discharge] = min(b_bounds.ub[off_discharge],
                                         domain['discharge_upper_kw'])
        if domain['charge_mode_forbidden']:
            b_bounds.ub[off_z] = min(b_bounds.ub[off_z], 0.)
        if domain['discharge_mode_forbidden']:
            b_bounds.lb[off_z] = max(b_bounds.lb[off_z], 1.)
        for power_index, key, mode_coefficient, upper in (
                (off_charge, 'charge', -1., 0.),
                (off_discharge, 'discharge', 1., 1.)):
            coefficient = domain[key+'_cut_coefficient']
            if coefficient > 0.:
                row = {power_index: coefficient, off_z: mode_coefficient}
                rows_b.append(row)
                lbs_b.append(-np.inf)
                ubs_b.append(upper)
                A_b = _append_sparse_row(A_b, row)
                b_domain_names.append('projection_storage_'+key+'_mode_cut')
        _audit['n_constraints'] = len(rows_b)
    # Freeze the complete B domain before coordinates or deadline branches.
    # A's wider bounds cannot certify B, even when a timeout retains A's point.
    b_original_bounds = Bounds(np.array(b_bounds.lb, copy=True),
                               np.array(b_bounds.ub, copy=True))
    check_a = check_projection_candidate(
        res_a.x, b_original_bounds.lb, b_original_bounds.ub, integrality,
        A_b, np.array(lbs_b), np.array(ubs_b))
    if inventory_enabled:
        inventory_audit['stage_a_stage_b_candidate_check'] = check_a
    elif not check_a["passed"]:
        rejected = _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                     {**_audit, "stage_a_status": status_a})
        rejected.candidate_check = check_a
        return rejected
    # A has its OWN original matrix and goal certificates. New B cuts can
    # amplify A's permitted roundoff; rejecting A as a B witness is not a
    # proof that B is infeasible. Run the existing single B solve if budget
    # remains. Both native B and any permitted A retention must still pass
    # the final ORIGINAL complete B witness/goal certificates below.

    capture_b_failure = None
    retained_primary = False
    secondary_rejected = False
    rem_b = _remaining()
    tB = 0.0
    if bounded_a_timeout or (rem_b is not None and rem_b <= 0.0):
        status_b = "not_run"
        x = res_a.x
        execution_source = "stage_a"
    else:
        tB0 = time.perf_counter()
        b_lower, b_upper = np.array(lbs_b), np.array(ubs_b)
        b_solver_matrix = A_b
        b_shift = None
        if inventory_enabled:
            from planning.numeric_contract import (
                PRIMAL_WITNESS_TOLERANCE,
                STAGE_B_COORDINATE_VERSION,
                scale_constraint_rows,
                scale_storage_power_columns,
                translate_continuous_origin,
            )
            b_zero_origin_indices = [i for i in range(n_vars) if integrality[i] == 0
                                     and not off_soc <= i < off_soc + H + 1]
            b_shift, b_bounds, b_lower, b_upper = translate_continuous_origin(
                res_a.x, integrality, b_original_bounds, A_b, b_lower, b_upper, fraction=.25,
                state_indices=range(off_soc, off_soc + H + 1),
                state_origin=terminal.target_kwh if terminal is not None else snapshot.soc_kwh,
                zero_origin_indices=b_zero_origin_indices)
            inventory_audit['stage_b_coordinates'] = {
                'version': STAGE_B_COORDINATE_VERSION,
                'continuous_origin': 'declared_physical_state_and_zero_nonstate',
                'binary_fraction': 0.,
                'zero_origin_columns_count': len(b_zero_origin_indices),
                'integer_domains_unchanged': True,
                'objective_constant': float(c_econ @ b_shift),
                'state_origin_kwh': float(terminal.target_kwh if terminal is not None
                                          else snapshot.soc_kwh),
                'state_origin_reference': ('terminal_target' if terminal is not None
                                           else 'initial_soc'),
                'state_columns': list(range(off_soc, off_soc + H + 1)),
            }
            inventory_audit['stage_b_original_domain_captured_before_native_bounds'] = True
            b_physical_bounds = b_original_bounds
            b_sparse_cost_cuts = []
            if (executor_consistent and mode_objective_proof.get('verified') is True
                    and rows_b[len(rows)] == offset_row and np.isneginf(lbs_b[len(rows)])):
                from planning.primal_projection import derive_sparse_cost_domain
                b_physical_bounds, b_sparse_cost_cuts, b_sparse_cost_proof = (
                    derive_sparse_cost_domain(
                        snapshot=snapshot, task_domain=task_domain, bounds=b_original_bounds,
                        objective_upper=ubs_b[len(rows)], reserve_proof=reserve_proof,
                        mode_proof=mode_objective_proof,
                        offsets={'charge': off_charge, 'discharge': off_discharge, 'mode': off_z}))
                b_sparse_cost_proof['upper_source'] = 'original_stage_b_offset_row'
                inventory_audit['stage_b_sparse_cost_domain'] = b_sparse_cost_proof
                if b_sparse_cost_proof['enabled'] and b_sparse_cost_cuts:
                    # These added rows use only declared zero-origin allocation
                    # and selector columns. Their translated RHS stays exact.
                    if not all(b_shift[c] == 0. for cut in b_sparse_cost_cuts for c in cut['row']):
                        raise ValueError('native cost rows require the declared zero origin')
                    b_solver_matrix = vstack((A_b, _sparse_rows(
                        [cut['row'] for cut in b_sparse_cost_cuts], n_vars)), format='csr')
                    b_lower = np.r_[b_lower, [cut.get('row_lower', -np.inf)
                                              for cut in b_sparse_cost_cuts]]
                    b_upper = np.r_[b_upper, [cut.get('row_upper', np.inf)
                                              for cut in b_sparse_cost_cuts]]
            assignment_source = inventory_audit.get('primary_assignment_domain', {})
            b_assignment_proof: dict = {'applied': False, 'original_model_unchanged': True}
            source_upper = assignment_source.get('conditional_objective_upper')
            if (assignment_source.get('verified') is True
                    and assignment_source.get('applied') is True
                    and source_upper is not None and np.isfinite(source_upper)
                    and rows_b[len(rows)] == offset_row
                    and ubs_b[len(rows)] <= source_upper):
                b_assignment_columns = [column for pair in
                    assignment_source['pruned_current_group_pairs'] for column in (
                        a(pair['task'], pair['group'], 0),
                        task_domain.group(pair['task'], pair['group'], 0))]
                if (b_assignment_columns and np.all(b_shift[b_assignment_columns] == 0.)
                        and np.all(b_physical_bounds.lb[b_assignment_columns] == 0.)):
                    b_physical_bounds = Bounds(
                        b_physical_bounds.lb.copy(), b_physical_bounds.ub.copy())
                    b_physical_bounds.ub[b_assignment_columns] = 0.
                    b_assignment_proof.update(
                        applied=True, source_conditional_upper=source_upper,
                        original_stage_b_upper=ubs_b[len(rows)],
                        surviving_assignments=assignment_source['surviving_assignments'],
                        pruned_current_group_pairs=assignment_source['pruned_current_group_pairs'])
            inventory_audit['stage_b_assignment_domain'] = b_assignment_proof
            from planning.coupled_primal_projection import COUPLED_COST_DOMAIN_VERSION
            coupled_source = inventory_audit.get('primary_coupled_cost_domain', {})
            coupled_upper = coupled_source.get('objective_upper')
            b_coupled_proof: dict = {'version': COVERED_COUPLED_B_DOMAIN_VERSION,
                                     'applied': False, 'original_model_unchanged': True}
            if (coupled_source.get('version') == COUPLED_COST_DOMAIN_VERSION
                    and coupled_source.get('verified') is True
                    and coupled_source.get('both_charge_modes_bounded') is True
                    and coupled_source.get('upper_source')
                    == 'complete_original_primal_certificate'
                    and type(coupled_upper) is float and np.isfinite(coupled_upper)
                    and rows_b[len(rows)] == offset_row
                    and np.isneginf(lbs_b[len(rows)])
                    and ubs_b[len(rows)] <= coupled_upper):
                coupled_columns = [column for pair in
                    coupled_source.get('pruned_task_group_pairs', []) for column in (
                        a(pair['task'], pair['group'], 0),
                        task_domain.group(pair['task'], pair['group'], 0))]
                if (coupled_columns and np.all(b_shift[coupled_columns] == 0.)
                        and np.all(b_physical_bounds.lb[coupled_columns] == 0.)):
                    b_physical_bounds = Bounds(
                        b_physical_bounds.lb.copy(), b_physical_bounds.ub.copy())
                    b_physical_bounds.ub[coupled_columns] = 0.
                    b_coupled_proof.update(
                        applied=True, source_conditional_upper=coupled_upper,
                        original_stage_b_upper=ubs_b[len(rows)],
                        surviving_assignments=coupled_source['surviving_assignments'],
                        pruned_task_group_pairs=coupled_source['pruned_task_group_pairs'])
            inventory_audit['stage_b_coupled_cost_domain'] = b_coupled_proof
            b_mandatory_proof = {'applied': False, 'reason': 'unavailable_current_domain'}
            if mandatory_domains:
                b_physical_bounds, b_mandatory_proof = mandatory_domains[0].covered_bounds(
                    snapshot=snapshot, task_domain=task_domain, matrix=A_b,
                    row_names=[*names, 'stage_b_primary_offset', *b_domain_names],
                    row_lower=np.array(lbs_b), row_upper=np.array(ubs_b),
                    bounds=b_physical_bounds, integrality=integrality, objective=c_off)
            inventory_audit['stage_b_mandatory_current_domain'] = b_mandatory_proof
            from planning.native_storage_modes import verified_zero_charge_mode_bounds
            mode_started = time.perf_counter()
            b_physical_bounds, b_mode_proof = verified_zero_charge_mode_bounds(
                matrix=A_b, row_lower=np.array(lbs_b), row_upper=np.array(ubs_b),
                bounds=b_physical_bounds, integrality=integrality,
                objectives=(c_off, c_econ, c_inventory),
                charge_columns=list(range(off_charge, off_charge+H)),
                mode_columns=list(range(off_z, off_z+H)))
            if any(c in cut['row'] for cut in b_sparse_cost_cuts
                   for c in b_mode_proof['verified_mode_columns']):
                raise ValueError('native cost rows must preserve proved zero-mode representatives')
            b_mode_proof['verification_time_s'] = time.perf_counter() - mode_started
            inventory_audit['stage_b_zero_charge_modes'] = b_mode_proof
            changed = np.flatnonzero((b_physical_bounds.lb != b_original_bounds.lb)
                                     | (b_physical_bounds.ub != b_original_bounds.ub))
            if not np.all(b_shift[changed] == 0.):
                raise ValueError('native bounds require the declared zero origin')
            b_bounds.lb[changed] = b_physical_bounds.lb[changed]
            b_bounds.ub[changed] = b_physical_bounds.ub[changed]
        if inventory_enabled:
            from planning.fixed_zero_columns import strip_exact_zero_coefficients
            b_solver_matrix, zero_coefficients = strip_exact_zero_coefficients(
                b_solver_matrix, b_bounds)
            inventory_audit['stage_b_early_zero_coefficients'] = zero_coefficients
            b_scales, A_b_columns, b_bounds, c_b_solver, power_units = (
                scale_storage_power_columns(b_solver_matrix, b_bounds, c_econ, integrality,
                                            range(off_charge, off_soc),
                                            reference_indices=[off_charge, off_discharge],
                                            reference_row_bounds=(b_lower, b_upper),
                                            state_indices=range(off_soc, off_soc + H + 1),
                                            certified_power_reference=res_a.x))
            inventory_audit['stage_b_power_units'] = power_units
            material_reference = b_solver_matrix.multiply(np.asarray(
                power_units['coefficient_reference_row_factors'])[:, None]).tocsr()
            A_b_solver, b_lower_solver, b_upper_solver, row_scaling = scale_constraint_rows(
                A_b_columns, b_lower, b_upper, preserve_infeasible_intervals=True,
                material_reference=material_reference,
                material_threshold=power_units['native_small_matrix_value'])
            inventory_audit['stage_b_row_scaling'] = row_scaling
        else:
            A_b_solver, b_lower_solver, b_upper_solver = b_solver_matrix, b_lower, b_upper
            c_b_solver = c_econ
        if inventory_enabled and tiny_service_cuts:
            # Task allocation/selector origins and units stay exactly original.
            # Append AFTER general row scaling so the deliberate binary scale
            # is not undone by max-coefficient equilibration.
            tiny_columns = {c for cut in tiny_service_cuts for c in cut['row']}
            if b_shift is None:
                raise ValueError('tiny service copies require declared coordinate origin')
            if not all(b_shift[c] == 0. and b_scales[c] == 1. for c in tiny_columns):
                raise ValueError('tiny service copies require original task coordinates')
            A_b_solver = vstack((A_b_solver, _sparse_rows(
                [cut['row'] for cut in tiny_service_cuts], n_vars)), format='csr')
            b_lower_solver = np.r_[b_lower_solver,
                                   [cut['row_lower'] for cut in tiny_service_cuts]]
            b_upper_solver = np.r_[b_upper_solver,
                                   [cut['row_upper'] for cut in tiny_service_cuts]]
            inventory_audit['stage_b_tiny_service_rows'] = {
                **tiny_service_proof, 'original_task_coordinates_verified': True,
                'appended_after_general_row_scaling': True}
            from planning.tiny_service_rows import scale_tiny_service_columns
            (b_task_units, c_b_solver, A_b_solver,
             b_bounds, b_task_unit_proof) = scale_tiny_service_columns(
                cuts=tiny_service_cuts, matrix=A_b_solver, objective=c_b_solver,
                bounds=b_bounds, integrality=integrality)
            b_scales = b_scales*b_task_units
            inventory_audit['stage_b_tiny_service_units'] = b_task_unit_proof
        b_native, b_native_rows = None, None
        if inventory_enabled:
            b_native = compact_zero_fixed_columns(
                c_b_solver, A_b_solver, integrality, b_bounds)
            inventory_audit['stage_b_native_columns'] = b_native.audit
            from planning.fixed_zero_columns import strip_vacuous_native_rows
            b_native_rows = strip_vacuous_native_rows(
                b_native.matrix, b_lower_solver, b_upper_solver)
            inventory_audit['stage_b_native_rows'] = b_native_rows.audit
            inventory_audit['stage_b_transform_time_s'] = time.perf_counter() - tB0
        b_constraint = LinearConstraint(
            A_b_solver if b_native_rows is None else b_native_rows.matrix,
            b_lower_solver if b_native_rows is None else b_native_rows.lower,
            b_upper_solver if b_native_rows is None else b_native_rows.upper)
        b_options = _options(stage_b=True)
        rem_b = b_options.get('time_limit')
        if rem_b is not None and rem_b <= 0.:
            # Row equilibration and coordinate assembly share the SAME budget.
            # Do not launch another solver with a zero limit after they exhaust
            # it; retain A through the existing original-certificate path.
            status_b = "not_run"
            x = res_a.x
            execution_source = "stage_a"
            inventory_audit['stage_b_budget_exhausted_after_transform'] = True
            tB = time.perf_counter() - tB0
        else:
            res_b = _milp(
                c=c_b_solver if b_native is None else b_native.objective,
                constraints=[b_constraint],
                integrality=integrality if b_native is None else b_native.integrality,
                bounds=b_bounds if b_native is None else b_native.bounds, options=b_options)
            native_x = res_b.x
            native_fun_hex = (None if getattr(res_b, 'fun', None) is None
                              else float(res_b.fun).hex())
            native_dual_hex = (None if getattr(res_b, 'mip_dual_bound', None) is None
                               else float(res_b.mip_dual_bound).hex())
            def capture_b_failure(reason):
                if not inventory_enabled:
                    return
                snapshot_started = time.perf_counter()
                try:
                    import hashlib
                    import platform
                    from pathlib import Path

                    import scipy
                    from scipy.optimize._highspy import _core

                    from planning.failure_provenance import failure_snapshot_source_hashes
                    from planning.numeric_contract import encode_solver_failure_snapshot
                    assert b_shift is not None and b_native is not None
                    assert b_native_rows is not None
                    arrays = {'integrality': integrality, 'anchor': res_a.x,
                              'native_integrality': b_native.integrality,
                              'native_kept_columns': b_native.kept_columns,
                              'shift': b_shift, 'scales': b_scales,
                              'native_solution': (np.array([]) if native_x is None else native_x)}
                    for prefix, matrix, snap_lower, snap_upper, snap_bounds, snap_objective in (
                            ('original', A_b, np.asarray(lbs_b), np.asarray(ubs_b),
                             b_original_bounds, c_econ),
                            ('native', b_constraint.A, b_constraint.lb, b_constraint.ub,
                             b_native.bounds, b_native.objective)):
                        matrix = matrix.tocsr()
                        arrays.update({prefix+'_matrix_'+key: getattr(matrix, key)
                                       for key in ('data', 'indices', 'indptr')})
                        arrays.update({prefix+'_matrix_shape': np.asarray(matrix.shape),
                                       prefix+'_lower': snap_lower, prefix+'_upper': snap_upper,
                                       prefix+'_lb': snap_bounds.lb, prefix+'_ub': snap_bounds.ub,
                                       prefix+'_objective': snap_objective})
                    encoded_snapshot = encode_solver_failure_snapshot(
                        arrays, {'options': b_options,
                                 'primary_objective_certificate':
                                     inventory_audit['primary_objective_certificate'],
                                 'coordinate_version': STAGE_B_COORDINATE_VERSION,
                                 'native_column_version': b_native.audit['version'],
                                 'native_row_version': b_native_rows.audit['version'],
                                 'native_row_audit': b_native_rows.audit,
                                 'solver_version': {'scipy': scipy.__version__,
                                                    'numpy': np.__version__,
                                                    'highs': '.'.join(str(getattr(
                                                        _core, 'HIGHS_VERSION_'+part))
                                                                     for part in (
                                                                         'MAJOR', 'MINOR',
                                                                         'PATCH'))},
                                 'platform': platform.platform(),
                                 'source_file_hashes': failure_snapshot_source_hashes(),
                                 'dependency_lock_sha256': hashlib.sha256((
                                     Path(__file__).parent.parent/'uv.lock').read_bytes()).hexdigest(),
                                 'native_result': {'status': int(res_b.status),
                                                   'message': str(res_b.message),
                                                   'fun_hex': native_fun_hex,
                                                   'dual_hex': native_dual_hex},
                                 'capture_reason': reason,
                                 'objective_constant': float(c_econ @ b_shift)})
                    inventory_audit['stage_b_failure_snapshot'] = encoded_snapshot
                except Exception as exc:
                    inventory_audit['stage_b_failure_snapshot_error'] = (
                        type(exc).__name__ + ': ' + str(exc))
                inventory_audit['stage_b_failure_snapshot_time_s'] = (
                    time.perf_counter()-snapshot_started)
            if b_native is not None:
                try:
                    res_b.x = b_native.expand(res_b.x)
                except (ValueError, TypeError) as error:
                    inventory_audit['native_stage_b_candidate_error'] = str(error)
                    return _projection_empty(
                        snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                        {**_audit, 'stage_a_status': status_a, 'stage_b_status': SOLVER_FAILURE})
            if b_shift is not None:
                if res_b.x is not None:
                    res_b.x = res_b.x * b_scales + b_shift
                for field in ('fun', 'mip_dual_bound'):
                    if getattr(res_b, field, None) is not None:
                        setattr(res_b, field, getattr(res_b, field) + float(c_econ @ b_shift))
            tB = time.perf_counter() - tB0
            status_b = _status(res_b)
            inventory_audit['stage_b_mip_node_count'] = getattr(res_b, 'mip_node_count', None)
            inventory_audit['stage_b_message'] = getattr(res_b, 'message', None)
            if status_b == SOLVER_OPTIMAL:
                if inventory_enabled:
                    native_certificate_started = time.perf_counter()
                    original_value = float(c_econ @ res_b.x) if res_b.x is not None else np.nan
                    reported_value = getattr(res_b, 'fun', None)
                    agreement = (reported_value is not None
                                 and np.all(np.isfinite([original_value, reported_value]))
                                 and abs(original_value-reported_value) <= PRIMAL_WITNESS_TOLERANCE)
                    inventory_audit['native_stage_b_objective_certificate'] = {
                        'passed': bool(agreement), 'objective': original_value,
                        'reported_incumbent': reported_value,
                        'tolerance': PRIMAL_WITNESS_TOLERANCE}
                    inventory_audit['native_stage_b_objective_certificate_time_s'] = (
                        time.perf_counter()-native_certificate_started)
                    if not agreement:
                        capture_b_failure('native_objective_certificate')
                        return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                                 {**_audit, 'stage_a_status': status_a,
                                                  'stage_b_status': status_b})
                x = res_b.x
                execution_source = "stage_b"
            elif status_b == SOLVER_TIME_LIMIT:
                x = res_a.x
                execution_source = "stage_a"
            else:
                capture_b_failure('native_solver_failure')
                retained_x = None
                if status_b == SOLVER_INFEASIBLE and inventory_enabled and executor_consistent:
                    from planning.retained_primary_witness import certify_retained_primary
                    retained_x, retention_proof = certify_retained_primary(
                        snapshot=snapshot, x=res_a.x, lb=b_original_bounds.lb,
                        ub=b_original_bounds.ub, integrality=integrality, matrix=A_b,
                        row_lower=np.array(lbs_b), row_upper=np.array(ubs_b),
                        primary_result=res_a, primary_objective=c_off,
                        tolerance=stage_b_tolerance, stage_a_status=status_a,
                        stage_b_status=status_b, inventory_enabled=inventory_enabled,
                        executor_consistent=executor_consistent,
                        task_validator=lambda v: check_task_execution_candidate(snapshot, v))
                    inventory_audit['retained_primary_certificate'] = retention_proof
                if retained_x is None:
                    return _projection_empty(
                        snapshot, status_b, FAILURE_SOLVER_FAILURE,
                        {**_audit, "stage_a_status": status_a, "stage_b_status": status_b,
                         "stage_a_solve_time_s": tA, "stage_b_solve_time_s": tB})
                x, execution_source, retained_primary = retained_x, "stage_a", True
    if inventory_enabled:
        from planning.numeric_contract import certify_or_polish_witness
        certificate_started = time.perf_counter()
        canonical_x, final_certificate = certify_or_polish_witness(
            x, b_original_bounds.lb, b_original_bounds.ub, integrality,
            A_b, np.array(lbs_b), np.array(ubs_b),
            objective=c_econ,
            remaining=(lambda: 0.) if (retained_primary or bounded_a_timeout) else _remaining,
            storage_modes=storage_modes, storage_requirements=storage_requirements(),
            storage_required_power=storage_required_power(),
            witness_validator=lambda v: check_execution_candidate(snapshot, v),
            witness_normalizer=lambda v: _normalize_execution(
                v, b_original_bounds.lb, b_original_bounds.ub))
        tB += final_certificate.get('primal_polish', {}).get('elapsed_s', 0.)
        inventory_audit['execution_witness'] = final_certificate
        inventory_audit['execution_witness_bounds_scope'] = 'original_complete_stage_b'
        inventory_audit['stage_b_certificate_time_s'] = (
            time.perf_counter() - certificate_started
            + inventory_audit.get('native_stage_b_objective_certificate_time_s', 0.))
        if canonical_x is None:
            if capture_b_failure is not None:
                capture_b_failure('original_witness_certificate')
            if status_b == SOLVER_OPTIMAL and inventory_enabled and executor_consistent:
                from planning.retained_primary_witness import certify_retained_primary
                canonical_x, retention_proof = certify_retained_primary(
                    snapshot=snapshot, x=res_a.x, lb=b_original_bounds.lb,
                    ub=b_original_bounds.ub, integrality=integrality, matrix=A_b,
                    row_lower=np.array(lbs_b), row_upper=np.array(ubs_b),
                    primary_result=res_a, primary_objective=c_off,
                    tolerance=stage_b_tolerance, stage_a_status=status_a,
                    stage_b_status=status_b, inventory_enabled=inventory_enabled,
                    executor_consistent=executor_consistent,
                    task_validator=lambda v: check_task_execution_candidate(snapshot, v),
                    rejected_b_certificate=final_certificate)
                inventory_audit['retained_primary_certificate'] = retention_proof
                if canonical_x is not None:
                    inventory_audit['rejected_secondary_witness'] = final_certificate
                    inventory_audit['execution_witness'] = {
                        **retention_proof['complete_original_B'],
                        'witness_validation': retention_proof['strict_tasks']}
                    execution_source, retained_primary, secondary_rejected = 'stage_a', True, True
            if canonical_x is None:
                return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                         {**_audit, "stage_a_status": status_a,
                                          "stage_b_status": status_b,
                                          "stage_a_solve_time_s": tA, "stage_b_solve_time_s": tB})
        if execution_source == 'stage_b':
            from planning.numeric_contract import certify_polished_objective
            economic_certificate = certify_polished_objective(res_b, canonical_x, c_econ)
            if 'primal_polish' not in final_certificate:
                # A native witness must match its own ORIGINAL reported objective,
                # not merely improve on a potentially unrelated reported incumbent.
                value = economic_certificate.get('objective')
                reported = economic_certificate.get('reported_incumbent')
                agreement = (value is not None and reported is not None
                             and abs(value-reported) <= PRIMAL_WITNESS_TOLERANCE)
                economic_certificate['native_objective_agreement'] = bool(agreement)
                economic_certificate['passed'] &= bool(agreement)
            else:
                inventory_audit['polished_economic_objective_certificate'] = economic_certificate
            inventory_audit['stage_b_objective_certificate'] = economic_certificate
            if not economic_certificate['passed']:
                if capture_b_failure is not None:
                    capture_b_failure('original_objective_certificate')
                return _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                         {**_audit, 'stage_a_status': status_a,
                                          'stage_b_status': status_b})
        x = canonical_x
        inventory_audit['stage_b_certificate_time_s'] = (
            time.perf_counter() - certificate_started
            + inventory_audit.get('native_stage_b_objective_certificate_time_s', 0.))
    candidate_check = check_projection_candidate(
        x, b_original_bounds.lb, b_original_bounds.ub, integrality,
        A_b, np.array(lbs_b), np.array(ubs_b))
    candidate_check = _with_task_execution_check(candidate_check, snapshot, x)
    if not candidate_check["passed"]:
        rejected = _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
                                     {**_audit, "stage_a_status": status_a,
                                      "stage_b_status": status_b,
                                      "stage_a_solve_time_s": tA, "stage_b_solve_time_s": tB})
        rejected.candidate_check = candidate_check
        return rejected

    allocation = np.zeros((n_task, n_group, H))
    for i in range(n_task):
        for g in range(n_group):
            for k in range(H):
                allocation[i, g, k] = x[a(i, g, k)]

    exec_compute = [0.0] * n_group
    for g in range(n_group):
        used = math.fsum(float(allocation[i, g, 0]) for i in range(n_task))
        exec_compute[g] = float(used / cap[g]) if cap[g] > 0.0 else 0.0
    exec_storage = float(x[off_discharge] / dmax - x[off_charge] / cmax)
    exec_storage = float(np.clip(exec_storage, -1.0, 1.0))

    offset_val = float(
        sum(abs(exec_compute[g] - raw_compute[g]) for g in range(n_group)) / max(n_group, 1)
        + abs(exec_storage - raw_storage)
    )

    charge = [float(x[off_charge + k]) for k in range(H)]
    discharge = [float(x[off_discharge + k]) for k in range(H)]
    business_slack = [float(x[off_bus + i]) for i in range(n_task)]
    deadline_slack = [float(x[off_dls + i]) for i in range(n_task)]

    ax = np.asarray(A_b.dot(x)).ravel()
    residuals = {name: float(max(lbs_b[r] - ax[r], ax[r] - ubs_b[r], 0.))
                 for r, name in enumerate([*names, "projection_offset_bound", *b_domain_names])}
    max_residual = max(residuals.values(), default=0.)

    total_business = float(sum(business_slack))
    total_deadline = float(sum(deadline_slack))
    failure = FAILURE_DEADLINE_SHORTFALL if total_deadline > _TOL else FAILURE_NONE

    if coupled and guard is not None:
        planned_reserve_power, planned_limits = [], []
        for k in range(H):
            power_coefficients = np.asarray(guard.reserve_power_coefficients_kw_per_work[k])
            power = (guard.reserve_base_power_kw[k]
                     + float(power_coefficients @ allocation[:, :, k].sum(axis=0))
                     + float(power_coefficients.max()) * float(x[off_aggregate_work + k]))
            planned_reserve_power.append(power)
            planned_limits.append(min(cmax, max(snapshot.access_limit_kw - power, 0.)))
        inventory_audit.update(
            planned_reserved_power_kw=planned_reserve_power,
            planned_charge_limits_kw=planned_limits,
            aggregate_service_work=x[off_aggregate_work:off_aggregate_work + H].tolist(),
            aggregate_backlog_work=x[off_aggregate_backlog:off_aggregate_backlog + H + 1].tolist())
    if inventory_audit:
        inventory_audit.update(
            planned_next_energy_kwh=float(x[off_soc + 1]),
            planned_step0_task_work={str(task.task_id): float(allocation[i, :, 0].sum())
                                     for i, task in enumerate(snapshot.tasks)})

    try:
        dispatch = build_task_dispatch(snapshot, allocation.transpose(2, 0, 1),
                                       storage_action=exec_storage)
    except ValueError as error:
        rejected = _projection_empty(snapshot, SOLVER_FAILURE, FAILURE_SOLVER_FAILURE,
            {**_audit, 'stage_a_status': status_a, 'stage_b_status': status_b})
        rejected.candidate_check = {**candidate_check, 'passed': False,
                                   'dispatch_error': str(error)}
        return rejected

    if bounded_a_timeout:
        from planning.bounded_primary_witness import (
            BOUNDED_PRIMARY_FAILURE,
            certify_bounded_primary_execution,
        )
        bounded_x, bounded_proof = certify_bounded_primary_execution(
            snapshot=snapshot, x=x, lb=lb, ub=ub, integrality=integrality,
            a_matrix=A_csr, a_lower=np.array(lbs), a_upper=np.array(ubs),
            b_lb=b_original_bounds.lb, b_ub=b_original_bounds.ub,
            b_matrix=A_b, b_lower=np.array(lbs_b), b_upper=np.array(ubs_b),
            primary_result=res_a, primary_objective=c_off, stage_a_status=status_a,
            stage_b_status=status_b, inventory_enabled=inventory_enabled,
            executor_consistent=executor_consistent,
            task_validator=lambda v: check_task_execution_candidate(snapshot, v))
        inventory_audit['bounded_primary_certificate'] = bounded_proof
        if bounded_x is None or not np.array_equal(x, res_a.x):
            return _projection_empty(snapshot, SOLVER_TIME_LIMIT, FAILURE_TIMEOUT,
                {**_audit, 'stage_a_status': status_a, 'stage_b_status': status_b,
                 'stage_a_solve_time_s': tA, 'stage_b_solve_time_s': tB})
        failure = BOUNDED_PRIMARY_FAILURE
    elif execution_source == "stage_a":
        from planning.retained_primary_witness import (
            RETAINED_PRIMARY_FAILURE,
            UNVERIFIED_PRIMARY_FAILURE,
        )
        failure = (UNVERIFIED_PRIMARY_FAILURE if secondary_rejected else
                   RETAINED_PRIMARY_FAILURE if retained_primary else "stage_b_timeout_feasible")
    return RawProjectionResult(
        backend="mip", solver_status=(SOLVER_OPTIMAL if execution_source == "stage_b"
                                      else "certified_primary" if secondary_rejected
                                      else SOLVER_INFEASIBLE if retained_primary
                                      else SOLVER_TIME_LIMIT), failure_class=failure,
        execution_source=execution_source, candidate_check=candidate_check, task_dispatch=dispatch,
        horizon_steps=H, n_variables=n_vars,
        n_integer_variables=int(np.count_nonzero(integrality)), n_constraints=len(rows_b),
        stage_a_status=status_a, stage_b_status=status_b,
        stage_a_solve_time_s=tA, stage_b_solve_time_s=tB,
        stage_a_objective=offset_a, stage_b_objective=float(c_econ @ x),
        projection_offset=offset_val,
        diagnostic_status=("not_run_bounded_A_timeout" if bounded_a_timeout
                           else "not_required_optimal"), diagnostic_solve_time_s=0.0,
        exec_compute_actions=exec_compute, exec_storage_action=exec_storage,
        business_gap_work=total_business, deadline_shortfall_work=total_deadline,
        allocation=allocation, charge_kw=charge, discharge_kw=discharge,
        soc_kwh=[float(x[off_soc + k]) for k in range(H + 1)],
        residuals_by_constraint=residuals, max_constraint_residual=max_residual,
        power_approximation_used=True,
        stage_a_exec_compute_actions=stage_a_exec_compute,
        stage_a_task_step0_work=stage_a_task_step0_work,
        stage_a_deadline_slack=stage_a_deadline_slack,
        inventory_audit={**inventory_audit, "predicted_terminal_kwh": float(x[off_soc + H])}
        if inventory_audit else {},
    )
