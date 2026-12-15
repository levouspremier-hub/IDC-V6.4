from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from contracts.cohorts import CohortMember

# Every positive workload, including subnormal binary64 values, remains in
# the service ledger until it is actually consumed.


@dataclass
class Task:
    """
    任务类：用于替代原来的任务 dict 和聚合队列 Q。

    当前版本在上一版 Task 对象基础上，进一步加入任务参数范围化：
    同一类任务不再固定 duration、load_profile、deadline、priority，
    而是在任务生成时从对应范围内采样得到具体任务实例。
    """
    task_id: int
    profile_key: str
    name: str
    arrival_time: int
    duration: int
    load_profile: np.ndarray
    workload: float
    deadline: int
    priority: float
    interruptible: bool
    parallelizable: bool

    remaining_work: float = field(init=False)
    status: str = "not_arrived"
    start_time: int | None = None
    finish_time: int | None = None
    assigned_servers: list = field(default_factory=list)
    execution_log: list = field(default_factory=list)
    cohort: CohortMember | None = None
    response_mode: Literal["immediate", "deferrable"] | None = None

    def __post_init__(self):
        if self.response_mode not in (None, "immediate", "deferrable"):
            raise ValueError("invalid task response_mode")
        self.duration = int(self.duration)
        self.arrival_time = int(self.arrival_time)
        self.deadline = int(self.deadline)
        self.priority = float(self.priority)
        self.load_profile = np.asarray(self.load_profile, dtype=np.float64)
        self.workload = float(self.workload)
        self.remaining_work = float(self.workload)
        if self.cohort is not None:
            if not isinstance(self.cohort, CohortMember):
                raise ValueError("explicit immutable cohort membership is required")
            member = CohortMember.model_validate(
                {k: getattr(self.cohort, k) for k in CohortMember.model_fields})
            if (member.task_id != str(self.task_id)
                    or member.arrival_step != self.arrival_time
                    or member.deadline_steps != self.deadline or self.duration != 1
                    or member.deadline_steps != 2 or member.member_index >= member.member_count
                    or member.member_work_micro/member.work_unit_scale != self.workload
                    or self.interruptible is not False or self.parallelizable is not False):
                raise ValueError("cohort membership differs from original task specification")
            self.cohort = member

    @property
    def requires_immediate_response(self) -> bool:
        """Service promise at arrival; does not change as the deadline approaches."""
        if self.response_mode is not None:
            return self.response_mode == "immediate"
        return self.deadline <= self.duration

    @property
    def latest_finish_time(self) -> int:
        """任务最晚完成时间。"""
        return int(self.arrival_time + self.deadline)

    @property
    def is_finished(self) -> bool:
        return bool(self.remaining_work <= 0.0)

    @property
    def avg_load(self) -> float:
        """任务负载曲线的平均负载率。"""
        if len(self.load_profile) == 0:
            return 0.0
        return float(np.mean(self.load_profile))

    def execute(self, work_amount: float, current_time: int) -> float:
        """
        执行任务的一部分工作量。

        参数
        ----
        work_amount : float
            当前小时分配给该任务的处理能力。

        current_time : int
            当前小时。

        返回
        ----
        actual_work : float
            实际完成的任务量。
        """
        try:
            work_amount = float(work_amount)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("work_amount must be finite and nonnegative") from exc
        if not np.isfinite(work_amount) or work_amount < 0.0:
            raise ValueError("work_amount must be finite and nonnegative")
        if self.status in ["finished", "failed", "not_arrived"]:
            return 0.0

        actual_work = min(self.remaining_work, work_amount)
        if actual_work == 0.0:
            return 0.0

        if self.start_time is None:
            self.start_time = int(current_time)

        self.status = "running"

        self.remaining_work -= actual_work

        self.execution_log.append({
            "hour": int(current_time),
            "work": float(actual_work),
            "remaining_work": float(max(self.remaining_work, 0.0)),
        })

        if self.remaining_work <= 0.0:
            self.remaining_work = 0.0
            self.status = "finished"
            self.finish_time = int(current_time + 1)
        else:
            # 当前版本允许任务跨小时继续执行。
            # 这里先统一回到 waiting，后续再严格区分 interruptible。
            self.status = "waiting"

        return float(actual_work)
