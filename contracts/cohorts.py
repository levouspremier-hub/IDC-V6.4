"""Original-cohort service accounting for the approved independent-job model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from contracts.task_execution import execution_state_from_task

if TYPE_CHECKING:
    from contracts.models import SystemSnapshot

COHORT_MODEL_VERSION: Final = 'independent-cohort-sharding-v2'
COHORT_SERVICE_VERSION: Final = 'original-cohort-service-v1'
PositiveInt = Annotated[StrictInt, Field(gt=0)]


class CohortMember(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    version: Literal['independent-cohort-sharding-v2']
    task_id: str = Field(strict=True, min_length=1)
    cohort_id: str = Field(strict=True, min_length=1)
    member_index: StrictInt = Field(ge=0)
    member_count: StrictInt = Field(gt=0, le=4)
    member_work_micro: PositiveInt
    total_work_micro: PositiveInt
    arrival_step: StrictInt = Field(ge=0)
    deadline_steps: StrictInt = Field(gt=0)
    work_unit_scale: StrictInt = Field(default=1_000_000, ge=1_000_000, le=1_000_000)


@dataclass(frozen=True)
class CohortServiceSummary:
    due_cohorts: int
    on_time_cohorts: int
    due_work: float
    on_time_work: float
    on_time_task_rate: float | None
    on_time_work_rate: float | None
    arrived_members: int
    version: str = COHORT_SERVICE_VERSION


def validate_cohort_inventory(members) -> tuple[CohortMember, ...]:
    """Require complete, unique immutable original member ledgers, even after unsafe copy."""
    groups: dict[str, list[CohortMember]] = defaultdict(list)
    result, ids = [], set()
    for member in members:
        if not isinstance(member, CohortMember):
            raise ValueError('explicit original cohort member is required')
        value = CohortMember.model_validate(
            {k: getattr(member, k) for k in CohortMember.model_fields})
        if (value.task_id in ids or value.member_index >= value.member_count
                or value.deadline_steps != 2):
            raise ValueError('cohort member identity/index/deadline is invalid')
        ids.add(value.task_id)
        groups[value.cohort_id].append(value)
        result.append(value)
    for rows in groups.values():
        base = rows[0]
        if (len(rows) != base.member_count
                or {m.member_index for m in rows} != set(range(base.member_count))
                or sum(m.member_work_micro for m in rows) != base.total_work_micro
                or any((m.member_count, m.total_work_micro, m.arrival_step, m.deadline_steps)
                       != (base.member_count, base.total_work_micro,
                           base.arrival_step, base.deadline_steps) for m in rows)):
            raise ValueError('cohort has missing/duplicate members or divergent work ledger')
    return tuple(result)


def validate_live_task_cohorts(tasks, *, step: int, task_model_version,
                             require_current: bool = False) -> dict[str, CohortMember]:
    visible = [t for t in tasks if t.arrival_time <= step]
    if task_model_version is None and not require_current:
        if any(getattr(t, 'cohort', None) is not None for t in visible):
            raise ValueError('explicit cohort task model version is required')
        return {}
    if type(task_model_version) is not str or task_model_version != COHORT_MODEL_VERSION:
        raise ValueError('current cohort task model version is required')
    result, ids = {}, set()
    for task in visible:
        if str(task.task_id) in ids:
            raise ValueError('cohort task identity must be unique')
        ids.add(str(task.task_id))
        if type(task.profile_key) is not str or not task.profile_key:
            raise ValueError('cohort model requires explicit task profile')
        member = getattr(task, 'cohort', None)
        if task.profile_key != 'E_micro_inference':
            if member is not None:
                raise ValueError('non-E standalone task cannot use E cohort membership')
            continue
        if not isinstance(member, CohortMember):
            raise ValueError('E task requires original cohort member metadata')
        member = CohortMember.model_validate(
            {k: getattr(member, k) for k in CohortMember.model_fields})
        state = execution_state_from_task(task, step=step)
        if (member.task_id != str(task.task_id) or member.arrival_step != task.arrival_time
                or member.deadline_steps != task.deadline or task.duration != 1
                or member.member_work_micro/member.work_unit_scale != task.workload
                or state.interruptible or state.parallelizable):
            raise ValueError('cohort member differs from live task work/profile/attributes')
        result[member.task_id] = member
    normalized = validate_cohort_inventory(result.values())
    return {m.task_id: m for m in normalized}


def validate_snapshot_cohorts(snapshot: SystemSnapshot) -> None:
    version = snapshot.task_model_version
    if version is None and snapshot.forecast.mode != 'formal':
        if any(t.cohort is not None for t in snapshot.tasks):
            raise ValueError('explicit cohort task model version is required')
        return
    if type(version) is not str or version != COHORT_MODEL_VERSION:
        raise ValueError('current cohort task model version is required')
    members = []
    for task in snapshot.tasks:
        if type(task.profile_key) is not str or not task.profile_key:
            raise ValueError('current cohort model snapshot requires explicit task profile')
        member, state = task.cohort, task.execution_state
        if task.profile_key != 'E_micro_inference':
            if member is not None:
                raise ValueError('non-E task cannot acquire cohort metadata')
            continue
        if not isinstance(member, CohortMember) or state is None:
            raise ValueError('snapshot original cohort member is required')
        member = CohortMember.model_validate(
            {k: getattr(member, k) for k in CohortMember.model_fields})
        initial = member.member_work_micro/member.work_unit_scale
        if (member.task_id != task.task_id or member.arrival_step > snapshot.step
                or member.arrival_step+member.deadline_steps != task.deadline
                or task.max_rate_work_per_step != initial or task.remaining_work > initial
                or state.interruptible or state.parallelizable):
            raise ValueError('snapshot cohort identity/work/deadline/attributes differ from task')
        members.append(member)
    validate_cohort_inventory(members)


def credited_work_before_deadline(task, *, member: CohortMember | None = None) -> Fraction:
    """Exact report credit from the actual float remaining ledger, without epsilon completion."""
    initial = Fraction(float(task.workload))
    remaining = initial
    for event in task.execution_log:
        if event['hour'] >= task.latest_finish_time:
            break
        remaining = Fraction(float(event['remaining_work']))
    debit = initial-remaining
    if member is None:
        return debit
    return Fraction(member.member_work_micro, member.work_unit_scale)*debit/initial


def summarize_cohort_service(tasks, *, observed_until_step: int) -> CohortServiceSummary:
    """Use actual debited remaining at the common deadline, with original cohort denominator.

    Work credit maps the actual binary64 debit fraction to the original integer
    member ledger; full real completion credits that member's exact micro-work.
    No nominal positive allocation, completed flag or future log can create credit.
    All supplied arrived tasks must have explicit membership; mixed-model adapters
    must separately account for their unpartitioned tasks.
    """
    if type(observed_until_step) is not int or observed_until_step < 0:
        raise ValueError('observed_until_step must be a nonnegative integer')
    groups: dict[str, list] = defaultdict(list)
    seen = set()
    for task in tasks:
        if task.arrival_time >= observed_until_step:
            continue
        member = getattr(task, 'cohort', None)
        if not isinstance(member, CohortMember):
            raise ValueError('explicit original-cohort membership is required')
        member = CohortMember.model_validate(
            {k: getattr(member, k) for k in CohortMember.model_fields})
        state = execution_state_from_task(task, step=observed_until_step)
        if (member.task_id != state.task_id or member.task_id in seen
                or member.member_index >= member.member_count or member.deadline_steps != 2
                or member.arrival_step != task.arrival_time
                or member.deadline_steps != task.deadline
                or float(member.member_work_micro/member.work_unit_scale) != task.workload
                or state.interruptible or state.parallelizable):
            raise ValueError('cohort membership differs from task identity/work/attributes')
        seen.add(member.task_id)
        groups[member.cohort_id].append((task, member))
    due, success, denominator, credited = 0, 0, Fraction(0), Fraction(0)
    for rows in groups.values():
        base = rows[0][1]
        if (len(rows) != base.member_count
                or {m.member_index for _, m in rows} != set(range(base.member_count))
                or sum(m.member_work_micro for _, m in rows) != base.total_work_micro
                or any((m.member_count, m.total_work_micro, m.arrival_step, m.deadline_steps)
                       != (base.member_count, base.total_work_micro,
                           base.arrival_step, base.deadline_steps) for _, m in rows)):
            raise ValueError('cohort has missing/duplicate members or divergent integer ledger')
        deadline = base.arrival_step+base.deadline_steps
        if deadline > observed_until_step:
            continue
        due += 1
        denominator += Fraction(base.total_work_micro, base.work_unit_scale)
        all_finished = True
        for task, member in rows:
            remaining = task.workload
            for event in task.execution_log:
                if event['hour'] < deadline:
                    remaining = event['remaining_work']
            credited += credited_work_before_deadline(task, member=member)
            all_finished &= remaining == 0.
        success += int(all_finished)
    return CohortServiceSummary(due_cohorts=due, on_time_cohorts=success,
        due_work=float(denominator), on_time_work=float(credited),
        on_time_task_rate=success/due if due else None,
        on_time_work_rate=float(credited/denominator) if denominator else None,
        arrived_members=len(seen))
