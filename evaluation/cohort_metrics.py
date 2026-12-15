"""Explicit current cohort service metrics; historical classifiers retain their own model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

from contracts.cohorts import (
    COHORT_MODEL_VERSION,
    COHORT_SERVICE_VERSION,
    CohortMember,
    credited_work_before_deadline,
    validate_cohort_inventory,
)
from contracts.models import ServiceMetrics
from contracts.task_execution import execution_state_from_task


@dataclass
class _Bucket:
    count: int = 0
    work: Fraction = field(default_factory=Fraction)


def classify_cohort_tasks(tasks, *, horizon: int, observed_until_step: int,
                          non_interruptible_interruptions: int, window_start: int = 0):
    if (type(horizon) is not int or horizon <= 0 or type(observed_until_step) is not int
            or type(window_start) is not int or not 0 <= window_start <= observed_until_step <= horizon
            or type(non_interruptible_interruptions) is not int
            or non_interruptible_interruptions < 0):
        raise ValueError('cohort metrics require explicit integer observation/horizon/count bounds')
    visible, ids = [], set()
    for task in tasks:
        if task.arrival_time >= observed_until_step:
            continue
        if str(task.task_id) in ids:
            raise ValueError('current service task identity must be unique')
        ids.add(str(task.task_id))
        state = execution_state_from_task(task, step=observed_until_step)
        if task.status == 'finished' and state.remaining_work > 0.:
            raise ValueError('positive cohort work cannot hide behind finished status')
        visible.append(task)
    members, grouped, standalone = [], defaultdict(list), []
    for task in visible:
        member = getattr(task, 'cohort', None)
        if task.profile_key != 'E_micro_inference':
            if member is not None:
                raise ValueError('non-E standalone task cannot use E cohort metadata')
            standalone.append(task)
            continue
        if not isinstance(member, CohortMember):
            raise ValueError('current E service metrics require original cohort member')
        member = CohortMember.model_validate(
            {k: getattr(member, k) for k in CohortMember.model_fields})
        if (member.task_id != str(task.task_id) or member.arrival_step != task.arrival_time
                or member.deadline_steps != task.deadline or task.duration != 1
                or task.interruptible or task.parallelizable
                or member.member_work_micro/member.work_unit_scale != task.workload):
            raise ValueError('service cohort member differs from original task work/attributes')
        members.append(member)
        grouped[member.cohort_id].append((task, member))
    validate_cohort_inventory(members)
    buckets = {name: _Bucket() for name in ('on_time_completed', 'overdue_completed',
               'overdue_backlog', 'not_due_backlog', 'failed')}
    due, on_time = 0, 0
    due_work, credited, arrived, leftover = Fraction(0), Fraction(0), Fraction(0), Fraction(0)

    def record(tasks_in_unit, work: Fraction, deadline: int, credit: Fraction,
               remaining: Fraction):
        nonlocal due, on_time, due_work, credited, arrived, leftover
        arrived += work
        for task in tasks_in_unit:
            if task.arrival_time < window_start:
                prior = [e for e in task.execution_log if e["hour"] < window_start]
                if prior:
                    initial = Fraction(float(task.workload))
                    remaining_at_open = Fraction(float(prior[-1]["remaining_work"]))
                    basis = (Fraction(task.cohort.member_work_micro, task.cohort.work_unit_scale)
                             if task.cohort else initial)
                    arrived -= basis * (initial - remaining_at_open) / initial
        leftover += remaining
        if any(t.status == 'failed' for t in tasks_in_unit):
            bucket = 'failed'
        elif all(t.remaining_work == 0. for t in tasks_in_unit):
            finishes = [t.finish_time for t in tasks_in_unit]
            # Zero initial work has no service event; it is not a manufactured completion.
            finish = max((f for f in finishes if f is not None), default=0)
            bucket = 'on_time_completed' if finish <= deadline else 'overdue_completed'
        else:
            bucket = 'overdue_backlog' if deadline <= observed_until_step else 'not_due_backlog'
        buckets[bucket].count += 1
        buckets[bucket].work += work
        if deadline <= observed_until_step and (window_start == 0 or deadline > window_start):
            due += 1
            due_work += work
            credited += credit
            on_time += int(bucket == 'on_time_completed')

    for rows in grouped.values():
        first = rows[0][1]
        record([t for t, _ in rows], Fraction(first.total_work_micro, first.work_unit_scale),
            first.arrival_step+first.deadline_steps,
            sum((credited_work_before_deadline(t, member=m) for t, m in rows), Fraction(0)),
            sum((Fraction(m.member_work_micro, m.work_unit_scale)
                 * Fraction(float(t.remaining_work))/Fraction(float(t.workload))
                 for t, m in rows), Fraction(0)))
    for task in standalone:
        record([task], Fraction(float(task.workload)), task.latest_finish_time,
               credited_work_before_deadline(task), Fraction(float(task.remaining_work)))
    missing = []
    if not due:
        missing.append('service.on_time_task_rate')
    if not due_work:
        missing.append('service.on_time_work_rate')
    if not arrived:
        missing.append('service.end_leftover_work_fraction')
    return ServiceMetrics(task_model_version=COHORT_MODEL_VERSION,
        rate_basis_version=COHORT_SERVICE_VERSION, on_time_due_tasks=on_time,
        on_time_service_work=float(credited), due_in_episode_tasks=due,
        on_time_service_work_exact=(str(credited.numerator), str(credited.denominator)),
        due_service_work_exact=(str(due_work.numerator), str(due_work.denominator)),
        due_in_episode_work=float(due_work), end_leftover_work=float(leftover),
        on_time_completed_tasks=buckets['on_time_completed'].count,
        on_time_completed_work=float(buckets['on_time_completed'].work),
        overdue_completed_tasks=buckets['overdue_completed'].count,
        overdue_completed_work=float(buckets['overdue_completed'].work),
        overdue_backlog_tasks=buckets['overdue_backlog'].count,
        overdue_backlog_work=float(buckets['overdue_backlog'].work),
        not_due_backlog_tasks=buckets['not_due_backlog'].count,
        not_due_backlog_work=float(buckets['not_due_backlog'].work),
        failed_tasks=buckets['failed'].count, failed_work=float(buckets['failed'].work),
        end_leftover_work_fraction=float(leftover/arrived) if arrived else None,
        non_interruptible_interruption_count=non_interruptible_interruptions,
        on_time_task_rate=on_time/due if due else None,
        on_time_work_rate=float(credited/due_work) if due_work else None), tuple(missing)
