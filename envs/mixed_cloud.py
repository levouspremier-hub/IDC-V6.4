"""Deterministic train-only workload mix derived from signed half-hour arrival totals."""

import hashlib
import json
from math import fsum

import numpy as np

from contracts.cohorts import credited_work_before_deadline
from envs.overnight_tasks import initial_queue
from idc_model.task import Task

PROTOCOL = "cloud-workload-40-20-25-15-v1"
MIX = dict(online=40, batch_inference=20, data_processing=25, model_training=15)
RESTORE_FRACTION = 0.10


def mixed_queue(origin):
    return dict(initial_queue(origin), workload_protocol=PROTOCOL)


def tasks_for_day(injection):
    """Allocate integer micro-work per slot; service contracts use only this slot's identity."""
    result = []
    for slot, amount in enumerate(injection.ledger_micro):
        parts = [divmod(amount * weight, 100) for weight in MIX.values()]
        work = [whole for whole, _ in parts]
        for i in sorted(range(len(parts)), key=lambda i: -parts[i][1])[: amount - sum(work)]:
            work[i] += 1
        for i, (kind, micro) in enumerate(zip(MIX, work, strict=True)):
            if not micro:
                continue
            key = f"{PROTOCOL}:0:{injection.local_origin}:{slot}:{kind}"
            digest = hashlib.sha256(key.encode()).digest()
            draw = int.from_bytes(digest[:8], "big")
            duration, deadline, priority, interruptible, parallel = {
                "online": (1, 1, 5.0, False, True),
                "batch_inference": (1, 2, 3.0, False, False),
                "data_processing": (2 + draw % 3, 8 + digest[8] % 9, 2.0, True, False),
                "model_training": (4 + draw % 5, 24 + digest[8] % 25, 1.0, True, True),
            }[kind]
            units = micro / 1_000_000
            load = units / (
                duration * injection.partition_spec.profile_capacity_ref * injection.delta_t_hours
            )
            # Original ID is unique in a train-calendar pass and fits below the epoch namespace.
            task_id = 1 + (injection.local_origin + slot) * len(MIX) + i
            result.append(
                Task(
                    task_id,
                    kind,
                    kind,
                    slot,
                    duration,
                    np.full(duration, load),
                    units,
                    deadline,
                    priority,
                    interruptible,
                    parallel,
                    response_mode="immediate" if kind == "online" else "deferrable",
                )
            )
    return result


def workload_hash(tasks):
    spec = [
        (
            t.task_id,
            t.profile_key,
            t.arrival_time,
            t.workload,
            t.duration,
            t.deadline,
            t.priority,
            t.interruptible,
            t.parallelizable,
            t.response_mode,
        )
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(spec, allow_nan=False).encode()).hexdigest()


def closing_balance(env):
    end = env.task_step
    arrived = [t for t in env.tasks if t.arrival_time < end]
    overdue = fsum(t.remaining_work for t in arrived if t.latest_finish_time <= end)
    pending = fsum(t.remaining_work for t in arrived if t.latest_finish_time > end)
    available = fsum(env.task_opening_balances.get(t.task_id, t.workload) for t in arrived)
    return dict(
        overdue_work=overdue,
        not_due_work=pending,
        overdue_fraction=overdue / available if available else None,
    )


def service_by_class(env):
    rows = {}
    for kind in (*MIX, "initial_backlog"):
        tasks = [t for t in env.tasks if t.profile_key == kind]
        due = [t for t in tasks if env.task_day_start < t.latest_finish_time <= env.task_step]
        on_time = sum(
            t.finish_time is not None and t.finish_time <= t.latest_finish_time for t in due
        )
        due_work = fsum(t.workload for t in due)
        credit = float(sum(credited_work_before_deadline(t) for t in due))
        rows[kind] = dict(
            due=len(due),
            on_time=on_time,
            due_work=due_work,
            on_time_work=credit,
            task_rate=on_time / len(due) if due else None,
            work_rate=credit / due_work if due_work else None,
            new_work=fsum(
                t.workload
                for t in tasks
                if env.task_day_start <= t.arrival_time and kind != "initial_backlog"
            ),
            completed_work=fsum(
                e["work"]
                for t in tasks
                for e in t.execution_log
                if env.task_day_start <= e["hour"] < env.task_step
            ),
        )
    return rows


def restore_allocation(prepared):
    """Occupied capacity stays fixed. On a restart, a portion restores saved state."""
    tasks, allocation, unconstrained, feasible = prepared
    matrix = [row.copy() for row in allocation.matrix]
    overhead = np.zeros(len(allocation.group_ids))
    for t, row in zip(tasks, matrix, strict=True):
        if t.profile_key != "model_training" or not t.is_paused or not any(row):
            continue
        useful = [x * (1.0 - RESTORE_FRACTION) for x in row]
        if t.remaining_work - fsum(useful) == t.remaining_work:
            # A non-representable service quantum cannot restore and resume this job.
            row[:] = [0.0] * len(row)
            continue
        overhead += np.subtract(row, useful)
        row[:] = useful
    useful_allocation = allocation.model_copy(update={"matrix": matrix})
    return (tasks, useful_allocation, unconstrained, feasible), overhead
