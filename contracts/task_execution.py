"""Independent task execution semantics; never infer metadata for old snapshots.

This verifier checks task support, continuity and the recorded work ledger.
Group capacity, power, deadlines and SOC retain their separate physical checks.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

if TYPE_CHECKING:
    from contracts.models import SystemSnapshot
    from idc_model.task import Task

TASK_EXECUTION_SEMANTICS_VERSION: Final = 'idc-task-execution-semantics-v1'


class TaskExecutionState(BaseModel):
    """Required scientific flags and history at the beginning of a step."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    semantics_version: Literal['idc-task-execution-semantics-v1']
    task_id: str = Field(strict=True, min_length=1)
    remaining_work: float = Field(strict=True, ge=0., allow_inf_nan=False)
    max_rate_work_per_step: float = Field(strict=True, ge=0., allow_inf_nan=False)
    interruptible: StrictBool
    parallelizable: StrictBool
    start_time: StrictInt | None
    last_service_step: StrictInt | None
    service_steps: StrictInt = Field(ge=0)


def validate_task_execution_state(
    tasks: Sequence[TaskExecutionState], *, step: int, semantics_version: str,
) -> tuple[TaskExecutionState, ...]:
    """Revalidate even frozen objects and reject interrupted prior histories."""
    if (type(semantics_version) is not str
            or semantics_version != TASK_EXECUTION_SEMANTICS_VERSION):
        raise ValueError('task execution semantics version is required')
    if type(step) is not int or step < 0:
        raise ValueError('task execution step must be a nonnegative int')
    states = []
    for task in tasks:
        if not isinstance(task, TaskExecutionState):
            raise ValueError('versioned TaskExecutionState is required; cannot fill old metadata')
        state = TaskExecutionState.model_validate({
            name: getattr(task, name) for name in TaskExecutionState.model_fields})
        start, last, count = state.start_time, state.last_service_step, state.service_steps
        if start is None:
            if last is not None or count != 0:
                raise ValueError(f'task {state.task_id}: inconsistent unstarted history')
        else:
            if (last is None or not 0 <= start <= last < step
                    or not 1 <= count <= last-start+1):
                raise ValueError(f'task {state.task_id}: inconsistent service history')
            if not state.interruptible:
                if count != last-start+1:
                    raise ValueError(f'task {state.task_id}: interrupted past service history')
                if state.remaining_work > 0. and last != step-1:
                    raise ValueError(f'task {state.task_id}: interruption before current step')
        states.append(state)
    if len({state.task_id for state in states}) != len(states):
        raise ValueError('task_id must be unique in execution state')
    return tuple(states)


def validate_task_execution_schedule(
    tasks: Sequence[TaskExecutionState], allocation: object, *, step: int,
    horizon_steps: int, n_groups: int, semantics_version: str,
) -> tuple[tuple[float, ...], ...]:
    """Check H x task x group actual service; return an immutable remaining trace.

    Strict positive support defines service and group use. No minimum service
    quantum, fixed rate, group pinning or feasibility tolerance is introduced.
    The returned ledger includes the initial state and each completed step.
    """
    states = validate_task_execution_state(tasks, step=step, semantics_version=semantics_version)
    if type(horizon_steps) is not int or horizon_steps <= 0:
        raise ValueError('execution horizon_steps must be a positive int')
    if type(n_groups) is not int or n_groups <= 0:
        raise ValueError('execution n_groups must be a positive int')
    try:
        raw = np.asarray(allocation)
    except (TypeError, ValueError) as error:
        raise ValueError('execution allocation must be rectangular real data') from error
    if (raw.shape != (horizon_steps, len(states), n_groups)
            or raw.dtype.kind not in 'iuf'):
        raise ValueError('execution allocation requires real H x task x group data')
    matrix = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(matrix).all() or np.any(matrix < 0.):
        raise ValueError('execution allocation must be finite and nonnegative')

    remaining = [state.remaining_work for state in states]
    begun = [state.start_time is not None for state in states]
    trace = [tuple(remaining)]
    # Every state/history and every matrix entry was validated above. A task
    # already at zero with identically zero supplied service has no per-step
    # ledger transition. Keep it in all traces; any positive subnormal service
    # or positive remaining work still takes the unchanged ordered checks.
    positive_service = np.any(matrix > 0., axis=(0, 2))
    relevant = [(i, state) for i, state in enumerate(states)
                if state.remaining_work > 0. or positive_service[i]]
    for k in range(horizon_steps):
        for i, state in relevant:
            row = matrix[k, i]
            if not state.parallelizable and np.count_nonzero(row > 0.) > 1:
                raise ValueError(
                    f'task {state.task_id} step {step+k}: nonparallel task uses groups')
            try:
                amount = math.fsum(float(value) for value in row)
            except OverflowError as error:
                raise ValueError('nonfinite task service ledger') from error
            if not math.isfinite(amount) or amount > remaining[i]:
                raise ValueError(f'task {state.task_id} step {step+k}: exceeds remaining work')
            if amount > state.max_rate_work_per_step:
                raise ValueError(f'task {state.task_id} step {step+k}: exceeds task rate')
            if amount == 0.:
                if begun[i] and remaining[i] > 0. and not state.interruptible:
                    raise ValueError(f'task {state.task_id} step {step+k}: interruption')
                continue
            after = remaining[i] - amount
            if after == remaining[i]:
                raise ValueError(f'task {state.task_id} step {step+k}: no actual ledger debit')
            remaining[i] = after
            begun[i] = True
        trace.append(tuple(remaining))
    return tuple(trace)


def execution_state_from_task(task: Task, *, step: int) -> TaskExecutionState:
    """Derive metadata from actual positive service events, never inferred starts."""
    if type(task.duration) is not int or task.duration <= 0:
        raise ValueError('execution task duration must be a positive int')
    initial = float(task.workload)
    remaining = float(task.remaining_work)
    if not math.isfinite(initial) or initial < 0. or not math.isfinite(remaining):
        raise ValueError('execution work ledger must be finite and nonnegative')
    rate = initial / task.duration
    previous = initial
    hours: list[int] = []
    if not isinstance(task.execution_log, list):
        raise ValueError('execution history must be a list')
    for event in task.execution_log:
        if not isinstance(event, dict) or set(event) != {'hour', 'work', 'remaining_work'}:
            raise ValueError('execution history event is malformed')
        hour = event['hour']
        if type(hour) is not int or hour < 0 or (hours and hour <= hours[-1]):
            raise ValueError('execution history steps must be strictly increasing')
        values = (event['work'], event['remaining_work'])
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in values):
            raise ValueError('execution history work must be finite real data')
        work, after = map(float, values)
        if (not 0. < work <= min(previous, rate) or after != previous-work
                or after < 0. or after == previous):
            raise ValueError('execution history does not faithfully debit task work')
        hours.append(hour)
        previous = after
    if remaining != previous:
        raise ValueError('execution current remaining work differs from history')
    start = hours[0] if hours else None
    last = hours[-1] if hours else None
    if (task.start_time != start
            or (task.start_time is not None and type(task.start_time) is not int)):
        raise ValueError('execution start_time differs from actual history')
    if hasattr(task, 'last_executed_time'):
        recorded_last = task.last_executed_time
        if recorded_last != last or (recorded_last is not None and type(recorded_last) is not int):
            raise ValueError('execution last service differs from actual history')
    expected_finish = last+1 if remaining == 0. and last is not None else None
    if (task.finish_time != expected_finish
            or (task.finish_time is not None and type(task.finish_time) is not int)):
        raise ValueError('execution finish_time differs from actual history')
    state = TaskExecutionState(
        semantics_version=TASK_EXECUTION_SEMANTICS_VERSION, task_id=str(task.task_id),
        remaining_work=remaining, max_rate_work_per_step=rate,
        interruptible=task.interruptible, parallelizable=task.parallelizable,
        start_time=task.start_time, last_service_step=last, service_steps=len(hours))
    return validate_task_execution_state(
        [state], step=step, semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)[0]


def snapshot_execution_states(snapshot: SystemSnapshot) -> tuple[TaskExecutionState, ...]:
    """Require explicit metadata and exact agreement with each original task row."""
    version = snapshot.task_execution_semantics_version
    if not isinstance(version, str) or version != TASK_EXECUTION_SEMANTICS_VERSION:
        raise ValueError('current snapshot task execution semantics version is required')
    states = []
    for task in snapshot.tasks:
        state = task.execution_state
        if not isinstance(state, TaskExecutionState):
            raise ValueError('snapshot task execution state is required; no old-state defaults')
        if (state.task_id != task.task_id or state.remaining_work != task.remaining_work
                or state.max_rate_work_per_step != task.max_rate_work_per_step):
            raise ValueError('snapshot task execution state differs from task identity/work/rate')
        states.append(state)
    return validate_task_execution_state(states, step=snapshot.step, semantics_version=version)


def advance_task_execution_states(
    states: Sequence[TaskExecutionState], allocation: object, *, step: int,
    n_groups: int, semantics_version: str,
) -> tuple[TaskExecutionState, ...]:
    """Advance a private planning shadow only after checking its actual one-step matrix."""
    matrix = np.asarray(allocation)
    if not states and matrix.shape == (0,):
        matrix = np.empty((0, n_groups), dtype=float)
    trace = validate_task_execution_schedule(
        states, matrix[None, ...], step=step, horizon_steps=1, n_groups=n_groups,
        semantics_version=semantics_version)
    updated = []
    for i, state in enumerate(states):
        served = math.fsum(float(value) for value in matrix[i]) > 0.
        updated.append(state.model_copy(update={
            'remaining_work': trace[-1][i],
            'start_time': step if served and state.start_time is None else state.start_time,
            'last_service_step': step if served else state.last_service_step,
            'service_steps': state.service_steps + int(served)}))
    return validate_task_execution_state(updated, step=step+1, semantics_version=semantics_version)
