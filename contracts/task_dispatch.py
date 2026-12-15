"""Versioned immutable original task witness carried through correction to execution."""
from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from contracts.cohorts import COHORT_MODEL_VERSION, CohortMember, validate_cohort_inventory
from contracts.models import SystemSnapshot
from contracts.task_execution import (
    TASK_EXECUTION_SEMANTICS_VERSION,
    TaskExecutionState,
    execution_state_from_task,
    snapshot_execution_states,
    validate_task_execution_schedule,
)

Nonnegative = Annotated[float, Field(strict=True, ge=0., allow_inf_nan=False)]
Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class TaskDispatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    version: Literal['original-task-dispatch-v1'] = 'original-task-dispatch-v1'
    semantics_version: Literal['idc-task-execution-semantics-v1']
    task_model_version: str | None
    cohorts: tuple[CohortMember | None, ...]
    profile_keys: tuple[str | None, ...]
    step: StrictInt = Field(ge=0)
    delta_t_hours: Finite
    soc_kwh: Nonnegative
    storage_action: Annotated[float, Field(strict=True, ge=-1., le=1., allow_inf_nan=False)]
    group_capacity: tuple[Nonnegative, ...]
    states: tuple[TaskExecutionState, ...]
    task_rows: tuple[tuple[str, StrictInt, Finite, str], ...]
    schedule: tuple[tuple[tuple[Nonnegative, ...], ...], ...]

    def matrix(self) -> np.ndarray:
        if not self.states and all(not step for step in self.schedule):
            return np.empty((len(self.schedule), 0, len(self.group_capacity)), dtype=float)
        return np.asarray(self.schedule, dtype=float)

    def first_group_work(self) -> np.ndarray:
        matrix = self.matrix()[0]
        return np.asarray([math.fsum(float(row[g]) for row in matrix)
                           for g in range(len(self.group_capacity))])

    def compute_actions(self) -> list[float]:
        return [float(w/c) if c > 0. else 0. for w, c in
                zip(self.first_group_work(), self.group_capacity, strict=True)]


def validate_task_dispatch(dispatch: TaskDispatch) -> TaskDispatch:
    if not isinstance(dispatch, TaskDispatch):
        raise ValueError('versioned original task dispatch is required')
    value = TaskDispatch.model_validate(
        {k: getattr(dispatch, k) for k in TaskDispatch.model_fields})
    if value.delta_t_hours <= 0. or not value.group_capacity:
        raise ValueError('dispatch time step and group domain must be positive')
    if len(value.cohorts) != len(value.states) or len(value.profile_keys) != len(value.states):
        raise ValueError('dispatch cohort/profile metadata must cover every task')
    if value.task_model_version is None:
        if any(member is not None for member in value.cohorts):
            raise ValueError('dispatch requires explicit cohort model version')
    elif value.task_model_version != COHORT_MODEL_VERSION:
        raise ValueError('unknown dispatch cohort task model version')
    if len(value.task_rows) != len(value.states) or any(
            row[0] != state.task_id for row, state in
            zip(value.task_rows, value.states, strict=True)):
        raise ValueError('dispatch metadata differs from execution task identity')
    members = []
    if value.task_model_version is not None:
        for i, (state, profile, member) in enumerate(zip(
                value.states, value.profile_keys, value.cohorts, strict=True)):
            if not isinstance(profile, str) or not profile:
                raise ValueError('dispatch cohort model requires explicit profiles')
            if profile != 'E_micro_inference':
                if member is not None:
                    raise ValueError('dispatch non-E task has E cohort metadata')
                continue
            if not isinstance(member, CohortMember):
                raise ValueError('dispatch original E cohort member is required')
            initial = member.member_work_micro/member.work_unit_scale
            if (member.task_id != state.task_id or member.arrival_step > value.step
                    or member.arrival_step+member.deadline_steps != value.task_rows[i][1]
                    or initial != state.max_rate_work_per_step or state.remaining_work > initial
                    or state.interruptible or state.parallelizable):
                raise ValueError('dispatch cohort identity/work/deadline/flags differ from task')
            members.append(member)
        validate_cohort_inventory(members)
    matrix = value.matrix()
    validate_task_execution_schedule(value.states, matrix, step=value.step,
        horizon_steps=len(value.schedule), n_groups=len(value.group_capacity),
        semantics_version=value.semantics_version)
    for step in matrix:
        for g, capacity in enumerate(value.group_capacity):
            if math.fsum(float(row[g]) for row in step) > capacity:
                raise ValueError('dispatch original matrix exceeds group capacity')
    return value


def build_task_dispatch(
    snapshot: SystemSnapshot, schedule, *, storage_action: float,
) -> TaskDispatch:
    from contracts.validators import validate_snapshot
    validate_snapshot(snapshot)
    matrix = np.asarray(schedule)
    expected = (snapshot.planning_horizon_steps, len(snapshot.tasks),
                len(snapshot.group_work_capacity))
    if matrix.shape != expected or matrix.dtype.kind not in 'iuf':
        raise ValueError('dispatch requires original real H x task x group matrix')
    value = TaskDispatch(semantics_version=TASK_EXECUTION_SEMANTICS_VERSION,
        task_model_version=snapshot.task_model_version,
        cohorts=tuple(t.cohort for t in snapshot.tasks),
        profile_keys=tuple(t.profile_key for t in snapshot.tasks),
        step=snapshot.step, delta_t_hours=snapshot.delta_t_hours, soc_kwh=snapshot.soc_kwh,
        storage_action=storage_action, group_capacity=tuple(snapshot.group_work_capacity),
        states=snapshot_execution_states(snapshot),
        task_rows=tuple((t.task_id, t.deadline, t.priority, t.status) for t in snapshot.tasks),
        schedule=tuple(tuple(tuple(float(v) for v in row) for row in step) for step in matrix))
    return validate_task_dispatch(value)


def validate_dispatch_for_env(dispatch: TaskDispatch, env, action) -> TaskDispatch:
    value = validate_task_dispatch(dispatch)
    capacity = (np.asarray(env.model.C_server, dtype=np.float64) * float(env.delta_t_hours)
                * float(env.max_task_load_per_server))
    if (value.step != env.current_step or value.soc_kwh != env.bess_energy_kWh
            or value.delta_t_hours != env.delta_t_hours
            or value.group_capacity != tuple(capacity)):
        raise ValueError('dispatch step/SOC/time/group capacity differs from live environment')
    arrived = [t for t in env.tasks if t.arrival_time <= env.current_step]
    rows = tuple((str(t.task_id), t.latest_finish_time, float(t.priority), str(t.status))
                 for t in arrived)
    states = tuple(execution_state_from_task(t, step=env.current_step) for t in arrived)
    if (value.task_model_version != getattr(env, 'task_model_version', None)
            or value.cohorts != tuple(getattr(t, 'cohort', None) for t in arrived)
            or value.profile_keys != tuple(getattr(t, 'profile_key', None) for t in arrived)):
        raise ValueError('dispatch cohort/model/profile differs from live environment')
    if value.task_rows != rows or value.states != states:
        raise ValueError('dispatch task execution/metadata differs from live environment')
    expected = np.asarray([*value.compute_actions(), value.storage_action], dtype=np.float64)
    if not np.array_equal(action, expected):
        raise ValueError('dispatch action summary differs from original matrix/storage')
    return value
