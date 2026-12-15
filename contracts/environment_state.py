"""Versioned 21D environment restore; validate a private copy before publishing it."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any, Final

import gymnasium as gym
import numpy as np

from contracts.cohorts import COHORT_MODEL_VERSION, validate_live_task_cohorts
from contracts.task_execution import TASK_EXECUTION_SEMANTICS_VERSION, execution_state_from_task

ENVIRONMENT_STATE_VERSION: Final = 'idc-price-env-state-v1'
ENVELOPE_KEYS = frozenset(('version', 'task_execution_semantics_version', 'task_model_version',
                           'construction_identity', 'state'))
# Only explicitly named runtime coordinates may differ from the receiving scenario.
DYNAMIC = frozenset(('current_step', 'tasks', 'Q_t', 'prev_action', 'prev_loads',
    'bess_soc', 'bess_energy_kWh', 'forecast_rng', '_np_random', '_np_random_seed',
    'lambda_t', 'true_task_arrival_profile', 'task_arrival_forecast',
    'deadline_miss_task_ids', '_settlement_done', 'episode_peak_power_kW',
    'episode_grid_peak_power_kW', 'last_planned_capacity_per_step',
    'last_planned_capacity_rate_work_per_hour', 'terminal_leftover_work',
    'terminal_deadline_miss_count', 'terminal_soc_recovery_kwh',
    'terminal_service_violation', 'terminal_settlement_penalty',
    'total_energy_kWh', 'total_idc_energy_kWh', 'total_grid_energy_kWh', 'total_cost',
    'total_carbon_emission', 'total_carbon_cost', 'total_completed_work',
    'total_bess_charge_kWh', 'total_bess_discharge_kWh', 'total_bess_degradation_cost',
    'total_pv_available_kWh', 'total_pv_used_kWh', 'total_pv_curtail_kWh',
    'total_wind_available_kWh', 'total_wind_used_kWh', 'total_wind_curtail_kWh',
    'total_peak_excess_kW_hour', 'total_grid_peak_excess_kW_hour', 'total_objective_cost',
    'total_pause_count', 'total_resume_count', 'total_non_interruptible_interruption_count'))
TASK_DEFINITION = ('task_id', 'profile_key', 'name', 'arrival_time', 'duration', 'load_profile',
                   'workload', 'deadline', 'priority', 'interruptible', 'parallelizable', 'cohort')
TASK_COUNTS = ('pause_count', 'resume_count', 'non_interruptible_interruption_count')


def _canonical(value: Any) -> Any:
    if value is None or type(value) in (str, int, bool):
        return value
    if isinstance(value, (float, np.floating)):
        return ['float', float(value).hex()]
    if isinstance(value, np.integer):
        return ['numpy-int', str(value.dtype), int(value)]
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'biuf':
            raise ValueError('unsupported identity array dtype')
        return ['array', value.dtype.str, list(value.shape), value.tobytes(order='C').hex()]
    if isinstance(value, gym.spaces.Box):
        return ['Box', _canonical(value.low), _canonical(value.high), str(value.dtype)]
    if isinstance(value, Mapping):
        if any(type(k) is not str for k in value):
            raise ValueError('identity mappings require string keys')
        return {k: _canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_canonical(v) for v in value]]
    if hasattr(value, 'model_dump'):
        return _canonical(value.model_dump(mode='json'))
    raise ValueError(f'unsupported construction identity type: {type(value).__name__}')


def _task_definition(task) -> dict:
    from idc_model.task import Task
    if type(task) is not Task:
        raise ValueError('explicit current Task object is required')
    definition = {key: getattr(task, key) for key in TASK_DEFINITION}
    if task.response_mode is not None:
        definition["response_mode"] = task.response_mode
    return definition


def construction_identity(state: dict) -> str:
    """Bind all non-runtime fields, live model hardware, and immutable Task definitions."""
    static = {}
    for key, value in sorted(state.items()):
        if key in DYNAMIC:
            continue
        if key == 'model':
            static[key] = _canonical({k: v for k, v in vars(value).items()
                                     if k not in ('task_rng', 'server_rng')})
        elif key == 'formal_injection' and value is not None:
            from scenario.env_injection import _provenance_hash
            static[key] = [_provenance_hash(value), value.provenance_hash]
        else:
            static[key] = _canonical(value)
    static['task_definitions'] = _canonical([_task_definition(t) for t in state['tasks']])
    return hashlib.sha256(json.dumps(static, sort_keys=True).encode()).hexdigest()


def dump_environment_state(env) -> dict:
    state = copy.deepcopy(vars(env))
    return dict(version=ENVIRONMENT_STATE_VERSION,
        task_execution_semantics_version=TASK_EXECUTION_SEMANTICS_VERSION,
        task_model_version=state.get('task_model_version'),
        construction_identity=construction_identity(state), state=state)


def _finite(value, *, nonnegative=False) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not np.isrealobj(value) or not math.isfinite(value)
            or (nonnegative and value < 0)):
        raise ValueError('environment runtime coordinate must be finite real data')
    return float(value)


def _array(value, shape) -> np.ndarray:
    if (not isinstance(value, np.ndarray) or value.shape != shape
            or value.dtype.kind not in 'iuf' or not np.isfinite(value).all()):
        raise ValueError('environment array shape/domain differs from scenario')
    return value


def _rng(value, reference) -> None:
    if (not isinstance(value, np.random.Generator)
            or not isinstance(reference, np.random.Generator)
            or type(value.bit_generator) is not type(reference.bit_generator)):
        raise ValueError('explicit matching environment RNG is required')
    trial = type(reference.bit_generator)(0)
    trial.state = copy.deepcopy(value.bit_generator.state)


def _close_sum(actual: float, expected: float, *, terms: int) -> None:
    # Bound ordinary binary64 accumulation error; no work/completion is discarded.
    # Finite inputs can overflow while reconstructing an energy/service total.
    # An infinite tolerance must never turn that undefined comparison into proof.
    _finite(actual)
    _finite(expected)
    allowance = math.ulp(max(abs(actual), abs(expected))) * max(1, terms)
    if not math.isfinite(allowance):
        raise ValueError('environment aggregate ledger allowance must be finite')
    if abs(actual-expected) > allowance:
        raise ValueError('environment accumulated ledger differs from recorded service/energy')


def _validate_runtime(state: dict, reference: dict) -> None:
    step, horizon, model = state['current_step'], state['horizon'], state['model']
    if type(step) is not int or not 0 <= step <= horizon:
        raise ValueError('environment current step must be an integer in the episode')
    if (state['action_dim'] != model.N+1 or type(model.N) is not int or model.N <= 0
            or np.any(_array(model.C_server, (model.N,)) <= 0)):
        raise ValueError('environment hardware/action domain differs from current contract')
    _rng(state['forecast_rng'], reference['forecast_rng'])
    _rng(state['_np_random'], reference['_np_random'])
    for key in ('task_rng', 'server_rng'):
        _rng(getattr(model, key), getattr(reference['model'], key))
    for key, value in state.items():
        if key in DYNAMIC and (key.startswith(('total_', 'terminal_', 'episode_'))
                              or key.startswith('last_planned_')):
            _finite(value, nonnegative=key not in (
                'total_cost', 'total_objective_cost', 'total_carbon_cost'))
    for key in ('total_pause_count', 'total_resume_count',
                'total_non_interruptible_interruption_count', 'terminal_deadline_miss_count',
                'terminal_service_violation'):
        if type(state[key]) is not int or state[key] < 0:
            raise ValueError('environment runtime counts must be nonnegative integers')
    if (type(state['_settlement_done']) is not bool
            or state['_settlement_done'] != (step == horizon)):
        raise ValueError('environment settlement boundary differs from current step')
    actions = _array(state['prev_action'], (model.N+1,))
    loads = _array(state['prev_loads'], (model.N,))
    if (np.any(actions[:-1] < 0) or np.any(actions[:-1] > 1) or not -1 <= actions[-1] <= 1
            or np.any(loads < 0) or np.any(loads > 1)):
        raise ValueError('environment previous action/load is outside the physical domain')
    soc, energy = _finite(state['bess_soc']), _finite(state['bess_energy_kWh'])
    capacity = state['bess_capacity_kWh']
    if (not state['bess_soc_min'] <= soc <= state['bess_soc_max'] or capacity <= 0
            or not (energy == soc*capacity or soc == energy/capacity)):
        raise ValueError('environment SOC and actual stored energy disagree')
    charge = _finite(state['total_bess_charge_kWh'], nonnegative=True)
    discharge = _finite(state['total_bess_discharge_kWh'], nonnegative=True)
    initial_soc = min(max(state['bess_soc_init'], state['bess_soc_min']), state['bess_soc_max'])
    expected_energy = (initial_soc*capacity+charge*state['bess_charge_efficiency']
                       -discharge/state['bess_discharge_efficiency'])
    _close_sum(energy, expected_energy, terms=4*(step+1))
    tasks = state['tasks']
    if not isinstance(tasks, list) or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError('environment Task list/identities are invalid')
    total_work, event_count = 0., 0
    for task in tasks:
        _task_definition(task)
        if (type(task.task_id) is not int or type(task.arrival_time) is not int
                or task.arrival_time < 0 or type(task.deadline) is not int or task.deadline < 0
                or type(task.interruptible) is not bool or type(task.parallelizable) is not bool):
            raise ValueError('environment Task metadata must be explicit current values')
        _finite(task.workload, nonnegative=True)
        _finite(task.priority)
        _array(task.load_profile, (task.duration,))
        execution_state_from_task(task, step=step)
        if any(event['hour'] < task.arrival_time for event in task.execution_log):
            raise ValueError('environment Task cannot receive service before arrival')
        if (task.status not in ('not_arrived', 'waiting', 'running', 'paused', 'finished', 'failed')
                or (task.status == 'finished' and task.remaining_work > 0)
                or (task.arrival_time > step and task.status != 'not_arrived')
                or (task.arrival_time <= step < horizon and task.status == 'not_arrived')):
            raise ValueError('environment Task status hides work or differs from arrival boundary')
        for key in TASK_COUNTS:
            if type(getattr(task, key)) is not int or getattr(task, key) < 0:
                raise ValueError('environment Task runtime count is invalid')
        if type(task.is_paused) is not bool:
            raise ValueError('environment Task pause metadata must be explicit')
        total_work += sum(e['work'] for e in task.execution_log)
        event_count += len(task.execution_log)
    _close_sum(_finite(state['total_completed_work'], nonnegative=True), total_work,
               terms=event_count+step+1)
    expected_queue = float(sum(t.remaining_work for t in tasks
                               if t.status not in ('finished', 'not_arrived')))
    if _finite(state['Q_t'], nonnegative=True) != expected_queue:
        raise ValueError('environment queue differs from actual visible Task ledger')
    ids = state['deadline_miss_task_ids']
    if (not isinstance(ids, set) or any(type(i) is not int for i in ids)
            or not ids <= {t.task_id for t in tasks}):
        raise ValueError('environment deadline identities differ from actual Task inventory')
    for key in ('lambda_t', 'true_task_arrival_profile', 'task_arrival_forecast'):
        _array(state[key], (horizon,))
    if state['formal']:
        _validate_formal(state)
    else:
        if state.get('task_model_version') is not None or any(t.cohort is not None for t in tasks):
            raise ValueError('cohort environment restore requires explicit formal scenario binding')
        expected_arrival = model.build_task_arrival_curve(tasks, horizon)
        if not np.array_equal(state['true_task_arrival_profile'], expected_arrival):
            raise ValueError('debug arrival truth differs from original Task definitions')
    if not np.array_equal(state['lambda_t'], state['true_task_arrival_profile']):
        raise ValueError('environment arrival ledgers differ')


def _validate_formal(state: dict) -> None:
    from scenario.env_injection import (
        _provenance_hash,
        materialize_pristine_tasks,
        validate_partition_injection,
    )
    inj = state['formal_injection']
    if inj.provenance_hash != _provenance_hash(inj):
        raise ValueError('formal injection bytes differ from their original provenance')
    validate_partition_injection(inj, model=state['model'], server_seed=state['model'].server_seed,
        delta_t_hours=state['delta_t_hours'], max_task_load=state['max_task_load_per_server'])
    expected = (state['model'].create_initial_backlog_task(state['initial_Q']),
                *materialize_pristine_tasks(inj))
    if _canonical([_task_definition(t) for t in expected]) != _canonical(
            [_task_definition(t) for t in state['tasks']]):
        raise ValueError('formal live Task definitions differ from complete original injection')
    validate_live_task_cohorts(state['tasks'], step=state['current_step'],
        task_model_version=state.get('task_model_version'), require_current=True)
    if (not np.array_equal(state['task_arrival_forecast'], np.asarray(inj.arrival_forecast))
            or not np.array_equal(state['true_task_arrival_profile'],
                                  np.asarray(inj.ledger_micro, dtype=np.float64)/1_000_000)):
        raise ValueError('formal arrival channels differ from original declared injection')


def prepare_environment_state(env, envelope: dict) -> dict:
    """Deep copy first; no receiving object is changed until every check succeeds."""
    if not isinstance(envelope, dict) or any(type(k) is not str for k in envelope):
        raise TypeError('environment state must be a dictionary with string keys')
    prepared = copy.deepcopy(envelope)
    if not isinstance(prepared, dict) or set(prepared) != ENVELOPE_KEYS:
        raise ValueError('explicit versioned environment state envelope is required')
    if (prepared['version'] != ENVIRONMENT_STATE_VERSION
            or prepared['task_execution_semantics_version'] != TASK_EXECUTION_SEMANTICS_VERSION
            or prepared['task_model_version'] not in (None, COHORT_MODEL_VERSION)):
        raise ValueError('current environment/task execution/model versions are required')
    state = prepared['state']
    if not isinstance(state, dict) or any(type(k) is not str for k in state):
        raise TypeError('environment payload must be a dictionary with string keys')
    try:
        optional = {'last_planned_capacity_per_step', 'last_planned_capacity_rate_work_per_hour'}
        if set(state)-optional != set(vars(env))-optional:
            raise ValueError('environment runtime field inventory differs; cannot fill old fields')
        if type(state['model']) is not type(vars(env)['model']):
            raise ValueError('environment model implementation type differs from receiver')
        if (prepared['task_model_version'] != state.get('task_model_version')
                or prepared['task_model_version'] != getattr(env, 'task_model_version', None)
                or prepared['construction_identity'] != construction_identity(state)
                or prepared['construction_identity'] != construction_identity(vars(env))):
            raise ValueError('environment construction identity or task model differs')
        _validate_runtime(state, vars(env))
    except (AttributeError, KeyError, OverflowError, ZeroDivisionError) as error:
        raise ValueError(
            'environment state is incomplete or outside its declared domain') from error
    return dict(state)
