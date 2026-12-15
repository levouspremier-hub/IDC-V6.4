"""Versioned, explicitly modeled variants of signed training inputs; parent is immutable."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from scenario.env_injection import _provenance_hash

CONFIG = Path(__file__).resolve().parents[1] / 'configs/experiments/grid_pv_mixed_v1.json'


SURPLUS_CONFIG = CONFIG.with_name('grid_pv_surplus_v2.json')
CURRENT_SCENARIO = 'pv60_surplus'


def contract():
    """Frozen v1 contract with shared site physics and the original comparison scenarios."""
    value = json.loads(CONFIG.read_text())
    if value['schema'] != 'grid-pv-mixed-v1' or value['measured_site_claim']:
        raise ValueError('unrecognized research scenario contract')
    return value


def scenario_binding(name):
    cfg = contract()
    path = CONFIG
    if name == CURRENT_SCENARIO:
        path = SURPLUS_CONFIG
        cfg = json.loads(path.read_text())
        if (cfg['schema'] != 'grid-pv-surplus-v2' or cfg['default_scenario'] != name
                or cfg['measured_site_claim'] or cfg['base_contract_sha256'] != hashlib.sha256(CONFIG.read_bytes()).hexdigest()):
            raise ValueError('invalid surplus scenario or inherited hardware contract')
    if name not in cfg['scenarios']:
        raise ValueError(f'unknown research scenario: {name}')
    return dict(schema=cfg['schema'], name=name, assets=cfg['scenarios'][name],
                contract_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def binding_hash(name):
    return hashlib.sha256(json.dumps(scenario_binding(name), sort_keys=True).encode()).hexdigest()


def transform_input(parent, name, *, split='train'):
    """Scale issued forecasts and realized generation independently by nameplate only."""
    if split not in ('train', 'validation', 'test') or parent.split != split or _provenance_hash(parent) != parent.provenance_hash:
        raise ValueError('research variants require verified input in the requested split')
    if any(role.startswith('research_') for role, _ in parent.sources):
        raise ValueError('cannot transform an already transformed scenario')
    assets = scenario_binding(name)['assets']
    pv, wind = assets['pv_kwp'] / 500., assets['wind_kw'] / 800.
    forecasts = deepcopy(parent.causal_forecasts)
    forecasts['pv_forecast'] = tuple(x * pv for x in forecasts['pv_forecast'])
    forecasts['wind_forecast'] = tuple(x * wind for x in forecasts['wind_forecast'])
    result = replace(parent,
        local_pv_kw=tuple(x * pv for x in parent.local_pv_kw),
        wind_generation_kw=tuple(x * wind for x in parent.wind_generation_kw),
        causal_forecasts=forecasts, formal_refs=dict(parent.formal_refs),
        sources=parent.sources + (('research_parent', parent.provenance_hash),
                                 ('research_contract', binding_hash(name))),
        provenance_hash='')
    return replace(result, provenance_hash=_provenance_hash(result))


def bind_queue(queue, name):
    """Only pristine opening queues can acquire a new scenario identity."""
    key = binding_hash(name)
    old = queue.get('research_scenario_sha256')
    if old != key and (old is not None or queue['day_index'] != 0 or queue['tasks']):
        raise ValueError('cannot carry task inventory across research scenarios')
    return dict(queue, research_scenario_sha256=key)


def validate_hardware(env):
    h = contract()['hardware']
    expected = {'access_limit_kw': h['grid_limit_kw'], 'bess_capacity_kWh': h['bess_kwh'],
                'bess_charge_power_max_kW': h['bess_power_kw'],
                'bess_discharge_power_max_kW': h['bess_power_kw'],
                'bess_soc_min': h['soc_min'], 'bess_soc_max': h['soc_max'],
                'base_load': h['base_load'], 'max_task_load_per_server': h['max_task_load'],
                'bess_charge_efficiency': h['efficiency_each_way'],
                'bess_discharge_efficiency': h['efficiency_each_way'],
                'bess_degradation_cost_per_kWh': h['wear_sgd_per_kwh_throughput']}
    if any(getattr(env, k) != v for k, v in expected.items()) or env.model.N != h['server_groups'] or env.model.server_seed != h['server_seed']:
        raise ValueError('live hardware differs from research contract')


def validate_tasks(tasks):
    from envs.mixed_cloud import MIX, PROTOCOL, RESTORE_FRACTION
    cfg = contract()['workload']
    if MIX != cfg['shares_percent'] or PROTOCOL != cfg['protocol'] or RESTORE_FRACTION != cfg['training_resume_fraction']:
        raise ValueError('workload implementation differs from frozen contract')
    for t in tasks:
        kind = t.profile_key
        lo, hi = cfg['duration_steps'][kind]
        dlo, dhi = cfg['deadline_steps'][kind]
        if not (lo <= t.duration <= hi and dlo <= t.deadline <= dhi
                and t.requires_immediate_response == (kind == 'online')
                and t.interruptible == (kind in ('data_processing', 'model_training'))
                and t.parallelizable == (kind in ('online', 'model_training'))):
            raise ValueError('task SLA differs from frozen research contract')
