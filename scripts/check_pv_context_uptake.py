"""Read the four-batch checkpoints and measure actual uptake on unfitted train windows."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.pv_context_policy import fresh_policy, FOLLOW_PROTOCOL, FOLLOW_REWARD
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.check_pv_surplus_repair import PAIRS
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.diagnose_pv60_absorption import SOURCE, account, flatten
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_economic_repair import summarize

EXTRA = ((72, 200003), (116, 200003), (172, 200003), (196, 200003))
OLD = ROOT.parent/'pv60-storage-only/runs/pv60_storage_only_4b_s0_20261115'


UNSEEN = ((28, 200004), (44, 200004), (100, 200004), (132, 200004))


def meters(days):
    head = days[:4]
    s = readings(head)
    by_limit = account(head)
    steps = flatten(head)
    room = missed = 0.
    for step, spare, charged in zip(steps, s['spare'], s['solar_charge'], strict=True):
        b = step['bounds']
        if spare > 0. and b.get('required_charge_kwh', 0.) < 1e-6:
            possible = min(spare, 10., max(0., (b['energy_interval_kwh'][1] - b['start_kwh'])/.95))
            room += possible
            missed += max(0., possible-charged)
    selected = residual = stored = grid_error = 0.
    for step, spare, grid_charge, charged in zip(steps, s['spare'], s['grid_charge'], s['solar_charge'], strict=True):
        b = step['bounds']
        if 'pv_charge_limit_kw' in b:
            selected += 1
            reserve = max(0., (b['energy_interval_kwh'][0]-b['start_kwh'])/.95)
            possible = min(spare, 10., b['pv_charge_limit_kw']*.5)
            assert abs(charged-possible) < 1e-6
            residual += possible
            stored += charged
            grid_error += max(0., grid_charge-max(0., reserve-spare))
    assert grid_error < 1e-5
    result = summarize(days)
    return dict(follow_slots=selected, follow_available=residual, follow_stored=stored, follow_extra_grid=grid_error, spare_kwh=float(s['spare'].sum()), stored_kwh=float(s['solar_charge'].sum()),
                expensive_grid_charge_kwh=float(s['grid_charge'][s['price'] >= PRICE_REFERENCE].sum()),
                grid_charge_kwh=float(s['grid_charge'].sum()), missed_with_room_kwh=by_limit.get('unused', 0.),
                discretionary_available=room, discretionary_stored=room-missed, limits=by_limit,
                due=result['due'], missed=result['due']-result['on_time'])


def replay(job):
    source, folder, offset, seed = job
    binding = json.loads((source/'registration.json').read_text())
    dates = binding['train_origins'][offset:offset+6]
    queue_file = SOURCE/f'batch_{offset//4:03}.json.gz'
    queue = traces(queue_file)[-1]['next_task_queue']
    assert queue['next_origin'] == dates[0] and queue['day_index'] == offset
    key = f'paired_{offset}_{seed}'
    arms = {}
    for stage in ('initialization', 'fitted', 'boundary', 'fixed'):
        if stage == 'fixed':
            model = ResearchReference('fixed')
        else:
            ck = read_checkpoint(source/(stage+'.pt'))
            assert ck['schema'] == binding['protocol'] and ck['binding'] == digest(binding)
            model = fresh_policy(binding['protocol'])
            model.load_state_dict(ck['policy'])
        arms[stage] = run_trajectory(model, binding['config'], dates, queue, seed, folder, key+'_'+stage)
    previous = None
    if (offset, seed) in PAIRS:
        path = OLD/(key+'_storage.json.gz')
        tail = OLD/(key+'_storage_tail.json.gz')
        evidence = json.loads((OLD/'report.json').read_text())
        for p in [path, tail]:
            assert sha(p) == evidence['sha256'][p.name]
        old = traces(path) + traces(tail)
        previous = dict(meters=meters(old), comparison=compare(old, arms['boundary']))
        init = evidence['pairs'][PAIRS.index((offset, seed))]['controls']['initial']['meters']
        if binding['protocol'] not in (FOLLOW_PROTOCOL, FOLLOW_REWARD):
            assert abs(meters(arms['initialization'])['stored_kwh']-init['solar_charge_kwh']) < 1e-7
    return dict(offset=offset, seed=seed, dates=dates, opening_sha256=digest(queue),
                meters={k:meters(v) for k,v in arms.items()}, ordinary_ppo=previous,
                comparisons={k:compare(v, arms['boundary']) for k,v in arms.items() if k!='boundary'})


def check(folder, source):
    reg = json.loads((source/'registration.json').read_text())
    audited = source.with_name(source.name+'_audit')/'report.json'
    audit = json.loads(audited.read_text())
    assert audit['verification_passed'] and audit['actor_steps'] == 768
    old_hashes = json.loads((ROOT/'docs/research/2026-11-15-v55-storage-only.json').read_text())['host_evidence']
    assert sha(OLD/'report.json') == old_hashes[f'runs/{OLD.name}/report.json']
    cases = PAIRS+EXTRA+(UNSEEN if reg['protocol'] in (FOLLOW_PROTOCOL, FOLLOW_REWARD) else ())
    assert min(o for o,_ in cases) >= max(max(reg['fit_offsets'])+6, 4*reg['batches'])
    spec = dict(source=str(source), audit=sha(audited), report=sha(source/'report.json'), protocol=reg['protocol'],
                registration=sha(source/'registration.json'), cases=cases, ordinary_ppo=sha(OLD/'report.json'),
                script=sha(Path(__file__)), fit_offsets=reg['fit_offsets'])
    atomic_json(folder/'registration.json', spec)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn'),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pairs = list(pool.map(replay, [(source,folder,o,s) for o,s in cases]))
    result = dict(pairs=pairs, checkpoints={k:sha(source/(k+'.pt')) for k in ('initialization','fitted','boundary')},
                  trajectories={p.name:sha(p) for p in folder.glob('*.gz')})
    metrics = [dict(offset=p['offset'], seed=p['seed'], stage=k,
                    **{n:v for n,v in m.items() if n!='limits'}) for p in pairs for k,m in p['meters'].items()]
    write_run(folder.name, config=spec, report=result, metrics=pd.DataFrame(metrics), seed=reg['seed'],
              data_hash=MODEL_SHA, scenario_hash=reg['scenario_hash'], dependency_lock_hash=sha(ROOT/'uv.lock'),
              command=f'python -m scripts.check_pv_context_uptake --source {source} --run {folder.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', required=True, type=Path)
    args = parser.parse_args()
    guarded(args.run, check, args.source.resolve())
