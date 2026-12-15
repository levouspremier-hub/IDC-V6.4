"""Train-only dispatch fit and once-frozen held-out comparison on the campus host."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import hashlib
import os
import pickle
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.task_window_policy import TaskWindowPolicy
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy
from scenario.env_injection import _provenance_hash
from scenario.splits import SPLIT_SPECS
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json, digest, replay_calendar
from scripts.ranked_train_inputs import ROOT, load_input
from scripts.storage_wait_study import meters as battery_meters, steps
from scripts.train_economic_repair import summarize

TRAIN = (8, 20, 32, 44, 60, 76, 90, 105, 120, 135, 150, 165, 178, 189, 202)
VALIDATION = tuple(range(1, 61, 6))
SEEDS = (210031, 210032)
CONFIRM = tuple(range(1,73,6))
LOCKED_CONFIRMATION = '258a9be5b150b2090f953d92222f593ba1aa1603b2b6e67475c6ca510d26eb8a'
CHOICES = tuple(product((8., 15.), (.12, .26, .40), (0., 6.)))
RELEASE = json.loads((ROOT/'configs/experiments/v6.0-R6.json').read_text())
BACKUP = Path(RELEASE['host_backup'])


@lru_cache(maxsize=1)
def registration():
    if sha(BACKUP/'registration.json') != RELEASE['copies']['registration.json']['sha256']:
        raise ValueError('R6 registration changed')
    return json.loads((BACKUP/'registration.json').read_text())


@lru_cache(maxsize=1)
def source():
    if sha(BACKUP/'R6.pt') != RELEASE['copies']['R6.pt']['sha256']:
        raise ValueError('R6 checkpoint changed')
    ck = read_checkpoint(BACKUP/'R6.pt')
    if ck['binding'] != digest(registration()):
        raise ValueError('R6 checkpoint and registration differ')
    return ck['policy']


@lru_cache(maxsize=1)
def tariff_library():
    return build_tariff_library(registration()['train_origins'])


def build_tariff_library(origins):
    excluded = {i for start in TRAIN for i in range(start, start+6)}
    return torch.tensor([load_input(origin).price_sgd_per_kwh
                         for i, origin in enumerate(origins) if i not in excluded], dtype=torch.float32)


def policy(arm, fit=None):
    if arm in ('fixed', 'joint_rule'):
        return ResearchReference(arm)
    if arm == 'R6':
        model = ServiceStorageWaitPolicy()
        model.load_state_dict(source())
    else:
        model = TaskWindowPolicy()
        if fit:
            ck = read_checkpoint(fit/'candidate.pt')
            reg = json.loads((fit/'registration.json').read_text())
            actor_path = 'safe_rl_v2/task_window_policy.py'
            if (ck['parent_sha256'] != RELEASE['copies']['R6.pt']['sha256']
                    or ck['registration'] != digest(reg) or reg['split'] != 'train'
                    or sha(ROOT/actor_path) != reg['code'][actor_path]):
                raise ValueError('candidate source, training registration or parent changed')
            model.tariff_days = torch.empty_like(ck['policy']['tariff_days'])
            model.load_state_dict(ck['policy'])
        else:
            missing, extra = model.load_state_dict(source(), strict=False)
            if set(missing) != {'tariff_days', 'dispatch_fit'} or extra:
                raise ValueError('unexpected R6 upgrade keys')
            model.tariff_days = tariff_library().clone()
            model.dispatch_fit.copy_(torch.tensor(CHOICES[int(arm)]))
    return model.eval()


@lru_cache(maxsize=12)
def heldout_input(origin, folder, split):
    spec = SPLIT_SPECS[split]
    start = pd.Timestamp(spec['start']) + pd.Timedelta(minutes=30*origin)
    directory = folder/'verified_inputs'
    entry = json.loads((directory/'inputs.json').read_text())[str(origin)]
    blob = (directory/f'{origin}.pkl').read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry['sha256']:
        raise ValueError('archived formal validation input changed')
    inj = pickle.loads(blob)
    if (inj.split != split or inj.start != start.isoformat()
            or not _provenance_hash(inj) == inj.provenance_hash == entry['provenance']):
        raise ValueError('validation input time or provenance mismatch')
    if (inj.local_origin != origin or inj.global_origin != spec['row_start']+origin
            or inj.global_origin < SPLIT_SPECS['train']['row_end_exclusive']):
        raise ValueError('held-out origin overlaps the training calendar')
    return inj


def energy(days):
    m = readings(days[:4])
    high = m['price'] >= .188
    deficit = np.maximum(m['site']-m['pv'], 0.)
    discharge = np.array([s['discharge_kwh'] for s in steps(days)])
    b = battery_meters(days)
    summary = summarize(days)
    return dict(**b, deficit=float(deficit[high].sum()), discharge=float(np.minimum(deficit, discharge)[high].sum()),
                direct=float(np.minimum(m['pv'], m['site']).sum()), bill=summary['cost_sgd'],
                wear_bill=summary['bill_plus_wear_sgd'], carbon=summary['carbon_kg'])


def read_days(folder, tag):
    return traces(folder/(tag+'.json.gz')) + traces(folder/(tag+'_tail.json.gz'))


def replay(job):
    folder, split, start, seed, arm, fit, model_factory, config = job
    if split == 'train':
        dates = registration()['train_origins'][start:start+6]
        loader = load_input
    else:
        dates = [48*i for i in range(start, start+6)]
        loader = lambda origin: heldout_input(origin, folder, split)
    tag = f'{start}_{arm}_{seed}'
    with replay_calendar(split, dates, loader), record_jobs():
        days = run_trajectory(model_factory(arm, fit), config, dates, None, seed, folder, tag)
    row = dict(start=start, seed=seed, arm=arm, energy=energy(days), tag=tag,
               input_hashes=[loader(d).provenance_hash for d in dates])
    if arm in ('fixed','joint_rule'):
        return row
    fixed = read_days(folder, f'{start}_fixed_{SEEDS[0]}')
    band = bands(fixed)
    for name in ('fixed','joint_rule','R6'):
        if name == 'R6' and arm == 'R6':
            continue
        ref = fixed if name == 'fixed' else read_days(folder, f'{start}_{name}_{seed if name=="R6" else SEEDS[0]}')
        r = relative(ref, days, band)
        row[name] = dict(match=r['matched'], low=r['shift']['low'], high=r['shift']['high'],
                         solar=r['shift']['solar'], ordinary=r['shift']['other'],
                         net=r['same_jobs_high_to_low']-r['same_jobs_low_to_high'],
                         per_task=r['per_task_max_work_delta'], pending=r['pending_equal'])
    return row


def run_jobs(folder, split, starts, arms, seeds, fit=None, model_factory=policy, config=None):
    config = registration()['config'] if config is None else config
    jobs = [(folder, split, start, seed, arm, fit, model_factory, config) for start,arm,seed in product(starts,arms,seeds)]
    # Keep each validation window in one worker per arm for its verified inputs.
    with ProcessPoolExecutor(max_workers=min(8,len(jobs)), mp_context=get_context('fork')) as pool:
        return list(pool.map(replay, jobs))


def ratio(rows, numerator, denominator):
    den = sum(r['energy'][denominator] for r in rows)
    return sum(r['energy'][numerator] for r in rows) / den if den > 0 else None


def assess(rows, baseline, seeds):
    by_date = []
    for start in sorted({r['start'] for r in rows}):
        pairs = [r for r in rows if r['start']==start and r['joint_rule']['match']]
        if {r['seed'] for r in pairs} != set(seeds):
            continue
        def avg(k):
            return float(np.mean([r['joint_rule'][k] for r in pairs]))
        by_date.append(dict(start=start, low=avg('low'), high=avg('high'), net=avg('net')))
    success = sum(x['low']>1e-7 and x['high'] < -1e-7 for x in by_date)
    nets = [x['net'] for x in by_date]
    lcb = None
    if nets:
        boot = np.random.default_rng(916).choice(nets, (20000,len(nets)), replace=True).mean(1)
        lcb = float(np.quantile(boot,.05))
    solar = ratio(rows,'stored','available')
    high = ratio(rows,'discharge','deficit')
    prior_solar = ratio(baseline,'stored','available')
    prior_high = ratio(baseline,'discharge','deficit')
    def total(items,key):
        return sum(r['energy'][key] for r in items)
    high_charge = total(rows,'voluntary')
    guard = (None not in (solar,high,prior_solar,prior_high) and solar >= .95 and
             solar+0.01 >= prior_solar and high+.01 >= prior_high and
             high_charge <= total(baseline,'voluntary')+1e-7 and
             all(r['energy']['missed'] <= b['energy']['missed'] for r,b in zip(
                 sorted(rows,key=lambda r:(r['start'],r['seed'])),
                 sorted(baseline,key=lambda r:(r['start'],r['seed'])),strict=True)))
    rate = success/len(by_date) if by_date else 0.
    return dict(dates=by_date,count=len(by_date),success=success,rate=rate,net_lcb=lcb,
                net_mean=float(np.mean(nets)) if nets else None,solar=solar,prior_solar=prior_solar,
                high=high,prior_high=prior_high,high_charge=high_charge,guard=guard,
                missed=total(rows,'missed'),prior_missed=total(baseline,'missed'),
                accepted=bool(len(by_date)>=5 and rate>=.8 and lcb is not None and lcb>0 and guard))


def experiment(folder, split, fit, archive=None, input_hash=None, *, train_seeds=SEEDS[:1],
               model_factory=policy, choices=CHOICES, extra_spec=None, command_module='scripts.r6_task_windows'):
    starts = {'train':TRAIN, 'validation':VALIDATION, 'test':CONFIRM}[split]
    if split=='test' and (fit is None or sha(fit/'candidate.pt') != LOCKED_CONFIRMATION):
        raise ValueError('independent confirmation is bound to one frozen task candidate')
    seeds = train_seeds if split=='train' else SEEDS
    spec = dict(split=split, starts=starts,seeds=seeds, choices=choices, parent=RELEASE['copies']['R6.pt']['sha256'],
                frozen_fit=sha(fit/'candidate.pt') if fit else None, scenario=registration()['scenario_hash'],
                code={p:sha(ROOT/p) for p in ('scripts/r6_task_windows.py','safe_rl_v2/task_window_policy.py',
                    'safe_rl_v2/compute_shift_policy.py','scripts/ranked_experiment.py','scenario/research_grid_pv.py')})
    spec.update(extra_spec or {})
    if split in ('validation','test'):
        # The original partition manifest pins the original producer's env source.
        # Run its verified builder there; consume its signed payload here just as R6 does for train.
        producer = Path('/srv/idc/input-producer')
        revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=producer,text=True).strip()
        if revision != 'df28fd32ea34ccb067d1fe1c999cd5935af62220':
            raise ValueError('unexpected signed-data producer revision')
        spec['input_producer'] = revision
        script = ROOT/'scripts/build_r6_window_inputs.py'
        spec['input_builder'] = sha(script)
        if archive is None:
            subprocess.run([sys.executable,'-c',script.read_text(),str(folder/'verified_inputs'),split],
                           check=True,cwd=producer,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
        else:
            if sha(archive/'inputs.json') != input_hash:
                raise ValueError('registered validation archive changed')
            (folder/'verified_inputs').symlink_to(archive.resolve(), target_is_directory=True)
        spec['validation_inputs'] = sha(folder/'verified_inputs/inputs.json')
    atomic_json(folder/'registration.json',spec)
    refs=run_jobs(folder,split,starts,('fixed','joint_rule'),SEEDS[:1])
    baseline=run_jobs(folder,split,starts,('R6',),seeds)
    atomic_json(folder/'references.json',refs+baseline)
    arms = tuple(str(i) for i in range(len(choices))) if split=='train' else ('candidate',)
    rows=run_jobs(folder,split,starts,arms,seeds,fit,model_factory)
    scores={a:assess([r for r in rows if r['arm']==a],baseline,seeds) for a in arms}
    winner=None
    if split=='train':
        # A failure is visible even when no variant passes all development gates.
        def ranking(a):
            s=scores[a]
            return (s['guard'], s['count']>=3, s['rate'], s['net_lcb'] if s['net_lcb'] is not None else -1e10)
        winner=max(arms,key=ranking)
        save_checkpoint(folder/'candidate.pt',dict(policy=model_factory(winner).state_dict(),parent_sha256=spec['parent'],
            schema='r6-task-window-fit-v1',choice=winner,registration=digest(spec)))
    report=dict(winner=winner,scores=scores,reference_score=assess(baseline,baseline,seeds),
                rows=rows,references=refs+baseline,
                files={p.name:sha(p) for p in folder.glob('*.json.gz')})
    write_run(folder.name,config=spec,report=report,metrics=pd.DataFrame(
              [dict(start=r['start'],seed=r['seed'],arm=r['arm'],**r['energy']) for r in refs+baseline+rows]),
              seed=seeds[0],data_hash=digest([r['input_hashes'] for r in refs]),
              scenario_hash=spec['scenario'],dependency_lock_hash=sha(ROOT/'uv.lock'),
              command=f'python -m {command_module} {split} {folder.name}' + (f' --fit {fit.name}' if fit else '')
              + (f' --inputs {archive} --inputs-sha256 {input_hash}' if archive else ''))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=('train','validation'))
    p.add_argument('run')
    p.add_argument('--fit')
    p.add_argument('--inputs', type=Path)
    p.add_argument('--inputs-sha256')
    args=p.parse_args()
    if bool(args.fit) != (args.split=='validation'):
        p.error('validation requires a frozen train-only fit')
    if bool(args.inputs) != bool(args.inputs_sha256) or (args.inputs and args.split!='validation'):
        p.error('external validation inputs require a registered file index hash')
    guarded(args.run,experiment,args.split,ROOT/'runs'/args.fit if args.fit else None,args.inputs,args.inputs_sha256)
