"""Replay a completed fresh PV60 million-step run on the prior six train-only windows."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.storage_wait_policy import SERVICE_PROTOCOL, ServiceStorageWaitPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.compute_shift_meters import bands, meters as task_meters, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts import fit_v61_dispatch
from scripts.storage_wait_service import DATES, NOISE, MICRO, due_deficit
from scripts.storage_wait_study import meters as battery_meters, parallel, steps
from scripts.train_economic_repair import summarize

STAGES = ('initialization','fitted','actor_step_500160','boundary')


def read(path):
    return json.loads(path.read_text())


def measure(days, band):
    task = task_meters(days, band)
    task.pop('jobs')
    s = readings(days[:4])
    discharge = np.asarray([t['discharge_kwh'] for t in steps(days)])
    return dict(tasks=task, battery=battery_meters(days), missing_due_work=float(due_deficit(days)),
                purchase_sgd=summarize(days)['cost_sgd'], grid_charge_kwh=float(s['grid_charge'].sum()),
                discharge_kwh=float(discharge.sum()),
                deficit_served_by_discharge_kwh=float(np.minimum(discharge,np.maximum(0.,s['site']-s['pv'])).sum()),
                discharge_price_sum=float(discharge@s['price']),
                grid_charge_price_sum=float(s['grid_charge']@s['price']))


def replay(job):
    folder, source, off, noise = job
    reg = read(source/'registration.json')
    dates = reg['train_origins'][off:off+6]
    batch, index = divmod(off-1,4)
    queue = traces(source/f'batch_{batch+1:03}.json.gz')[index]['next_task_queue']
    assert queue['day_index']==off and queue['next_origin']==dates[0]
    arms = {}
    for name in ('fixed', *STAGES):
        model = ResearchReference('fixed')
        if name != 'fixed':
            model = (fit_v61_dispatch.new_policy(reg['train_origins'])
                     if reg['protocol']==fit_v61_dispatch.PROTOCOL else ServiceStorageWaitPolicy())
            model.load_state_dict(read_checkpoint(source/(name+'.pt'))['policy'])
        with record_jobs():
            arms[name]=run_trajectory(model,reg['config'],dates,queue,noise,folder,f'{off}_{noise}_{name}')
    band=bands(arms['fixed'])
    return dict(offset=off,seed=noise,dates=dates,queue_hash=digest(queue),
                stages={k:measure(v,band) for k,v in arms.items()},
                final_vs={k:relative(v,arms['boundary'],band) for k,v in arms.items() if k!='boundary'},
                vs_fixed={k:relative(arms['fixed'],arms[k],band) for k in STAGES})


def training_misses(source, training):
    counts = Counter()
    worst = 0.
    for batch in training['value_diagnostics']:
        if not batch['strict_misses']:
            continue
        for day in traces(source/f"batch_{batch['batch']:03}.json.gz"):
            service=day['record']['service']
            n=service['due_in_episode_tasks']-service['on_time_due_tasks']
            if n:
                deficit=due_deficit([day])
                counts['misses']+=n
                counts['days_with_misses']+=1
                if deficit >= MICRO:
                    counts['days_missing_at_least_one_microwork']+=1
                    counts['misses_on_these_days']+=n
                worst=max(worst,float(deficit))
    assert counts['misses']==training['training']['strict_misses']
    return dict(counts,max_daily_missing_work=worst)


def study(folder,source):
    reg=read(source/'registration.json')
    training=read(source/'report.json')
    assert read(source/'manifest.json')['status']=='success' and reg['protocol'] in (SERVICE_PROTOCOL, fit_v61_dispatch.PROTOCOL)
    assert training['training']['actor_steps']==1_000_128
    spec=dict(source=str(source),source_report_sha256=sha(source/'report.json'),
              script_sha256=sha(Path(__file__)),protocol=reg['protocol'],
              dates=reg['train_origins'], offsets=DATES, execution_seeds=NOISE, stages=STAGES,
              split='train',opening='same queue from first training pass; 50 kWh',
              score='four policy days followed by two fixed days, identical cases for every checkpoint')
    atomic_json(folder/'registration.json',spec)
    for name in STAGES:
        f=source/(name+'.pt')
        assert sha(f)==training['sha256'][f.name]
        c=read_checkpoint(f)
        assert c['schema']==reg['protocol'] and c['binding']==digest(reg)
    cases=parallel(replay,[(folder,source,off,n) for off in DATES for n in NOISE])
    registered=[dict(seed=p['seed'],vs_fixed=p['vs_fixed'],vs_initial=p['vs_initial'],
                     final_bill=p['final']['bill_plus_wear_sgd'],final_carbon=p['final']['carbon_kg'],
                     final_due=p['final']['due'],final_on_time=p['final']['on_time'])
                for p in training['settled_comparisons']]
    result=dict(cases=cases,registered_window=registered,registration=spec,training=training['training'],
                registered_six_day_gate=training['economic_criterion_six_day'],
                registered_four_day_gate=training['economic_criterion_four_day'],
                four_day_comparisons=training['comparison'],training_misses=training_misses(source,training),
                checkpoint_hashes={k:training['sha256'][k+'.pt'] for k in STAGES},
                trajectories={f.name:sha(f) for f in folder.glob('*.json.gz')})
    metrics=pd.DataFrame([dict(offset=c['offset'],seed=c['seed'],**c['final_vs']['fixed']['shift'],
                               bill=c['final_vs']['fixed']['bill_delta'],carbon=c['final_vs']['fixed']['carbon_delta'],
                               matched=c['final_vs']['fixed']['matched']) for c in cases])
    write_run(folder.name, config=spec, metrics=metrics,report=result,seed=reg['seed'],
              command=f'python -m scripts.report_storage_wait_million --run {folder.name} --source {source.name}',
              data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True)
    ap.add_argument('--source',required=True)
    args=ap.parse_args()
    guarded(args.run,study,ROOT/'runs'/args.source)
