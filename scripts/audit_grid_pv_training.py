"""Read-only verification of the completed active-time research run and held-out-free reports."""
import argparse
import gzip
import hashlib
import json
from math import isclose
import sys

import numpy as np
import pandas as pd
import torch

from runs.writer import run_path, write_run
from safe_rl_v2.coordinated_economic import CoordinatedEconomicPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.compare_research_candidate import require_scenario_binding
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest, atomic_json
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_economic_repair import summarize, matched


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def traces(path):
    with gzip.open(path,'rt') as stream:return json.load(stream)


def delivered(rows):
    work={}
    for row in rows:
        for step in row['action_trace']:
            for task,amount in step['served'].items():work[task]=work.get(task,0.)+amount
    return work


def compare(left,right):
    a,b=summarize(left),summarize(right);wa,wb=delivered(left),delivered(right)
    per_task=max((abs(wa.get(k,0.)-wb.get(k,0.)) for k in wa.keys()|wb.keys()),default=0.)
    equal=matched(a,b) and per_task<=1e-7
    return dict(matched=equal,per_task_max_work_delta=per_task,
        bill_delta=b['bill_plus_wear_sgd']-a['bill_plus_wear_sgd'],carbon_delta=b['carbon_kg']-a['carbon_kg'],
        comparable_bill_delta=b['bill_plus_wear_sgd']-a['bill_plus_wear_sgd'] if equal else None,
        comparable_carbon_delta=b['carbon_kg']-a['carbon_kg'] if equal else None,
        work_delta=b['work']-a['work'],pending_equal=a['pending']==b['pending'],
        low_task_delta=b['bands']['low']-a['bands']['low'],high_task_delta=b['bands']['high']-a['bands']['high'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',required=True);ap.add_argument('--run',required=True);args=ap.parse_args()
    source=run_path(args.source,ROOT/'runs');folder=run_path(args.run,ROOT/'runs')
    if folder.exists():raise FileExistsError(folder)
    binding=json.loads((source/'registration.json').read_text())
    require_scenario_binding(binding,'pv25')
    report=json.loads((source/'report.json').read_text());manifest=json.loads((source/'manifest.json').read_text())
    if manifest['status']!='success':raise ValueError('source run is not complete')
    for name,expected in binding['source_hashes'].items():
        if sha(ROOT/name)!=expected:raise ValueError('source changed: '+name)
    for name,expected in report['sha256'].items():
        if sha(source/name)!=expected:raise ValueError('artifact changed: '+name)
    initial=read_checkpoint(source/'initialization.pt');final=read_checkpoint(source/'boundary.pt')
    torch.manual_seed(binding['seed']);fresh=CoordinatedEconomicPolicy()
    if (initial['binding']!=digest(binding) or final['binding']!=digest(binding)
        or policy_state_hash(fresh.state_dict())!=policy_state_hash(initial['policy'])
        or initial['optimizer']['state'] or initial['cursor']!=0 or not final['closed']):
        raise ValueError('initialization or final checkpoint contract failed')
    for key in ['optimizer','rng','shuffle','torch_rng','next_task_queue','next_start_kwh',
                'day_multiplier','optimizer_updates','active_seconds','journal']:
        if key not in final:raise ValueError('incomplete checkpoint: '+key)
    chain=digest(binding);elapsed=0.;energy=50.;queue=None;metric_rows=[]
    total_misses=0;failure_days=0;transitions=0
    for cursor in range(1,final['cursor']+1):
        trace=source/f'batch_{cursor:05}.json.gz';stats_path=source/f'batch_{cursor:05}_stats.json'
        rows=traces(trace);stats=json.loads(stats_path.read_text())
        expected=[binding['train_origins'][(4*(cursor-1)+i)%len(binding['train_origins'])] for i in range(4)]
        if [r['origin'] for r in rows]!=expected or stats['batch']!=cursor or stats['seconds']<=elapsed:
            raise ValueError('training date/time journal failed')
        if cursor==final['cursor'] and binding['requested_active_seconds'] is not None and elapsed<binding['requested_active_seconds']:
            raise ValueError('time run closed before reaching the requested budget')
        elapsed=stats['seconds'];chain=digest([chain,sha(trace),sha(stats_path)])
        misses=0
        for row in rows:
            if not isclose(row['inventory']['initial_energy_kwh'],energy,abs_tol=1e-7,rel_tol=0):
                raise ValueError('overnight battery discontinuity')
            if queue is not None and not isclose(row['task_flow']['opening_work'],queue,abs_tol=1e-7,rel_tol=0):
                raise ValueError('overnight work discontinuity')
            for t in row['action_trace']:
                energy+=.95*t['charge_kwh']-t['discharge_kwh']/.95;transitions+=1
                if (not isclose(energy,t['end_kwh'],abs_tol=1e-7,rel_tol=0)
                    or not 10-1e-7<=energy<=90+1e-7 or t['grid_kw']>18+1e-6
                    or min(t['charge_kwh'],t['discharge_kwh'])>1e-9
                    or t['old_raw_log_prob'] is None):raise ValueError('physical/probability trace failure')
            energy=row['inventory']['final_energy_kwh'];queue=row['task_flow']['closing_work']
            service=row['record']['service'];misses+=service['due_in_episode_tasks']-service['on_time_due_tasks']
            failure_days+=row['daily_failure']
        if misses!=stats['strict_due_misses']:raise ValueError('strict service counter differs')
        total_misses+=misses;metric_rows.append(stats)
    if (chain!=final['journal'] or elapsed!=final['active_seconds']
        or transitions!=report['training']['steps'] or not isclose(energy,50.,abs_tol=1e-6,rel_tol=0)
        or final['next_start_kwh']!=energy or total_misses!=report['training']['strict_due_misses']):
        raise ValueError('final journal/budget/inventory mismatch')
    outcomes={};comparisons={}
    for suffix in ['', '_four']:
        stages={name:traces(source/(name+suffix+'.json.gz')) for name in ['neutral','initial','final']}
        for name,rows in stages.items():
            summary=summarize(rows)
            if summary!=report[name+suffix]:raise ValueError('summary replay mismatch')
            free=[t for row in rows[:-1] for t in row['action_trace']]
            summary['autonomous_discharge_kwh']=sum(t['discharge_kwh'] for t in free)
            summary['autonomous_charge_slots']=sum(t['charge_kwh']>1e-9 for t in free)
            summary['autonomous_discharge_slots']=sum(t['discharge_kwh']>1e-9 for t in free)
            summary['restore_work']=sum(t['restore_work'] for row in rows for t in row['action_trace'])
            outcomes[name+suffix]=summary
        comparisons['eight_day' if suffix=='' else 'four_day']={name:compare(stages[name],stages['final']) for name in ['neutral','initial']}
    result=dict(verification_passed=True,source=args.source,training=report['training'],
        strict_misses=total_misses,threshold_failure_days=failure_days,
        source_hashes_verified=len(binding['source_hashes']),artifact_hashes_verified=len(report['sha256']),
        initialization='independently reproduced fresh seed0, empty optimizer',
        policy_changed=policy_state_hash(initial['policy'])!=policy_state_hash(final['policy']),
        outcomes=outcomes,comparisons=comparisons,original_learning_acceptance=report['learning_acceptance'],
        scope='registered training dates only; engineering completion does not imply economic success or generalization')
    spec=dict(source=args.source,registration_sha256=sha(source/'registration.json'),
        checkpoint_sha256=sha(source/'boundary.pt'),source_report_sha256=sha(source/'report.json'),
        audit_script_sha256=sha(ROOT/'scripts/audit_grid_pv_training.py'))
    write_run(folder.name,config=spec,metrics=pd.DataFrame(metric_rows),report=result,
        command='python -m scripts.audit_grid_pv_training '+' '.join(sys.argv[1:]),seed=binding['seed'],
        data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'))
    print(json.dumps({k:result[k] for k in ['verification_passed','training','comparisons']},indent=2))


if __name__=='__main__':main()
