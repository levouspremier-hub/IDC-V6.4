"""Bounded fresh train-only repair acceptance. Never loads an old policy or overwrites a run."""
import argparse
from copy import deepcopy
import gzip,hashlib,io,json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from envs.mixed_cloud import mixed_queue
from runs.writer import write_run, run_path
from safe_rl_v2.economic_learning import EconomicPolicy,configure,update,PROTOCOL
from safe_rl_v2.formal_train_loop import build_optimizer
from safe_rl_v2.training_budget import budget_values, closing_batch
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.ranked_v3_learning import day_targets,update_day_multiplier
from scripts.ranked_experiment import episode,atomic_json,digest
from scripts.ranked_train_inputs import ROOT,registered,load_input,MODEL_SHA
from scripts.ranked_continuous_battery import bootstrap_day
from scripts.ranked_dispatch_2h import save_checkpoint,policy_state_hash
from scripts.ranked_v3_short import SOURCES as BASE_SOURCES

SOURCES=['safe_rl_v2/economic_learning.py','safe_rl_v2/ranked_policy.py','safe_rl_v2/ranked_learning.py','safe_rl_v2/battery_learning.py','scripts/train_economic_repair.py','scripts/ranked_experiment.py','scripts/ranked_continuous_battery.py','envs/ranked_scheduling_reward.py','safe_rl_v2/training_budget.py','envs/mixed_cloud.py','envs/overnight_tasks.py','envs/ranked_safe_wait.py','envs/ranked_dispatch.py','envs/ranked_service_energy.py','envs/ranked_group_power.py']

def summarize(rows):
    ts=[t for r in rows for t in r['action_trace']]
    pending={str(t['task_id']):{k:t[k] for k in ['remaining_work','status','is_paused']} for t in rows[-1]['next_task_queue']['tasks'] if t['remaining_work']>1e-8}
    band={k:0. for k in ['low','high','day']}
    for row in rows:
        trace=row['action_trace'];order=sorted(range(48),key=lambda i:trace[i]['price_sgd_per_kwh'])
        for name,slots in [('low',order[:12]),('high',order[-12:]),('day',range(48))]:band[name]+=sum(trace[i]['served_deferrable_work'] for i in slots)
    return dict(cost_sgd=sum(t['purchase_sgd'] for t in ts),wear_sgd=sum(t['wear_sgd'] for t in ts),bill_plus_wear_sgd=sum(t['purchase_sgd']+t['wear_sgd'] for t in ts),carbon_kg=sum(t['carbon_kg'] for t in ts),work=sum(t['completed_work'] for t in ts),reward=sum(t['ppo_reward'] for t in ts),on_time=sum(r['record']['service']['on_time_due_tasks'] for r in rows),due=sum(r['record']['service']['due_in_episode_tasks'] for r in rows),service_days=sum(r['record']['service_qualified'] for r in rows),opening_kwh=rows[0]['inventory']['initial_energy_kwh'],closing_kwh=rows[-1]['inventory']['final_energy_kwh'],closing_work=rows[-1]['task_flow']['closing_work'],pending=pending,charge_before_final_day_kwh=sum(t['charge_kwh'] for r in rows[:-1] for t in r['action_trace']),bands=band)

def matched(a,b):
    return (a['on_time']==a['due']==b['on_time']==b['due'] and math.isclose(a['work'],b['work'],abs_tol=1e-7,rel_tol=0) and a['pending']==b['pending'] and all(abs(x[k]-50)<1e-6 for x in [a,b] for k in ['opening_kwh','closing_kwh']))

def rollout(policy,cfg,rng,origins,folder,label,*,training=False,energy=50.,queue=None,closing=True,arm='D1',research_scenario=None):
    queue=mixed_queue(origins[0]) if queue is None else queue;rows=[];samples=[]
    for i,o in enumerate(origins):
        row,day=episode(o,arm,policy,rng,cfg,training,folder.name,v3=True,dispatch=True,price_dispatch=True,start_kwh=energy,safe_wait=True,task_queue=queue,closing_kwh=50. if closing and i==len(origins)-1 else None,research_scenario=research_scenario)
        if row['failure_detail'] or not row['inventory']['episode_complete']:raise ValueError('incomplete economic trajectory')
        for t in row['action_trace']:
            energy+=.95*t['charge_kwh']-t['discharge_kwh']/.95
            if not math.isclose(energy,t['end_kwh'],abs_tol=1e-7,rel_tol=0) or not 10-1e-8<=energy<=90+1e-8 or t['grid_kw']>18+1e-6 or min(t['charge_kwh'],t['discharge_kwh'])>1e-9:raise ValueError('physical contract violation')
        energy=row['inventory']['final_energy_kwh'];queue=row['next_task_queue'];rows.append(row)
        if day:day[-1].terminal=closing and i==len(origins)-1
        samples+=day
    with gzip.open(folder/(label+'.json.gz'),'wt') as f:json.dump(rows,f,allow_nan=False)
    return rows,samples,energy,queue

def parse_args():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);budget=ap.add_mutually_exclusive_group();budget.add_argument('--batches',type=int);budget.add_argument('--minutes',type=float);ap.add_argument('--eval-days',type=int,default=8);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--coordinated',action='store_true');ap.add_argument('--scenario',choices=['pv25','grid_only','pv12_5','pv50','legacy_rich']);args=ap.parse_args()
    args.batches,args.active_seconds=budget_values(args.batches,args.minutes)
    if not 4<=args.eval_days<=212:raise ValueError('invalid bounded diagnostic budget')
    return args

def run(args,folder):
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    origins,proof,source_cfg=registered();cfg=configure(source_cfg)
    policy_class=EconomicPolicy
    if args.coordinated:
        from safe_rl_v2.coordinated_economic import CoordinatedEconomicPolicy,configure as coordinated_config
        cfg=coordinated_config(source_cfg);policy_class=CoordinatedEconomicPolicy
        SOURCES.append('safe_rl_v2/coordinated_economic.py')
    for o in origins:load_input(o)
    scenario = None
    if args.scenario:
        from scenario.research_grid_pv import scenario_binding
        scenario = scenario_binding(args.scenario)
        SOURCES.extend(['scenario/research_grid_pv.py','configs/experiments/grid_pv_mixed_v1.json'])
    binding={'version':'v5.4-learning-r1','protocol':PROTOCOL,'seed':args.seed,'initialization':'fresh','batches':args.batches,'requested_active_seconds':args.active_seconds,'timing':'rollout including trajectory serialization + causal bootstrap + PPO update; excludes initialization, evaluation and checkpoint writes; final closing batch after time target','evaluation_origins':origins[:args.eval_days],'train_origins':origins,'config':cfg,'source_hashes':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sorted(set(SOURCES)|set(BASE_SOURCES))},'scenario_hash':digest(proof),'goal':'same service/work/pending/50 endpoints, lower real bills/carbon, autonomous charge and cheap-more/dear-less task trend'}
    binding['version']='v5.4-learning-r2' if args.coordinated else 'v5.4-learning-r1'
    if scenario is not None:
        binding.update(version=binding['version']+'-grid-pv-v1', research_scenario=scenario,
                       scenario_hash=digest([proof,scenario]),
                       goal='same service/work/pending/50 endpoints; real bill and carbon reduction; price trend and battery activity are diagnostics, allowing evidenced green-energy exceptions')
    binding['additional_four_day_check']=args.coordinated
    atomic_json(folder/'registration.json',binding)
    policy=policy_class();opt=build_optimizer(cfg,policy);rng,shuffle=_generators(args.seed);energy=50.;queue=mixed_queue(origins[0]);mult=0.;updates=0
    save_checkpoint(folder/'initialization.pt',dict(torch_rng=torch.get_rng_state(),active_seconds=0.,optimizer_updates=0,day_multiplier=0.,schema=PROTOCOL,binding=digest(binding),policy=policy.state_dict(),optimizer=opt.state_dict(),rng=rng.get_state(),shuffle=shuffle.get_state(),cursor=0,next_start_kwh=energy,next_task_queue=queue))
    atomic_json(folder/'initialization.json',dict(initialization='fresh',resumed_from=None,seed=args.seed,policy_sha256=policy_state_hash(policy.state_dict()),optimizer_state_entries=len(opt.state),scenario=scenario,opening_kwh=energy,opening_task_queue=queue))
    write_run(folder.name,config=binding,metrics=pd.DataFrame(),report={'phase':'initialization','initialization':'fresh'},command='python -m scripts.train_economic_repair '+' '.join(__import__('sys').argv[1:]),seed=args.seed,data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest(),status='running')
    report={};metric_rows=[]
    for name,arm in [('neutral','A'),('initial','D1')]:
        rows,_,_,_=rollout(policy,cfg,rng,origins[:args.eval_days],folder,name,arm=arm,research_scenario=args.scenario);report[name]=summarize(rows);print(name,json.dumps(report[name]),flush=True)
        if args.coordinated:
            rows,_,_,_=rollout(policy,cfg,rng,origins[:4],folder,name+'_four',arm=arm,research_scenario=args.scenario);report[name+'_four']=summarize(rows)
    elapsed=0.;cursor=0;chain=digest(binding)
    while True:
        started=time.monotonic()
        dates=[origins[(4*cursor+i)%len(origins)] for i in range(4)];closed=closing_batch(cursor,elapsed,args.batches,args.active_seconds)
        rows,batch,energy,queue=rollout(policy,cfg,rng,dates,folder,f'batch_{cursor+1:05}',training=True,energy=energy,queue=queue,closing=closed,research_scenario=args.scenario)
        if not closed:batch[-1].bootstrap_on_truncation=bootstrap_day(policy,origins[4*(cursor+1)%len(origins)],energy,queue,research_scenario=args.scenario)
        failures=[r['daily_failure'] for r in rows]
        da,dt,_=day_targets([[float(t.values[3]) for t in batch[i:i+48]] for i in range(0,len(batch),48)],failures)
        stats=update(batch,policy,opt,shuffle,cfg,daily=(torch.tensor(da),torch.tensor(dt),mult,4));mult=update_day_multiplier(mult,failures,.01,20.);updates+=stats['updates']
        elapsed+=time.monotonic()-started
        stats.update(batch=cursor+1,seconds=elapsed,failures=sum(failures),strict_due_misses=sum(r['record']['service']['due_in_episode_tasks']-r['record']['service']['on_time_due_tasks'] for r in rows),end_kwh=energy,mean_reward=float(np.mean([t.signals[0] for t in batch])))
        metric_rows.append(stats);atomic_json(folder/'progress.json',stats)
        stats_path=folder/f'batch_{cursor+1:05}_stats.json';atomic_json(stats_path,stats)
        trace_path=folder/f'batch_{cursor+1:05}.json.gz'
        chain=digest([chain,hashlib.sha256(trace_path.read_bytes()).hexdigest(),hashlib.sha256(stats_path.read_bytes()).hexdigest()])
        save_checkpoint(folder/'boundary.pt',dict(torch_rng=torch.get_rng_state(),journal=chain,active_seconds=elapsed,schema=PROTOCOL,binding=digest(binding),policy=policy.state_dict(),optimizer=opt.state_dict(),rng=rng.get_state(),shuffle=shuffle.get_state(),cursor=cursor+1,optimizer_updates=updates,day_multiplier=mult,next_start_kwh=energy,next_task_queue=queue,closed=closed))
        if (cursor+1)%8==0 or closed:print('progress',json.dumps(stats),flush=True)
        cursor+=1
        if closed:break
    training_seconds=elapsed
    rows,_,_,_=rollout(policy,cfg,rng,origins[:args.eval_days],folder,'final',research_scenario=args.scenario);report['final']=summarize(rows)
    if args.coordinated:
        rows,_,_,_=rollout(policy,cfg,rng,origins[:4],folder,'final_four',research_scenario=args.scenario);report['final_four']=summarize(rows)
    report['training']={'batches':cursor,'steps':cursor*192,'requested_active_seconds':args.active_seconds,'optimizer_updates':updates,'seconds':training_seconds,'opening_kwh':50.,'closing_kwh':energy,'failure_days':sum(x['failures'] for x in metric_rows),'strict_due_misses':sum(x['strict_due_misses'] for x in metric_rows),'journal':chain}
    report['comparison']={}
    for name in ['neutral','initial']:
        a=report[name];b=report['final'];report['comparison'][name]={'matched':matched(a,b),'cost_delta':b['bill_plus_wear_sgd']-a['bill_plus_wear_sgd'],'carbon_delta':b['carbon_kg']-a['carbon_kg'],'low_work_delta':b['bands']['low']-a['bands']['low'],'high_work_delta':b['bands']['high']-a['bands']['high']}
    report['learning_acceptance']=all(v['matched'] and v['cost_delta']<0 and v['carbon_delta']<0 and v['low_work_delta']>0 and v['high_work_delta']<0 for v in report['comparison'].values()) and report['final']['charge_before_final_day_kwh']>1e-6
    if scenario is not None:
        report['strict_price_trend_acceptance']=report['learning_acceptance']
        report['learning_acceptance']=all(v['matched'] and v['cost_delta']<0 and v['carbon_delta']<0
                                          for v in report['comparison'].values())
        report['acceptance_scope']='same-work bill and carbon improvements on fixed train dates only; no unconditional charging/price-trend requirement; not generalization'
    report['sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file() and f.name not in {'config.yaml','metrics.parquet','report.json','manifest.json'}}
    write_run(folder.name,config=binding,metrics=pd.DataFrame(metric_rows),report=report,command='python -m scripts.train_economic_repair '+' '.join(__import__('sys').argv[1:]),seed=args.seed,data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest())
    print('FINAL',json.dumps({k:v for k,v in report.items() if k!='sha256'}),flush=True)
def main():
    import fcntl
    args=parse_args();folder=run_path(args.run,ROOT/'runs')
    if folder.exists():raise FileExistsError(folder)
    with (ROOT/'runs'/'.economic_training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder.mkdir()
        try:
            from safe_rl_v2.solver_free_guard import forbid_online_optimization
            with forbid_online_optimization():run(args,folder)
        except BaseException as exc:
            registration=folder/'registration.json'
            binding=json.loads(registration.read_text()) if registration.exists() else {'run':args.run}
            progress=folder/'progress.json'
            row=json.loads(progress.read_text()) if progress.exists() else {}
            write_run(folder.name,config=binding,metrics=pd.DataFrame([row]) if row else pd.DataFrame(),
                report={'error':f'{type(exc).__name__}: {exc}','last_progress':row},
                command='python -m scripts.train_economic_repair '+' '.join(__import__('sys').argv[1:]),
                seed=args.seed,data_hash=MODEL_SHA,scenario_hash=binding.get('scenario_hash','unregistered'),
                dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest(),
                status='failed',failure_classification=type(exc).__name__)
            raise

if __name__=='__main__':main()
