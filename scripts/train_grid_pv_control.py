"""Host-only bounded R4 diagnosis: fresh policy, actual periodic SOC closure, carried tasks."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from scripts.joint_sampling import collect_batch, sampling_pool
from runs.writer import run_path,write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.grid_pv_learning import optimizers,learning_signals,fit_critic
from safe_rl_v2.grid_pv_control import ControlPolicy as GridPVPolicy,configure,update_actor,PROTOCOL
from safe_rl_v2.ranked_policy import observe
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_grid_pv_training import compare
from scripts.ranked_experiment import episode,make_day_env,atomic_json,digest
from scripts.ranked_dispatch_2h import save_checkpoint,policy_state_hash
from scripts.ranked_train_inputs import ROOT,registered,load_input,MODEL_SHA
from scripts.train_economic_repair import summarize,SOURCES,BASE_SOURCES
from scenario.research_grid_pv import scenario_binding


def next_values(policy,origin,energy,queue,scenario='pv25'):
    env=make_day_env(origin,energy,queue,research_scenario=scenario)
    env.economic_learning=True;env.economic_sequence_end=(queue['day_index']+4)*48;env.closing_kwh=None
    try:
        env.reset(seed=0)
        with torch.no_grad():return policy.parameters_for(observe(env,v3=True,dispatch=True,service_mode=True))[1].detach()
    finally:env.close()


def sequence(policy,cfg,rng,dates,folder,label,*,training=False,energy=50.,queue=None,persist=True):
    queue=mixed_queue(dates[0]) if queue is None else deepcopy(queue)
    scenario = cfg.get('research_scenario', 'pv25')
    end=(queue['day_index']+len(dates))*48;rows=[];samples=[]
    for i,origin in enumerate(dates):
        row,day=episode(origin,'D1',policy,rng,cfg,training,folder.name,v3=True,dispatch=True,
            price_dispatch=True,start_kwh=energy,safe_wait=True,task_queue=queue,
            closing_kwh=50. if i==len(dates)-1 else None,research_scenario=scenario,sequence_end_task_step=end,cache_forecast_capacity=True,trajectory_label=label)
        if row['failure_detail'] or not row['inventory']['episode_complete']:
            if getattr(policy, 'task_slot_bookings', False) and not persist:
                raise ValueError(f"incomplete trajectory at {origin}: {row['failure_detail']}")
            raise ValueError('incomplete R4 trajectory')
        for t in row['action_trace']:
            energy+=.95*t['charge_kwh']-t['discharge_kwh']/.95
            if (abs(energy-t['end_kwh'])>1e-7 or not 10-1e-7<=energy<=90+1e-7
                or t['grid_kw']>18+1e-6 or min(t['charge_kwh'],t['discharge_kwh'])>1e-8):raise ValueError('physical invariant')
        energy=row['inventory']['final_energy_kwh'];queue=row['next_task_queue']
        if day:day[-1].terminal=False
        rows.append(row);samples+=day
    if abs(energy-50.)>1e-6:raise ValueError('R4 periodic physical SOC closure failed')
    if samples:
        samples[-1].bootstrap_on_truncation=next_values(policy,queue['next_origin'],energy,queue,scenario)
    if persist:
        with gzip.open(folder/(label+'.json.gz'),'wb') as stream:
            stream.write(json.dumps(rows,allow_nan=False).encode('utf-8'))
    return rows,samples,energy,queue


def run(args,folder):
    with sampling_pool(args.sampling_workers) as pool:
        return _run(args,folder,pool)


def _run(args,folder,pool):
    torch.set_num_threads(1);torch.manual_seed(0)
    origins,proof,source_cfg=registered();cfg=configure(source_cfg)
    for origin in origins:load_input(origin)
    files=set(SOURCES)|set(BASE_SOURCES)|{
        'scripts/joint_sampling.py',
        'scripts/train_grid_pv_control.py','safe_rl_v2/grid_pv_control.py','envs/inventory_corridor.py','safe_rl_v2/grid_pv_learning.py','safe_rl_v2/coordinated_economic.py',
        'envs/metered_economic_objective.py','scenario/research_grid_pv.py','configs/experiments/grid_pv_mixed_v1.json'}
    binding=dict(sampling_workers=args.sampling_workers,evaluation_rng_seeds=list(range(200000,200008)),execution_policy='same-sampled-policy-v1',version='v5.4-learning-r4-grid-pv-v1',protocol=PROTOCOL,seed=0,initialization='fresh',
        config=cfg,train_origins=origins,evaluation_origins=origins[:4],batches=args.batches,
        scenario=scenario_binding('pv25'),scenario_hash=digest([proof,scenario_binding('pv25')]),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sorted(files)},
        critic_pair=dict(initial_kwh=[10.,90.],same_task_queue=True,common_random_seed_offset=100000,
            purpose='critic only; different initial inventories are not fair economic comparisons'),
        endpoints='every four days physically returns to 50 kWh; task queue always carried; real next-state value bootstrap',
        acceptance='mechanism and frozen four-day matched-work bill/carbon; no guarantee or generalization')
    atomic_json(folder/'registration.json',binding)
    policy=GridPVPolicy();initial=deepcopy(policy);actor_opt,critic_opt=optimizers(policy,cfg);rng,shuffle=_generators(0)
    queue=mixed_queue(origins[0]);energy=50.;elapsed=0.;chain=digest(binding);metrics=[];average_signal=np.zeros(5)
    def checkpoint(cursor):
        return dict(schema=PROTOCOL,binding=digest(binding),policy=policy.state_dict(),actor_optimizer=actor_opt.state_dict(),
            critic_optimizer=critic_opt.state_dict(),rng=rng.get_state(),shuffle=shuffle.get_state(),torch_rng=torch.get_rng_state(),
            cursor=cursor,next_start_kwh=energy,next_task_queue=queue,active_seconds=elapsed,journal=chain,
            average_signal=average_signal.tolist())
    save_checkpoint(folder/'initialization.pt',checkpoint(0))
    atomic_json(folder/'initialization.json',dict(initialization='fresh',policy_sha256=policy_state_hash(policy.state_dict()),
        actor_optimizer_entries=len(actor_opt.state),critic_optimizer_entries=len(critic_opt.state),seed=0))
    common=dict(config=binding,command='python -m scripts.train_grid_pv_control --run '+args.run+' --batches '+str(args.batches)+' --sampling-workers '+str(args.sampling_workers),
        seed=0,data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest())
    write_run(folder.name,metrics=pd.DataFrame(),report={'phase':'initialization'},status='running',**common)
    report={};eval_rows={}
    from evaluation.research_dispatch import ResearchReference
    for label,model in [('fixed',ResearchReference('fixed')),('initial',initial)]:
        rows,_,_,_=sequence(model,cfg,torch.Generator().manual_seed(200000),origins[:4],folder,label)
        report[label]=summarize(rows);eval_rows[label]=rows
    # Service failures remain outcomes, never hidden by epsilon completion.
    # Collected before any update. No current-batch action enters its baseline.
    ts=[t for row in eval_rows['initial'] for t in row['action_trace']]
    average_signal=np.mean([[t['ppo_reward']-t['due_background']-t['energy_reward'],0.,
        t['carbon_kg']-t['economic_baseline']['carbon_kg'],0.,
        t['energy_reward']-t['economic_baseline']['energy_points']] for t in ts],axis=0)
    atomic_json(folder/'average_initialization.json',dict(signals=average_signal.tolist(),source='initial.json.gz'))
    for cursor in range(args.batches):
        started=time.monotonic();dates=[origins[(4*cursor+i)%len(origins)] for i in range(4)]
        rows,batch,energy,queue,adv,states,targets,pair_starts=collect_batch(
            pool,policy,cfg,rng,dates,folder,cursor,energy,queue,average_signal)
        frozen_actions=[t.old_logp.clone() for t in batch]
        value_stats=fit_critic(policy,critic_opt,states,targets,pairs=[pair_starts],
            steps=cfg['training']['economic_repair']['critic_steps'])
        with torch.no_grad():
            error=max(float(abs(policy.evaluate(t.state,t.raw,t.order)[0]-old)) for t,old in zip(batch,frozen_actions))
            if error!=0.:raise ValueError('critic fitting changed actor likelihood')
            predicted=policy.parameters_for(states[pair_starts[1]])[1]-policy.parameters_for(states[pair_starts[0]])[1]
        actor_stats=update_actor(batch,policy,actor_opt,shuffle,cfg,adv)
        old_average=average_signal.copy();rate=cfg['training']['economic_repair']['average_rate']
        average_signal=(1-rate)*average_signal+rate*learning_signals(batch).mean(0)
        elapsed+=time.monotonic()-started
        delta=targets[pair_starts[1]]-targets[pair_starts[0]]
        stats=dict(batch=cursor+1,seconds=elapsed,actor_steps=(cursor+1)*192,critic_auxiliary_steps=(cursor+1)*384,
            average_signal_before=old_average.tolist(),average_signal_after=average_signal.tolist(),
            strict_misses=sum(r['record']['service']['due_in_episode_tasks']-r['record']['service']['on_time_due_tasks'] for r in rows),
            end_kwh=energy,critic_actor_probability_error=error,inventory_carbon_target_difference=float(delta[2]),
            inventory_carbon_predicted_difference=float(predicted[2]),inventory_energy_target_difference=float(delta[4]),
            inventory_energy_predicted_difference=float(predicted[4]),**value_stats,**actor_stats)
        metrics.append(stats);atomic_json(folder/'progress.json',stats);atomic_json(folder/f'batch_{cursor+1:03}_stats.json',stats)
        paths=[folder/f'batch_{cursor+1:03}.json.gz',folder/f'critic_{cursor+1:03}_soc10.json.gz',folder/f'critic_{cursor+1:03}_soc90.json.gz',folder/f'batch_{cursor+1:03}_stats.json']
        chain=digest([chain,*[hashlib.sha256(f.read_bytes()).hexdigest() for f in paths]])
        save_checkpoint(folder/'boundary.pt',checkpoint(cursor+1));print(json.dumps(stats),flush=True)
    rows,_,_,_=sequence(policy,cfg,torch.Generator().manual_seed(200000),origins[:4],folder,'final');report['final']=summarize(rows)
    report['comparison']={label:compare(old,rows) for label,old in eval_rows.items()}
    paired=[]
    for seed in range(200000,200008):
        if seed==200000:before=eval_rows['initial'];after=rows
        else:
            before,_,_,_=sequence(initial,cfg,torch.Generator().manual_seed(seed),origins[:4],folder,f'initial_seed{seed}')
            after,_,_,_=sequence(policy,cfg,torch.Generator().manual_seed(seed),origins[:4],folder,f'final_seed{seed}')
        paired.append(dict(seed=seed,comparison=compare(before,after),initial=summarize(before),final=summarize(after)))
    report['paired_sampled_execution']=paired
    report['learning_acceptance']=all(x['matched'] and x['bill_delta']<0 and x['carbon_delta']<0 for x in report['comparison'].values()) and all(p['comparison']['matched'] for p in paired)
    report['training']=dict(batches=args.batches,actor_steps=args.batches*192,critic_auxiliary_steps=args.batches*384,
        seconds=elapsed,strict_misses=sum(m['strict_misses'] for m in metrics),end_kwh=energy,journal=chain)
    report['value_diagnostics']=metrics
    report['sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.is_file() and f.name not in {'config.yaml','metrics.parquet','report.json','manifest.json'}}
    write_run(folder.name,metrics=pd.DataFrame(metrics),report=report,**common)
    print('FINAL',json.dumps({k:v for k,v in report.items() if k not in ['sha256','value_diagnostics']}),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--batches',type=int,choices=[1,8],default=8)
    ap.add_argument('--sampling-workers',type=int,choices=[1,3],default=3);args=ap.parse_args()
    if platform.system()!='Linux' or not str(ROOT).startswith('/srv/idc/training/'):
        raise RuntimeError('R4 training must run on the training host; no local fallback')
    folder=run_path(args.run,ROOT/'runs')
    if folder.exists():raise FileExistsError(folder)
    import fcntl
    with (ROOT.parent/'execution.lock').open('a') as shared, (ROOT/'runs/.grid_pv_r4.lock').open('a') as lock:
        fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir()
        try:
            with forbid_online_optimization():run(args,folder)
        except BaseException as exc:
            binding=json.loads((folder/'registration.json').read_text()) if (folder/'registration.json').exists() else {'run':args.run}
            write_run(folder.name,config=binding,metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,command='scripts.train_grid_pv_control',data_hash=MODEL_SHA,
                scenario_hash=binding.get('scenario_hash'),dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest())
            raise


if __name__=='__main__':main()
