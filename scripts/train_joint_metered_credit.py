"""Two bounded, sequential train-only credit interventions from the frozen R10 boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
import gzip
import json
import multiprocessing
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from envs.overnight_tasks import close_day
from envs.ranked_dispatch import due_outcomes
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from runs.writer import write_run,run_path
from safe_rl_v2.battery_refinement import SUPPORT
from safe_rl_v2.joint_metered_credit import MeteredPolicy,credit_features,targets
from safe_rl_v2.ranked_policy import observe
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_grid_pv_training import compare
from scripts.diagnose_joint_actions import SOURCE, COMPUTE, load_model, sha
from scripts.ranked_dispatch_2h import save_checkpoint,policy_state_hash
from scripts.ranked_experiment import atomic_json,digest,make_day_env
from scripts.ranked_train_inputs import ROOT,registered,MODEL_SHA
from scripts.train_grid_pv_control import sequence
from scripts.train_economic_repair import summarize

PROTOCOL='r11-real-idc-matched-branch-credit-v1'
TRAIN=(8,52,104)
CHECK=(0,156)
SLOTS=(0,24,144,152,160,168,176,184)
UPDATES=(0,16,64,128)
SEED=200000


def day_env(origin,energy,queue,end,closing,cfg):
    env=make_day_env(origin,energy,queue,research_scenario='pv25')
    env.closing_kwh=50. if closing else None
    env.inventory_control=cfg['training']['inventory_control']
    env.v3=env.dispatch=env.price_dispatch=env.safe_wait=env.economic_learning=True
    env.economic_sequence_end=end
    env.economic_objective=cfg['training']['economic_objective']
    env.scheduling_reward=cfg['training']['scheduling_reward']
    env.battery_diagnostics=False
    env.arm='D1';env.training=False;env.sampled_execution=True
    env.gamma=cfg['training']['ppo']['gamma_per_step']
    env.buffer=[];env.abs_delta=[];env.overdue=0;env.failure_detail=None;env.trace=[]
    env.forecast_capacity_cache={}
    env.reset(seed=0)
    return env


def branch(model,cfg,dates,opening,slot,component,level,seed):
    # Recreate the same opening, including prefix RNG, then change only the one
    # sampled component. The actor has access only to observe() at that slot.
    queue=deepcopy(opening);energy=50.;rng=torch.Generator().manual_seed(seed)
    fixed=ResearchReference('fixed')
    bill=carbon=reward=0.;misses=0;served={};point=None
    first_day=opening['day_index']
    for i,origin in enumerate(dates):
        end=(first_day+(4 if i<4 else 6))*48
        env=day_env(origin,energy,queue,end,i in (3,5),cfg)
        env.policy=model if i<4 else fixed
        env.rng=rng if i<4 else None
        for k in range(48):
            action=env.choose(None)
            if i*48+k==slot:
                state=env.pending[0]
                logits=model.parameters_for(state)[0].detach()
                raw=action.copy()
                if component=='compute':action[:20]=level
                else:action[-1]=level
                point=dict(x=credit_features(state).tolist(),logits=logits.tolist(),raw=raw.tolist(),
                           order=list(env.pending[2]),e=energy,origin=origin,slot=k)
            env.step(action)
            t=env.trace[-1]
            energy=t['end_kwh']
            bill+=t['purchase_sgd']+t['wear_sgd']
            carbon+=t['carbon_kg']
            reward+=t['ppo_reward']
            for key,value in t['served'].items():served[key]=served.get(key,0.)+value
        misses+=sum(not ok for ok in due_outcomes([t for t in env.tasks if env.task_day_start<t.latest_finish_time<=env.task_step]).values())
        queue,_=close_day(env,registered()[0])
        queue['research_scenario_sha256']=env.task_queue['research_scenario_sha256']
        env.close()
        if i in (3,5) and abs(energy-50.)>1e-6:raise ValueError('unsettled physical inventory')
    pending={str(t['task_id']):[t['remaining_work'],t['status'],t['is_paused']] for t in queue['tasks'] if t['remaining_work']>1e-8}
    return dict(point=point,bill=bill,carbon=carbon,score=-BILL_POINTS_PER_SGD*bill-CARBON_POINTS_PER_KG*carbon,
                ppo_return=reward,misses=misses,energy=energy,pending=pending,served=served)


def matched(a,b):
    return (a['misses']==b['misses']==0 and a['pending']==b['pending'] and
            abs(a['energy']-b['energy'])<1e-6 and
            all(abs(a['served'].get(k,0.)-b['served'].get(k,0.))<1e-7 for k in a['served'].keys()|b['served'].keys()))


def worker(job):
    weights,cfg,dates,opening,slot,component,levels,seed=job
    model=pickle.loads(weights)
    with torch.no_grad(),forbid_online_optimization():
        branches=[branch(model,cfg,dates,opening,slot,component,g,seed) for g in levels]
    point=branches[0]['point']
    if any(b['point']!=point for b in branches):raise ValueError('different decision state')
    # The matched reference is the sampled action, present in the full support.
    ref=branches[levels.index(point['raw'][0 if component=='compute' else -1])]
    return dict(origin=dates[0],slot=slot,point=point,levels=levels,
                valid=[matched(ref,b) for b in branches],scores=[b['score']-ref['score'] for b in branches],
                bill_delta=[b['bill']-ref['bill'] for b in branches],
                carbon_delta=[b['carbon']-ref['carbon'] for b in branches],
                misses=[b['misses'] for b in branches],end_kwh=[b['energy'] for b in branches])


def dataset(pool,policy,cfg,dates,openings,component):
    levels=list(COMPUTE if component=='compute' else SUPPORT)
    weights=pickle.dumps(policy)
    pairs=[(o,s) for o in (*TRAIN,*CHECK) for s in SLOTS]
    jobs=[(weights,cfg,dates[o:o+6],openings[o],slot,component,levels,SEED) for o,slot in pairs]
    rows=[]
    for (o,slot),row in zip(pairs,pool.map(worker,jobs),strict=True):
        rows.append(dict(offset=o,**row))
        print(f'{component} offset={o} slot={slot} matched={sum(row["valid"])}',flush=True)
    return rows


def fit_stage(policy,rows,component,folder,cfg,binding,carried_optimizer=None):
    head=policy.compute_adjustment if component=='compute' else policy.battery_adjustment
    ix=slice(0,3) if component=='compute' else slice(3,None)
    x=torch.tensor([r['point']['x'] for r in rows])
    with torch.no_grad():
        base=torch.tensor([r['point']['logits'][ix] for r in rows])-head(x)
    valid=torch.tensor([r['valid'] for r in rows])
    q=torch.tensor([r['scores'] for r in rows],dtype=torch.float64)
    labels,informative=targets(q,valid)
    train=torch.tensor([r['offset'] in TRAIN for r in rows])
    active=train & informative
    if not active.any():raise ValueError('no matched training opportunity')
    opt=torch.optim.Adam(head.parameters(),lr=.015)
    logs=[]
    for n in range(UPDATES[-1]+1):
        logits=base+head(x)
        if n in UPDATES:
            with torch.no_grad():
                prob=logits.double().softmax(-1)
                metrics={}
                for label,mask in [('training',train),('check',~train)]:
                    mask=mask & informative
                    if not mask.any():raise ValueError('no informative check states')
                    top=(labels[mask]>0)
                    p=prob[mask];v=valid[mask];qs=q[mask]
                    safe_mass=(p*v).sum(-1)
                    regret=qs.masked_fill(~v,-torch.inf).amax(-1)-(p*v*qs).sum(-1)/safe_mass.clamp_min(1e-12)
                    metrics[label]=dict(states=int(mask.sum()),top_mass=float((p*top).sum(-1).mean()),
                        matched_mass=float(safe_mass.mean()),matched_expected_regret=float(regret.mean()),
                        by_offset={str(o):float((prob[(torch.tensor([r['offset']==o for r in rows])) & mask]*
                            (labels[(torch.tensor([r['offset']==o for r in rows])) & mask]>0)).sum(-1).mean())
                            for o in sorted(set(r['offset'] for j,r in enumerate(rows) if mask[j]))})
                logs.append(dict(updates=n,**metrics))
            save_checkpoint(folder/f'{component}_{n}.pt',dict(schema=binding.get('protocol',PROTOCOL),binding=digest(binding),stage=component,
                cursor=n,policy=policy.state_dict(),optimizer=opt.state_dict(),prior_component_optimizer=carried_optimizer,
                torch_rng=torch.get_rng_state(),data_sha256=sha(folder/(component+'_branches.json.gz')),
                dataset_seed=SEED,training_offsets=TRAIN,check_offsets=CHECK,full_batch=True,episode_boundary=True))
        if n==UPDATES[-1]:break
        # Distillation of matched top actions including attained ties. Invalid
        # branches never receive positive mass; only informative training rows fit.
        loss=-(labels[active]*logits[active].double().log_softmax(-1)).sum(-1).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
    return logs,opt.state_dict()


def evaluate_stage(policy,cfg,dates,openings,folder,label):
    rows=[]
    for o in CHECK:
        for seed in (200001,200002):
            tag=f'{label}_{o}_{seed}'
            head,_,e,q=sequence(policy,cfg,torch.Generator().manual_seed(seed),dates[o:o+4],folder,tag,queue=openings[o])
            tail,_,_,_=sequence(ResearchReference('fixed'),cfg,None,dates[o+4:o+6],folder,tag+'_tail',energy=e,queue=q)
            allrows=head+tail
            reference=folder/f'start_{o}_{seed}.json.gz'
            if label=='start':ref=allrows
            else:
                with gzip.open(reference) as f:ref=json.load(f)
                with gzip.open(folder/f'start_{o}_{seed}_tail.json.gz') as f:ref+=json.load(f)
            ts=[t for day in head for t in day['action_trace']]
            minimum=0.
            for day in head:
                opening=day['inventory']['initial_energy_kwh']
                for t in day['action_trace']:
                    minimum+=min(t['charge_kwh'],max(0.,t['bounds']['energy_interval_kwh'][0]-opening)/.95)
                    opening=t['end_kwh']
            s=summarize(allrows)
            rows.append(dict(offset=o,seed=seed,comparison=compare(ref,allrows),on_time=s['on_time'],due=s['due'],
                half=sum(t['raw'][0]==.5 for t in ts),charge=sum(t['charge_kwh'] for t in ts),
                discharge=sum(t['discharge_kwh'] for t in ts),minimum_charge=minimum))
    return rows


def run(folder):
    torch.set_num_threads(1);torch.manual_seed(0)
    parent,state,reg=load_model(SOURCE,'boundary')
    model=MeteredPolicy()
    missing,unexpected=model.load_state_dict(parent.state_dict(),strict=False)
    if unexpected or set(missing)!={k for k in model.state_dict() if k.startswith(('compute_adjustment','battery_adjustment','joint_metered_credit_version'))}:
        raise ValueError('R10 parent parameter mismatch')
    cfg=reg['config'];dates=reg['train_origins'];fixed=ResearchReference('fixed')
    binding=dict(schema=PROTOCOL,parent_checkpoint=sha(SOURCE/'boundary.pt'),parent_policy=policy_state_hash(parent.state_dict()),
        train_offsets=TRAIN,check_offsets=CHECK,slots=SLOTS,updates=UPDATES,seed=SEED,config=cfg,
        inference='two learned categorical residuals; original ranking and physical executor',
        objective='cross entropy to highest same-state matched six-day metered returns; fixed behavior continuation',
        source_hashes={f:sha(ROOT/f) for f in sorted(set(reg['source_hashes'])|{'scripts/train_joint_metered_credit.py','safe_rl_v2/joint_metered_credit.py','scripts/diagnose_joint_actions.py'})})
    atomic_json(folder/'registration.json',binding)
    common=dict(config=binding,command='python -m scripts.train_joint_metered_credit --run '+folder.name,
        seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'))
    write_run(folder.name,metrics=pd.DataFrame(),report={'phase':'start'},status='running',**common)
    openings={0:mixed_queue(dates[0])};previous=0
    for o in sorted(set(TRAIN+CHECK)-{0}):
        _,_,_,openings[o]=sequence(fixed,cfg,None,dates[previous:o],folder,f'prefix_{previous}_{o}',queue=openings[previous])
        previous=o
    report={'start':evaluate_stage(model,cfg,dates,openings,folder,'start')};metrics=[];prior=None
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        for stage in ('compute','battery'):
            rows=dataset(pool,model,cfg,dates,openings,stage)
            with gzip.open(folder/(stage+'_branches.json.gz'),'wb') as f:f.write(json.dumps(rows,allow_nan=False).encode())
            fit,prior=fit_stage(model,rows,stage,folder,cfg,binding,prior)
            metrics.extend(dict(stage=stage,**x) for x in fit)
            report[stage]=dict(fit=fit,execution=evaluate_stage(model,cfg,dates,openings,folder,stage))
            atomic_json(folder/(stage+'_summary.json'),report[stage])
    report['sha256']={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.gz','.pt')}
    write_run(folder.name,metrics=pd.DataFrame([dict(stage=r['stage'],updates=r['updates'],**r['check']) for r in metrics]).drop(columns='by_offset'),report=report,**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    out=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);out.mkdir(exist_ok=False)
        try:
            with forbid_online_optimization():run(out)
        except Exception as exc:
            atomic_json(out/'failure.json',dict(error=repr(exc)))
            if (out/'registration.json').exists():
                write_run(out.name,config=json.loads((out/'registration.json').read_text()),metrics=pd.DataFrame(),
                          report={'error':repr(exc)},status='failed',failure_classification=type(exc).__name__,
                          command='scripts.train_joint_metered_credit',data_hash=MODEL_SHA)
            raise
