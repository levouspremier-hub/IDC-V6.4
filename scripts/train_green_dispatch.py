"""Fit storage on measured outcomes, then task timing on joint price and renewable observations."""
import argparse
import fcntl
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.green_dispatch_policy import GreenDispatchPolicy,observed_features
from safe_rl_v2.ranked_policy import State
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare
from scripts.diagnose_joint_reversal import SOURCE,run_trajectory,probe_state
from scripts.paired_storage_opportunities import OpportunityActor,DIRECTIONS,price_opportunity,intervene,probabilities_by_class
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json,digest
from scripts.train_continuation_storage import ROOT,MODEL_SHA,run_path,sha,write_run,settled
from scripts.train_economic_repair import summarize
from scripts.train_grid_pv_control import sequence
from scripts.train_paired_dispatch import TRAIN,TRAIN_SEED,CHECK_SEEDS,ZERO_TASK,ZERO_BAT,make_model,metrics
from scripts.audit_conservative_joint_credit import flows

CHECK=(18,90,146,202)
PRIOR=ROOT.parent/'r13-paired/runs/r13_paired_short_20261115'
ZERO=(0.,0.,0.,0.)
NEUTRAL=(.995,0.,0.,0.)


def state_of(p):
    obs,tasks,ids=p['state']
    return State(torch.tensor(obs),torch.tensor(tasks).reshape(-1,10),tuple(ids))


class ScheduledOpportunity(OpportunityActor):
    @torch.no_grad()
    def act_env(self,env,state):
        # A scheduled state reuses exactly the ordinary prefix distribution and RNG.
        slot=env.task_step-self.start
        scheduled=slot<96 and slot%48 in (6,18,30,42)
        if scheduled:saved=self.rng.get_state()
        result=super().act_env(env,state)
        if scheduled and not any(p['slot']==slot for p in self.collected.values()):
            rng=torch.Generator().set_state(saved)
            raw,order,_,_=self.model.act(state,rng,rank=True)
            group,buy_exit,sell_exit=price_opportunity(state)
            serialized=[state.obs.tolist(),state.tasks.tolist(),list(state.ids)]
            self.collected[('scheduled',slot)]=dict(slot=slot,group='scheduled-'+group,state=serialized,
                fingerprint=digest([serialized,raw.tolist(),list(order),rng.get_state().tolist()]),
                inventory=float(env.bess_energy_kWh),buy_exit=slot+buy_exit,sell_exit=slot+sell_exit)
        return result


def prefix(job):
    folder,cfg,dates,queue,o,task=job
    actor=ScheduledOpportunity(make_model(task,ZERO_BAT),TRAIN_SEED,queue['day_index']*48)
    run_trajectory(actor,cfg,dates,queue,TRAIN_SEED,folder,f'oprefix_{o}')
    return list(actor.collected.values())


def collect(pool,folder,reg,queues,offsets):
    jobs=[(folder,reg['config'],reg['train_origins'][o:o+6],queues[o],o,ZERO_TASK) for o in offsets]
    points=list(pool.map(prefix,jobs))
    jobs=[(*job,s) for job,group in zip(jobs,points,strict=True) for s in group]
    rows=list(pool.map(intervene,jobs))
    for r in rows:atomic_json(folder/f"opportunity_{r['offset']}_{r['point']['slot']}.json",r)
    print('opportunities',offsets,{d:sum(r['best']==d for r in rows) for d in (*DIRECTIONS,None)},flush=True)
    return rows


def policy(folder,task,storage):
    db=read_checkpoint(folder/'examples.pt')
    model=GreenDispatchPolicy(len(db['labels']))
    missing,extra=model.load_state_dict(read_checkpoint(SOURCE/'boundary.pt')['policy'],strict=False)
    assert not extra and set(missing)=={'examples','labels','kernel','green_task','task_fit','storage_fit'}
    model.examples.copy_(db['features']);model.labels.copy_(db['labels'])
    model.green_task.copy_(torch.tensor(task,dtype=torch.float64))
    model.kernel.copy_(torch.tensor(storage,dtype=torch.float64))
    return model.eval()


def rollout(job):
    folder,cfg,dates,queue,o,s,label,task,storage=job
    agent=ResearchReference('fixed') if task is None else policy(folder,task,storage)
    tag=f'{label}_{o}_{s}';rows=run_trajectory(agent,cfg,dates,queue,s,folder,tag)
    c=compare(rows if task is None else settled(folder,f'fixed_{o}_{s}'),rows)
    sm=summarize(rows)
    return dict(tag=tag,offset=o,seed=s,comparison=c,flows=flows(rows),due=sm['due'],on_time=sm['on_time'])


def choose(entries,stage):
    base=entries[0]['metrics']
    possible=[]
    for i,e in enumerate(entries):
        m=e['metrics']
        if m is None:continue
        if base and (m['bill_delta']>base['bill_delta']+1e-9 or m['carbon_delta']>base['carbon_delta']+1e-9):continue
        if stage=='task' and not m['low_task_delta']>0>m['high_task_delta']:continue
        if stage=='storage' and (len(e['direction_means'])!=3 or min(e['direction_means'])<1/3):continue
        possible.append((m['bill_delta']/12+m['carbon_delta']/34,i))
    return min(possible)[1] if possible else 0


def run(folder):
    reg=json.loads((SOURCE/'registration.json').read_text())
    codes=('safe_rl_v2/green_dispatch_policy.py','scripts/train_green_dispatch.py','safe_rl_v2/paired_dispatch_policy.py',
        'scripts/paired_storage_opportunities.py','scripts/train_paired_dispatch.py','scripts/diagnose_joint_reversal.py')
    binding=dict(protocol='r13b-green-metered-v1',parent=sha(SOURCE/'boundary.pt'),train=TRAIN,check=CHECK,
        source_hashes={k:sha(ROOT/k) for k in codes},prior_openings=sha(PRIOR/'openings.json'),
        fit_seed=TRAIN_SEED,execution_seeds=CHECK_SEEDS,actions=[-.5,0,.5],scheduled=[6,18,30,42])
    assert binding['parent']==json.loads((ROOT/'docs/research/2026-11-15-r12-million-result.json').read_text())['hashes']['boundary']
    atomic_json(folder/'registration.json',binding)
    common=dict(config=binding,seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'),
        command='python -m scripts.train_green_dispatch --run '+folder.name)
    write_run(folder.name,metrics=pd.DataFrame(),report={},status='running',**common)
    queues={int(k):v for k,v in json.loads((PRIOR/'openings.json').read_text()).items()}
    for base,end in ((8,18),(62,90),(132,146),(188,202)):
        _,_,_,queues[end]=sequence(ResearchReference('fixed'),reg['config'],None,reg['train_origins'][base:end],folder,
            f'prefix_{base}_{end}',queue=queues[base])
    atomic_json(folder/'openings.json',{str(k):v for k,v in queues.items()})
    fit=[(o,TRAIN_SEED) for o in TRAIN]; held=list(itertools.product(CHECK,CHECK_SEEDS))
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        def batch(context,t,b,tag):
            jobs=[(folder,reg['config'],reg['train_origins'][o:o+6],queues[o],o,s,tag,t,b) for o,s in context]
            return list(pool.map(rollout,jobs))
        batch(fit+held,None,None,'fixed')
        ops=collect(pool,folder,reg,queues,TRAIN)
        usable=[r for r in ops if r['best']]
        db=dict(features=torch.stack([observed_features(state_of(r['point'])) for r in usable]),
            labels=torch.tensor([DIRECTIONS.index(r['best']) for r in usable]),keys=[(r['offset'],r['point']['slot']) for r in usable])
        save_checkpoint(folder/'examples.pt',db)
        choices={};history={};task=storage=ZERO
        for stage in ('storage','task'):
            candidates=([ZERO,NEUTRAL,*[(.995,w,b,brake) for w,b,brake in itertools.product((.25,.6,1.),(.65,1.),(0.,2.))]]
                 if stage=='storage' else [ZERO,*[(.97,amp,s,g) for amp,s,g in itertools.product((.18,.4),(-3.,3.,6.),(-3.,3.,8.))]])
            entries=[]
            for i,param in enumerate(candidates):
                t,b=(task,param) if stage=='storage' else (param,storage)
                closed=batch(fit,t,b,f'fit_{stage}_{i}')
                dirs=probabilities_by_class(policy(folder,t,b),ops)
                entries.append(dict(params=param,rows=closed,metrics=metrics(closed),directions=dirs,
                    direction_means=[v['mean'] for v in dirs.values() if v['n']]))
            selected=choose(entries,stage)
            if stage=='storage':storage=candidates[selected]
            else:task=candidates[selected]
            model=policy(folder,task,storage)
            choices[stage]=dict(task=task,storage=storage,index=selected)
            history[stage]=entries
            save_checkpoint(folder/f'{stage}.pt',dict(schema=binding['protocol'],binding=sha(folder/'registration.json'),stage=stage,
                policy=model.state_dict(),choice=choices[stage],candidates=entries,examples_sha=sha(folder/'examples.pt'),
                rng=torch.get_rng_state(),full_batch=True))
            atomic_json(folder/f'choice_{stage}.json',dict(choice=choices[stage],candidates=entries))
            print(stage,selected,choices[stage],entries[selected]['metrics'],entries[selected]['direction_means'],flush=True)
        check_ops=collect(pool,folder,reg,queues,CHECK)
        historical,_=probe_state(folder)
        stages=[]
        for label,t,b in [('initial',ZERO,ZERO),('neutral',ZERO,NEUTRAL),('storage',ZERO,storage),('final',task,storage)]:
            values=batch(held,t,b,label)
            for row in values:
                o,s=row['offset'],row['seed'];real=settled(folder,row['tag'])
                for base in (('initial','storage') if label=='final' else ('initial',)):
                    row['vs_'+base]=compare(settled(folder,f'{base}_{o}_{s}'),real)
            model=policy(folder,t,b)
            with torch.no_grad():p=model.parameters_for(historical)[0][3:].softmax(0)
            stages.append(dict(label=label,closed=values,task=t,storage=b,directions=probabilities_by_class(model,check_ops),
                historical_discharge=float(p[model.battery_support>0].sum())))
            atomic_json(folder/'stage_progress.json',stages)
    report=dict(stages=stages,choices=choices,training=history,sha256={p.name:sha(p) for p in folder.iterdir()
        if p.suffix in ('.gz','.pt') or p.name.startswith('opportunity_')})
    write_run(folder.name,report=report,metrics=pd.DataFrame([dict(stage=s['label'],p=s['historical_discharge']) for s in stages]),**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(a.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.manual_seed(0);torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            write_run(folder.name,config={},metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,data_hash=MODEL_SHA,command='scripts.train_green_dispatch')
            raise
