"""Sequential, bounded full-policy improvement on matched real IDC task and storage meters."""
import argparse
import fcntl
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import pandas as pd
import torch
from envs.mixed_cloud import mixed_queue
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.paired_dispatch_policy import PairedDispatchPolicy
from scripts.audit_conservative_joint_credit import flows
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare,traces
from scripts.diagnose_joint_reversal import SOURCE,run_trajectory,probe_state,probabilities
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json,digest
from scripts.train_continuation_storage import DIAG,ROOT,MODEL_SHA,run_path,sha,write_run,settled
from scripts.train_economic_repair import summarize
from scripts.train_grid_pv_control import sequence

TRAIN=(8,52,104,132)
CHECK=(0,36,116,188)
TRAIN_SEED=200000
CHECK_SEEDS=(200001,200002)
ZERO_TASK=(0.,0.,0.)
ZERO_BAT=(0.,0.,0.,0.)


def make_model(task,battery):
    model=PairedDispatchPolicy()
    missing,extra=model.load_state_dict(read_checkpoint(SOURCE/'boundary.pt')['policy'],strict=False)
    assert set(missing)=={'task_fit','storage_fit'} and not extra
    model.task_fit.copy_(torch.tensor(task,dtype=torch.float64))
    model.storage_fit.copy_(torch.tensor(battery,dtype=torch.float64))
    return model.eval()


def rollout(job):
    cfg,dates,queue,offset,seed,folder,tag,task,battery=job
    policy=ResearchReference('fixed') if task is None else make_model(task,battery)
    rows=run_trajectory(policy,cfg,dates,queue,seed,folder,tag)
    ref=rows if task is None else settled(folder,f'fixed_{offset}_{seed}')
    t=summarize(rows)
    return dict(tag=tag,offset=offset,seed=seed,comparison=compare(ref,rows),due=t['due'],on_time=t['on_time'],
        flows=flows(rows),wear=t['wear_sgd'])


def task_options(stage,current):
    if stage==1:
        return [(.97,0.,0.),*((.97,a,s) for a in (.18,.38) for s in (-4.,0.,4.))]
    m,a,s=current
    return [(weight,amp,slope) for weight,amp,slope in (
        (.65,a,s),(.995,a,s),(.97,max(0.,a-.10),s),(.97,min(.65,a+.10),s),
        (.97,a,s-2),(.97,a,s+2),(.97,.12,6.),(.97,.55,6.))]


def storage_options(stage,current):
    if stage==1:
        return [(.995,0.,10.,0.),*((.995,g,m,1.) for g in (-2.,2.,4.) for m in (2.,5.,8.))]
    z,g,m,f=current
    return [(w,gain,margin,feedback) for w,gain,margin,feedback in (
       (.75,g,m,f),(.95,g,m,f),(.995,g,max(0.,m-1.5),f),(.995,g,m+1.5,f),
       (.995,g+2,m,f),(.995,g-1,m,f),(.995,g,m,0.),(.995,g,m,2.),(.995,6.,6.,1.))]


def metrics(rows):
    d=[r['comparison'] for r in rows]
    if not all(c['matched'] for c in d):return None
    return {k:mean(c[k] for c in d) for k in ('bill_delta','carbon_delta','low_task_delta','high_task_delta')}


def choose(entries,stage,before):
    candidates=[]
    for ix,e in enumerate(entries):
        m=e['metrics']
        if m is None:continue
        if before is not None:
            if m['bill_delta']>before['bill_delta']+1e-9 or m['carbon_delta']>before['carbon_delta']+1e-9:continue
        if stage=='task' and (m['low_task_delta']<=0 or m['high_task_delta']>=0):continue
        if stage=='battery' and before is not None and before['low_task_delta']>0>before['high_task_delta']:
            if not m['low_task_delta']>0>m['high_task_delta']:continue
        if stage=='battery' and e.get('direction_floor') is not None and e['direction_floor']<1/3:continue
        loss=m['bill_delta']/12+m['carbon_delta']/34
        candidates.append((loss,ix))
    return min(candidates)[1] if candidates else 0


def maps(reg,folder):
    cfg=reg['config'];dates=reg['train_origins']
    queues={int(k):v for k,v in json.loads((DIAG/'openings.json').read_text()).items()}
    queues[0]=mixed_queue(dates[0])
    for start,end in ((8,36),(104,116),(176,188)):
        _,_,_,queues[end]=sequence(ResearchReference('fixed'),cfg,None,dates[start:end],folder,
            f'history_{start}_{end}',queue=queues[start])
    atomic_json(folder/'openings.json',{str(k):v for k,v in queues.items()})
    return queues


def batches(pool,reg,folder,queues,indices,task,battery,label):
    cfg,dates=reg['config'],reg['train_origins']
    def arguments(o,s):
        tag=f'{label}_{o}_{s}'
        return cfg,dates[o:o+6],queues[o],o,s,folder,tag,task,battery
    return list(pool.map(rollout,[arguments(o,s) for o,s in indices]))


def search(pool,folder,reg,queues,stage,task,battery,prior,opportunities):
    from scripts.paired_storage_opportunities import probabilities_by_class
    history=[]
    cache={}
    current=task if stage=='task' else battery
    cache[current]=prior
    for step in (1,2):
        make=task_options if stage=='task' else storage_options
        options=list(dict.fromkeys([current,*make(step,current)]))
        entries=[]
        for j,value in enumerate(options):
            tv,bv=(value,battery) if stage=='task' else (task,value)
            if value not in cache:
                cache[value]=batches(pool,reg,folder,queues,[(o,TRAIN_SEED) for o in TRAIN],tv,bv,f'{stage}_{step}_{j}')
            e=dict(params=value,rows=cache[value],metrics=metrics(cache[value]))
            if stage=='battery':
                ev=probabilities_by_class(make_model(tv,bv),opportunities)
                e['directions']=ev
                # Include only represented groups; record absences in the report.
                e['direction_floor']=min((v['mean'] for v in ev.values() if v['n']),default=None)
            entries.append(e)
        chosen=choose(entries,stage,entries[0]['metrics'])
        current=options[chosen]
        history.append(dict(step=step,chosen=chosen,entries=entries))
        tv,bv=(current,battery) if stage=='task' else (task,current)
        state=dict(schema='r13-paired-dispatch-v1',binding=sha(folder/'registration.json'),stage=stage,round=step,
            task=tv,battery=bv,policy=make_model(tv,bv).state_dict(),training_history=history,
            candidate_cache={str(k):v for k,v in cache.items()},rng=torch.get_rng_state(),full_batch=True)
        save_checkpoint(folder/f'{stage}_{step}.pt',state)
        atomic_json(folder/f'{stage}_progress.json',history)
        print(stage,step,current,entries[chosen]['metrics'],flush=True)
    return current,cache[current],history


def run(folder):
    from scripts.paired_storage_opportunities import collect,probabilities_by_class
    reg=json.loads((SOURCE/'registration.json').read_text())
    proof=json.loads((ROOT/'docs/research/2026-11-15-r12-million-result.json').read_text())
    assert sha(SOURCE/'boundary.pt')==proof['hashes']['boundary']
    sources={**reg['source_hashes'],**{p:sha(ROOT/p) for p in (
        'scripts/diagnose_joint_reversal.py','scripts/train_paired_dispatch.py','scripts/paired_storage_opportunities.py',
        'safe_rl_v2/paired_dispatch_policy.py','scripts/diagnose_storage_continuations.py','scripts/train_continuation_storage.py',
        'scripts/audit_conservative_joint_credit.py')}}
    for f,h in sources.items():assert sha(ROOT/f)==h
    binding=dict(protocol='r13-paired-dispatch-v1',parent=proof['hashes']['boundary'],sources=sources,
        train=TRAIN,check=CHECK,fit_seed=TRAIN_SEED,execution_seeds=CHECK_SEEDS,task_rounds=2,storage_rounds=2,
        selection='on training dates only, strict matching, shift plus Pareto meters, represented storage directions')
    atomic_json(folder/'registration.json',binding)
    common=dict(config=binding,seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'),
                command='python -m scripts.train_paired_dispatch --run '+folder.name)
    write_run(folder.name,report={},metrics=pd.DataFrame(),status='running',**common)
    queues=maps(reg,folder)
    tr=[(o,TRAIN_SEED) for o in TRAIN];ch=list(itertools.product(CHECK,CHECK_SEEDS))
    candidates=[];task=ZERO_TASK;battery=ZERO_BAT
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        batches(pool,reg,folder,queues,tr+ch,None,None,'fixed')
        base=batches(pool,reg,folder,queues,tr,task,battery,'train_parent')
        task,prior,th=search(pool,folder,reg,queues,'task',task,battery,base,[])
        train_ops=collect(pool,folder,reg,queues,TRAIN,task)
        battery,last,bh=search(pool,folder,reg,queues,'battery',task,battery,prior,train_ops)
        # Seal the final choice before any new held-out policy evaluation.
        hold_ops=collect(pool,folder,reg,queues,CHECK,task)
        historical,_=probe_state(folder)
        for label,t,b in [('initial',ZERO_TASK,ZERO_BAT),*[(f'task{i+1}',tuple(h['entries'][h['chosen']]['params']),ZERO_BAT) for i,h in enumerate(th)],
                   *[(f'battery{i+1}',task,tuple(h['entries'][h['chosen']]['params'])) for i,h in enumerate(bh)]]:
            full=batches(pool,reg,folder,queues,ch,t,b,label)
            for entry in full:
                o,s=entry['offset'],entry['seed']
                entry['vs_parent']=compare(settled(folder,f'initial_{o}_{s}'),settled(folder,entry['tag']))
                if label.startswith('battery'):
                    entry['vs_task']=compare(settled(folder,f'task2_{o}_{s}'),settled(folder,entry['tag']))
            model=make_model(t,b)
            with torch.no_grad():
                exact_p=model.parameters_for(historical)[0][3:].softmax(0)
                hist_p=float(exact_p[model.battery_support>0].sum())
            candidates.append(dict(label=label,task=t,battery=b,closed=full,opportunities=probabilities_by_class(model,hold_ops),
                historical_discharge=hist_p))
            atomic_json(folder/'validation_progress.json',candidates)
    report=dict(task=th,battery=bh,history=candidates,sha256={p.name:sha(p) for p in folder.iterdir()
        if p.suffix in ('.pt','.gz') or p.name.startswith('opportunity_')})
    write_run(folder.name,metrics=pd.DataFrame([dict(stage=h['label'],historical_discharge=h['historical_discharge']) for h in candidates]),
        report=report,**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(a.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.manual_seed(0);torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            cfg=json.loads((folder/'registration.json').read_text()) if (folder/'registration.json').exists() else {}
            write_run(folder.name,config=cfg,metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,data_hash=MODEL_SHA,command='scripts.train_paired_dispatch')
            raise
