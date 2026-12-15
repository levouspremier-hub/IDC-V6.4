"""Bounded storage repair with frozen R13b task timing and new unopened train-date checks."""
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
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.deficit_storage_policy import DeficitStoragePolicy
from scripts.audit_conservative_joint_credit import flows
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare
from scripts.audit_paired_dispatch import segment_summary,summarize_pairs
from scripts.diagnose_joint_reversal import SOURCE,run_trajectory,probe_state
from scripts.paired_storage_opportunities import probabilities_by_class
from scripts.ranked_experiment import atomic_json
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.train_continuation_storage import ROOT,MODEL_SHA,run_path,sha,write_run,settled
from scripts.train_economic_repair import summarize
from scripts.train_green_dispatch import TRAIN,TRAIN_SEED,CHECK_SEEDS,ZERO,collect,choose
from scripts.train_grid_pv_control import sequence
from scripts.train_paired_dispatch import metrics

PRIOR=ROOT.parent/'r13b-green/runs/r13b_green_short_20261115'
CHECK=(42,70,96,164)
OFF=(0.,0.,0.)


def fitted(task,params):
    ck=read_checkpoint(PRIOR/'task.pt')
    model=DeficitStoragePolicy(len(ck['policy']['labels']))
    missing,extra=model.load_state_dict(ck['policy'],strict=False)
    assert missing==['guard'] and not extra
    model.green_task.copy_(torch.tensor(task,dtype=torch.float64))
    width,threshold,level=params
    if level:
        model.kernel.copy_(torch.tensor((.999,width,.65,2.),dtype=torch.float64))
        model.guard.copy_(torch.tensor((1.,threshold,level),dtype=torch.float64))
    return model.eval()


def renewable_spill(rows):
    return sum(max(0.,(t['bounds']['supply_kw']-18)*.5+t['discharge_kwh']-t['idc_kwh']-t['charge_kwh'])
        for day in rows[:4] for t in day['action_trace'])


def rollout(job):
    folder,cfg,dates,queue,o,s,label,task,params=job
    m=ResearchReference('fixed') if task is None else fitted(task,params)
    tag=f'{label}_{o}_{s}';days=run_trajectory(m,cfg,dates,queue,s,folder,tag)
    base=days if task is None else settled(folder,f'fixed_{o}_{s}')
    phases={}
    for name,sl in [('policy4',slice(0,4)),('settle2',slice(4,6))]:
        x,y=segment_summary(base[sl]),segment_summary(days[sl])
        phases[name]={k:y[k]-x[k] for k in x}
    a=summarize(days);b=summarize(base)
    return dict(tag=tag,offset=o,seed=s,comparison=compare(base,days),phases=phases,flows=flows(days),spill=renewable_spill(days),
        due=a['due'],on_time=a['on_time'],bill=a['bill_plus_wear_sgd'],carbon=a['carbon_kg'],fixed_bill=b['bill_plus_wear_sgd'],
        fixed_carbon=b['carbon_kg'],closing_kwh=a['closing_kwh'])


def run(folder):
    reg=json.loads((SOURCE/'registration.json').read_text())
    assert json.loads((PRIOR/'manifest.json').read_text())['status']=='success'
    before=json.loads((PRIOR/'report.json').read_text());task=tuple(before['choices']['task']['task'])
    for f in ('task.pt','examples.pt'):assert before['sha256'][f]==sha(PRIOR/f)
    bind=dict(protocol='r13c-deficit-v1',source=sha(PRIOR/'task.pt'),train=TRAIN,check=CHECK,fit_seed=TRAIN_SEED,
        seeds=CHECK_SEEDS,task=task,sources={f:sha(ROOT/f) for f in ('scripts/train_deficit_storage.py','safe_rl_v2/deficit_storage_policy.py',
        'scripts/train_green_dispatch.py','safe_rl_v2/green_dispatch_policy.py','scripts/paired_storage_opportunities.py')})
    common=dict(config=bind,seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'),
        command='python -m scripts.train_deficit_storage --run '+folder.name)
    atomic_json(folder/'registration.json',bind);write_run(folder.name,metrics=pd.DataFrame(),report={},status='running',**common)
    queues={int(k):v for k,v in json.loads((PRIOR/'openings.json').read_text()).items()}
    for start,end in ((36,42),(62,70),(90,96),(146,164)):
        _,_,_,queues[end]=sequence(ResearchReference('fixed'),reg['config'],None,reg['train_origins'][start:end],folder,
            f'prefix_{start}_{end}',queue=queues[start])
    atomic_json(folder/'openings.json',{str(k):v for k,v in queues.items()})
    train_ops=[json.loads(f.read_text()) for o in TRAIN for f in sorted(PRIOR.glob(f'opportunity_{o}_*.json'))]
    fit=[(o,TRAIN_SEED) for o in TRAIN];held=list(itertools.product(CHECK,CHECK_SEEDS))
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        def batch(indices,label,t,b):
            return list(pool.map(rollout,[(folder,reg['config'],reg['train_origins'][o:o+6],queues[o],o,s,label,t,b) for o,s in indices]))
        batch(fit+held,'fixed',None,OFF)
        entries=[]
        params=[OFF,*list(itertools.product((.2,.4),(.35,.65,.8),(.25,.5)))]
        for i,p in enumerate(params):
            rows=batch(fit,f'fit_{i}',task,p);dirs=probabilities_by_class(fitted(task,p),train_ops)
            entries.append(dict(params=p,rows=rows,metrics=metrics(rows),directions=dirs,direction_means=[v['mean'] for v in dirs.values() if v['n']]))
        i=choose(entries,'storage')
        pick=params[i]
        save_checkpoint(folder/'storage.pt',dict(schema=bind['protocol'],binding=sha(folder/'registration.json'),index=i,
            candidates=entries,task=task,storage=pick,policy=fitted(task,pick).state_dict(),rng=torch.get_rng_state(),full_batch=True))
        atomic_json(folder/'choices.json',dict(index=i,candidates=entries))
        print('choice',i,pick,entries[i]['metrics'],entries[i]['directions'],flush=True)
        ops=collect(pool,folder,reg,queues,CHECK)
        historical,_=probe_state(folder)
        stages=[]
        for label,t,p in [('initial',ZERO,OFF),('task',task,OFF),('neutral',task,(0.,pick[1],pick[2] or .5)),('final',task,pick)]:
            rows=batch(held,label,t,p)
            for row in rows:
                r=settled(folder,row['tag'])
                for name in (('initial','task','neutral') if label=='final' else ('initial',)):
                    row['vs_'+name]=compare(settled(folder,f"{name}_{row['offset']}_{row['seed']}"),r)
            m=fitted(t,p)
            with torch.no_grad():hp=float(m.parameters_for(historical)[0][3:].softmax(0)[m.battery_support>0].sum())
            stages.append(dict(label=label,task=t,storage=p,rows=rows,directions=probabilities_by_class(m,ops),historical=hp))
        report=dict(stages=stages,index=i,candidates=entries,sha256={p.name:sha(p) for p in folder.iterdir()
            if p.suffix in ('.gz','.pt') or p.name.startswith('opportunity_')})
        write_run(folder.name,metrics=pd.DataFrame([dict(stage=h['label'],p=h['historical']) for h in stages]),report=report,**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False);torch.manual_seed(0);torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            write_run(folder.name,config={},metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,data_hash=MODEL_SHA,command='scripts.train_deficit_storage')
            raise
