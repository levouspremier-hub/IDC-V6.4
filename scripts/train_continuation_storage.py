"""Fit monetary/carbon opportunity costs on paired train rollouts, then check frozen policy stages."""
import argparse
import fcntl
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.continuation_storage_value import ContinuationStoragePolicy, VALUE_SCALE
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_conservative_joint_credit import flows
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, traces
from scripts.diagnose_storage_continuations import (ACTIONS, CHECK, TRAIN, SLOTS, PARENT, SOURCE,
    MODEL_SHA, ROOT, aligned_targets, collect, digest, sha, sequence, run_path, write_run, atomic_json)
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.train_economic_repair import summarize

DIAG=ROOT.parent/'r12-credit/runs/storage_continuations_20261115'
UPDATES=(0,16,64,128)
EXEC_SEEDS=(200001,200002)
PROTOCOL='r12-multiple-continuation-metered-value-v1'


def make_policy():
    p=ContinuationStoragePolicy()
    missing,extra=p.load_state_dict(read_checkpoint(PARENT/'round_3.pt')['policy'],strict=False)
    expected={'student_mass','student_prior','inventory_value.weight','inventory_value.bias'}
    if set(missing)!=expected or extra:raise ValueError('incorrect inherited parameters')
    return p


def evidence(folder,offsets):
    return [json.loads((folder/f'state_{o}_{s}.json').read_text()) for o in offsets for s in SLOTS]


def arrays(rows):
    x=torch.tensor([r['point']['features'] for r in rows])
    original=torch.tensor([r['point']['parent_logits'] for r in rows],dtype=torch.float64)
    q,v=map(np.stack,zip(*(aligned_targets(r) for r in rows),strict=True))
    return x,original,torch.from_numpy(q),torch.from_numpy(v)


def fit(folder,rows,bind):
    policy=make_policy()
    x,_,target,valid=arrays(rows)
    # Compare charge/discharge to the same holding continuation; hold is exactly zero.
    ix=[0,2]
    mask=valid[:,ix] & valid[:,1,None]
    if not mask.any(dim=0).all():
        raise ValueError('no matched training targets for one direction')
    optim=torch.optim.Adam(policy.inventory_value.parameters(),lr=.025)
    for n in range(UPDATES[-1]+1):
        if n in UPDATES:
            save_checkpoint(folder/f'update_{n}.pt',dict(schema=PROTOCOL,binding=digest(bind),
                policy=policy.state_dict(),optimizer=optim.state_dict(),torch_rng=torch.get_rng_state(),
                updates=n,data_sha256=bind['train_states'],full_batch=True))
        if n==UPDATES[-1]:break
        est=policy.advantages(x)[:,ix]/VALUE_SCALE
        loss=torch.nn.functional.smooth_l1_loss(est[mask],(target[:,ix]/VALUE_SCALE)[mask])
        optim.zero_grad();loss.backward();optim.step()


def metrics(policy,rows):
    x,original,q,valid=arrays(rows)
    indices=[policy.battery_support.tolist().index(a) for a in ACTIONS]
    const=policy.student_prior
    with torch.no_grad():
        p,student=policy.distributions(original,x)
        original_p=original.softmax(-1)
        direction=torch.stack([p[:,policy.battery_support<0].sum(1),p[:,policy.battery_support==0].sum(1),
             p[:,policy.battery_support>0].sum(1)],dim=1)
        parent_dir=torch.stack([original_p[:,policy.battery_support<0].sum(1), original_p[:,policy.battery_support==0].sum(1),
             original_p[:,policy.battery_support>0].sum(1)],dim=1)
        predicted=policy.advantages(x)
        out=[]
        for i,row in enumerate(rows):
            if not valid[i].all():
                continue
            best=q[i].max()
            top=q[i]>=best-1e-6
            if top.all():continue
            out.append(dict(offset=row['offset'],slot=row['slot'],best=[ACTIONS[j] for j in np.flatnonzero(top.numpy())],
                q=q[i].tolist(),predicted=predicted[i].tolist(),mae=float((predicted[i,[0,2]]-q[i,[0,2]]).abs().mean()),
                student_regret=float(best-(student[i]*q[i]).sum()),zero_update_regret=float(best-(const*q[i]).sum()),
                parent_direction_mass=float(parent_dir[i,top].sum()),direction_mass=float(direction[i,top].sum()),
                exact_action_mass=float(p[i,indices][top].sum()),student_best_mass=float(student[i,top].sum())))
    return out


def run_closed(job):
    folder,label,o,seed,cfg,dates,queue=job
    policy=make_policy()
    if label=='parent':policy.student_mass.zero_()
    else:policy.load_state_dict(read_checkpoint(folder/f'update_{label}.pt')['policy'])
    tag=f'closed_{label}_{o}_{seed}'
    with torch.no_grad(),forbid_online_optimization():
        head,_,e,next_q=sequence(policy,cfg,torch.Generator().manual_seed(seed),dates[:4],folder,tag,queue=queue)
        tail,_,_,_=sequence(ResearchReference('fixed'),cfg,None,dates[4:6],folder,tag+'_tail',energy=e,queue=next_q)
    tot=summarize(head+tail)
    return dict(tag=tag,offset=o,seed=seed,on_time=tot['on_time'],due=tot['due'],flows=flows(head),wear=tot['wear_sgd'])


def settled(folder,tag):
    return traces(folder/(tag+'.json.gz'))+traces(folder/(tag+'_tail.json.gz'))


def run(folder):
    source_report=json.loads((DIAG/'report.json').read_text())
    source_reg=json.loads((DIAG/'registration.json').read_text())
    if json.loads((DIAG/'manifest.json').read_text())['status']!='success':
        raise ValueError('paired training runs incomplete')
    for f,h in source_report['sha256'].items():
        if sha(DIAG/f)!=h:raise ValueError('diagnostic artifact changed: '+f)
    if sha(DIAG/'openings.json')!=source_reg['openings'] or sha(PARENT/'round_3.pt')!=source_reg['parent']:
        raise ValueError('parent or initial queue changed')
    parent_reg=json.loads((PARENT/'registration.json').read_text())
    original_reg=json.loads((SOURCE/'registration.json').read_text())
    sources={**parent_reg['sources'],**{f:sha(ROOT/f) for f in ('safe_rl_v2/continuation_storage_value.py',
        'scripts/diagnose_storage_continuations.py','scripts/train_continuation_storage.py')}}
    for f,h in sources.items():
        if h!=sha(ROOT/f):raise ValueError('source mismatch: '+f)
    hashes={f:h for f,h in source_report['sha256'].items() if f.startswith('state_')}
    bind=dict(protocol=PROTOCOL,parent=source_reg['parent'],diagnostic=sha(DIAG/'report.json'),train_states=hashes,
        train=TRAIN,check=CHECK,updates=UPDATES,execute_seeds=EXEC_SEEDS,sources=sources,
        target='minimum same-continuation difference to hold',student_mass=.5,student_prior=[.1,.8,.1],
        temperature=.005,loss='smooth_l1',lr=.025,seed=0)
    atomic_json(folder/'registration.json',bind)
    common=dict(config=bind,command='python -m scripts.train_continuation_storage --run '+folder.name,seed=0,
        scenario_hash=original_reg['scenario_hash'],data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'))
    write_run(folder.name,metrics=pd.DataFrame(),report={},status='running',**common)
    cfg,dates=parent_reg['config'],original_reg['train_origins']
    openings={int(k):v for k,v in json.loads((DIAG/'openings.json').read_text()).items()}
    train=evidence(DIAG,TRAIN)
    fit(folder,train,bind)
    print('fit completed before held-out state rollout',flush=True)
    held=collect(folder,cfg,dates,openings,CHECK)
    history=[]
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),
            initializer=torch.set_num_threads,initargs=(1,)) as pool:
        for label in ('parent',*UPDATES):
            jobs=[(folder,label,o,s,cfg,dates[o:o+6],openings[o]) for o in CHECK for s in EXEC_SEEDS]
            full=list(pool.map(run_closed,jobs))
            for row in full:
                o,s=row['offset'],row['seed']
                candidate=settled(folder,row['tag'])
                row['versus_parent']=compare(settled(folder,f'closed_parent_{o}_{s}'),candidate)
                if label!='parent':
                    row['versus_zero']=compare(settled(folder,f'closed_0_{o}_{s}'),candidate)
            if label=='parent':
                history.append(dict(label=label,closed=full))
            else:
                policy=make_policy()
                policy.load_state_dict(read_checkpoint(folder/f'update_{label}.pt')['policy'])
                history.append(dict(label=label,closed=full,train=metrics(policy,train),held=metrics(policy,held)))
            print('checked',label,flush=True)
    report=dict(history=history,sha256={p.name:sha(p) for p in sorted(folder.iterdir())
            if p.suffix in ('.gz','.pt') or p.name.startswith('state_')})
    write_run(folder.name,metrics=pd.DataFrame([dict(updates=h['label'],holdout_regret=np.mean([r['student_regret']
        for r in h['held']])) for h in history[1:]]),report=report,**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.manual_seed(0);torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            atomic_json(folder/'failure.json',{'error':repr(exc)})
            if (folder/'registration.json').exists():
                write_run(folder.name,config=json.loads((folder/'registration.json').read_text()),metrics=pd.DataFrame(),
                    report={'error':repr(exc)},status='failed',failure_classification=type(exc).__name__,
                    data_hash=MODEL_SHA,command='scripts.train_continuation_storage')
            raise
