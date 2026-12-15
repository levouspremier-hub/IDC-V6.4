"""Bounded battery policy search on continuously executed, settled train trajectories."""
import argparse
import fcntl
import gzip
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import torch
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.settled_battery_policy import SettledBatteryPolicy
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, traces
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import digest
from scripts.train_joint_metered_credit import (ROOT,SOURCE,MODEL_SHA,CHECK,TRAIN,SEED,sha,run_path,
    atomic_json,write_run,load_model,sequence)
from scripts.train_economic_repair import summarize

PARENT=ROOT.parent/'r11b-credit/runs/conservative_joint_short_20261114'
ORIGINAL=ROOT.parent/'r11-joint-credit/runs/joint_credit_short_20261114'
SIZES=(2.,2.,2.)
PROTOCOL='settled-battery-coordinate-search-v1'


def family(center, size):
    candidates=[tuple(center)]
    for axis in range(len(center)):
        for sign in (-1,1):
            point=list(center)
            point[axis]+=sign*size
            if len(center)==4 and not -4<=point[3]<=0:
                continue
            candidates.append(tuple(point))
    return candidates


def make_model(weights):
    if len(weights)==4:
        from safe_rl_v2.tempered_battery_policy import TemperedBatteryPolicy
        model=TemperedBatteryPolicy()
    else:
        model=SettledBatteryPolicy()
    missing,extra=model.load_state_dict(read_checkpoint(PARENT/'compute.pt')['policy'],strict=False)
    assert missing==(['storage_coefficients','temperature_offset'] if len(weights)==4 else ['storage_coefficients']) and not extra
    model.storage_coefficients.copy_(torch.tensor(weights[:3]))
    if len(weights)==4:model.temperature_offset.fill_(weights[3])
    return model.eval()


def rollout(job):
    cfg,dates,queue,seed,weights,folder,tag=job
    with torch.no_grad(),forbid_online_optimization():
        head,_,energy,next_q=sequence(make_model(weights),cfg,torch.Generator().manual_seed(seed),
            dates[:4],folder,tag,queue=queue)
        tail,_,_,_=sequence(ResearchReference('fixed'),cfg,None,dates[4:],folder,tag+'_tail',energy=energy,queue=next_q)
        total=summarize(head+tail)
    return dict(tag=tag,on_time=total['on_time'],due=total['due'],bill=total['bill_plus_wear_sgd'],carbon=total['carbon_kg'])


def settled(folder,tag):
    return traces(folder/(tag+'.json.gz'))+traces(folder/(tag+'_tail.json.gz'))


def select(candidates):
    # Retain current on a tie, and never trade away service on a training scenario.
    best=0
    for i,rows in enumerate(candidates):
        if not all(r['comparison']['matched'] for r in rows):continue
        if advantage(rows)>advantage(candidates[best])+1e-8:best=i
    return best


def advantage(rows):
    return -sum(BILL_POINTS_PER_SGD*r['comparison']['bill_delta']+
        CARBON_POINTS_PER_KG*r['comparison']['carbon_delta'] for r in rows)/len(rows)


def state_check(weights,rows):
    model=make_model(weights)
    held=[]
    for r in rows:
        if r['offset'] not in CHECK:continue
        valid=torch.tensor(r['valid'])
        q=torch.tensor(r['scores'],dtype=torch.float64)
        best=valid & (q>=q[valid].max()-1e-6) if valid.any() else valid
        if valid.sum()<2 or torch.equal(valid,best):continue
        original=torch.tensor(r['point']['logits'][3:],dtype=torch.float64)
        x=torch.tensor(r['point']['x'])
        logits=model.battery_logits(original,x) if len(weights)==4 else original+model.storage_logits(x)
        p=logits.softmax(0)
        held.append(dict(offset=r['offset'],slot=r['slot'],top_mass=float(p[best].sum()),
           regret=float(q[valid].max()-(q[valid]*p[valid]).sum()/p[valid].sum())))
    return held


def run(folder,tempered=False):
    _,_,reg=load_model(SOURCE,'boundary')
    cfg,dates=reg['config'],reg['train_origins']
    parent_report=json.loads((PARENT/'report.json').read_text())
    assert parent_report['compute_service_passed'] and sha(PARENT/'compute.pt')==parent_report['sha256']['compute.pt']
    reg_b=json.loads((PARENT/'registration.json').read_text())
    sources={f:sha(ROOT/f) for f in [*reg_b['source_hashes'],'safe_rl_v2/settled_battery_policy.py','scripts/train_settled_battery.py']}
    check=(*CHECK,28,80) if tempered else CHECK
    protocol='settled-battery-learned-retention-v1' if tempered else PROTOCOL
    if tempered:sources['safe_rl_v2/tempered_battery_policy.py']=sha(ROOT/'safe_rl_v2/tempered_battery_policy.py')
    binding=dict(protocol=protocol,config=cfg,parent=sha(PARENT/'compute.pt'),sources=sources,train=TRAIN,check=check,
        train_seed=SEED,check_seeds=[200001,200002],sizes=SIZES,branch_data=sha(PARENT/'battery_branches.json.gz'))
    atomic_json(folder/'registration.json',binding)
    common=dict(config=binding,seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],
        dependency_lock_hash=sha(ROOT/'uv.lock'),command='python -m scripts.train_settled_battery --run '+folder.name+(' --tempered' if tempered else ''))
    write_run(folder.name,metrics=pd.DataFrame(),report={'phase':'training'},status='running',**common)
    from envs.mixed_cloud import mixed_queue
    openings={0:mixed_queue(dates[0])}
    previous=0
    for o in sorted(set(TRAIN+CHECK)-{0}):
        openings[o]=traces(ORIGINAL/f'prefix_{previous}_{o}.json.gz')[-1]['next_task_queue']
        previous=o
    if tempered:
        for o in (28,80):
            start=max(k for k in TRAIN if k<o)
            _,_,_,openings[o]=sequence(ResearchReference('fixed'),cfg,None,dates[start:o],folder,
                f'prefix_{start}_{o}',queue=openings[start])
    with gzip.open(PARENT/'battery_branches.json.gz') as f:states=json.load(f)
    cache={};center=(0.,)*(4 if tempered else 3);history=[];base={}
    def checkpoint(step):
        save_checkpoint(folder/f'round_{step}.pt',dict(schema=protocol,binding=digest(binding),round=step,
            policy=make_model(center).state_dict(),center=list(center),cache=cache,history=history,
            torch_rng=torch.get_rng_state(),parent=sha(PARENT/'compute.pt'),complete_round=True))
    checkpoint(0)
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        for step,size in enumerate(SIZES,1):
            options=family(center,size)
            pending=[];jobs=[]
            for i,w in enumerate(options):
                key=str(w)
                if key in cache:continue
                for o in TRAIN:
                    tag=f'train_{step}_{i}_{o}'
                    pending.append((key,o))
                    jobs.append((cfg,dates[o:o+6],openings[o],SEED,w,folder,tag))
            for (key,o),row in zip(pending,pool.map(rollout,jobs),strict=True):
                actual=settled(folder,row['tag'])
                if o not in base:base[o]=actual
                row['comparison']=compare(base[o],actual)
                cache.setdefault(key,[]).append(dict(offset=o,**row))
            scored=[cache[str(w)] for w in options]
            chosen=select(scored);center=options[chosen]
            history.append(dict(round=step,candidates=options,chosen=chosen,center=center,
                scores=[advantage(rows) if all(r['comparison']['matched'] for r in rows) else None for rows in scored]))
            checkpoint(step)
            print('round',step,center,history[-1]['scores'][chosen],flush=True)
        checks=[]
        for step,w in enumerate([tuple(0. for _ in center),*(it['center'] for it in history)]):
            jobs=[(cfg,dates[o:o+6],openings[o],s,w,folder,f'check_{step}_{o}_{s}') for o in check for s in (200001,200002)]
            full=[]
            for job,row in zip(jobs,pool.map(rollout,jobs),strict=True):
                _,_,_,s,_,_,tag=job
                o=int(tag.split('_')[2])
                now=settled(folder,tag)
                prior=settled(PARENT,f'compute_{o}_{s}') if o in CHECK else settled(folder,f'check_0_{o}_{s}')
                comp=compare(prior,now)
                if step==0:
                    for previous,current in zip(prior,now,strict=True):
                        assert previous['action_trace']==current['action_trace']
                        assert previous['next_task_queue']==current['next_task_queue']
                full.append(dict(offset=o,seed=s,comparison=comp,**row))
            checks.append(dict(round=step,weights=w,states=state_check(w,states),closed=full))
    report=dict(history=history,train=cache,checks=checks,sha256={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.pt','.gz')})
    write_run(folder.name,metrics=pd.DataFrame([dict(round=c['round'],training_gain=c['scores'][c['chosen']]) for c in history]),
        report=report,**common)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--tempered',action='store_true');args=parser.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.set_num_threads(1);torch.manual_seed(0)
        try:run(folder,args.tempered)
        except Exception as err:
            atomic_json(folder/'failure.json',{'error':repr(err)})
            write_run(folder.name,config=json.loads((folder/'registration.json').read_text()),metrics=pd.DataFrame(),
                report={'error':repr(err)},status='failed',failure_classification=type(err).__name__,
                data_hash=MODEL_SHA,command='python -m scripts.train_settled_battery')
            raise
