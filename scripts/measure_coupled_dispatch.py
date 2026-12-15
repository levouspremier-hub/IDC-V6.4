"""Cross requested compute and storage at identical real IDC decisions and settle every branch."""
import argparse
import fcntl
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.deficit_storage_policy import DeficitStoragePolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare
from scripts.diagnose_joint_reversal import SOURCE,run_trajectory
from scripts.paired_storage_opportunities import price_opportunity,recovery_level
from scripts.ranked_experiment import atomic_json,digest
from scripts.train_continuation_storage import ROOT,MODEL_SHA,settled,sha,write_run,run_path
from scripts.train_grid_pv_control import sequence

PARENT=ROOT.parent/'r13c-deficit/runs/r13c_deficit_short_20261115'
FIT=(8,28,52,80,104,132,156,176)
CHECK=(110,122,170,194)
SLOTS=(12,24,36,60,84)
COMPUTE=(0.,.5,1.)
STORAGE=(-.25,0.,.25)
SEED=200000


@lru_cache(maxsize=1)
def parent():
    checkpoint=read_checkpoint(PARENT/'storage.pt')
    model=DeficitStoragePolicy(len(checkpoint['policy']['labels']))
    model.load_state_dict(checkpoint['policy'])
    return model.eval()


def price_score(comparison):
    return -BILL_POINTS_PER_SGD*comparison['bill_delta']-CARBON_POINTS_PER_KG*comparison['carbon_delta']


class CrossedAction:
    def __init__(self,queue,warm,point=None,compute=None,battery=None,continuation='issued'):
        self.start=queue['day_index']*48
        self.warm=warm
        self.point=point
        self.compute=compute
        self.battery=battery
        self.continuation=continuation
        self.rng=torch.Generator().manual_seed(SEED)
        self.seen=set()
        self.samples={}
        self.verified=False

    @torch.no_grad()
    def act_env(self,env,state):
        raw,order,_,_=parent().act(state,self.rng,rank=True)
        a=raw.numpy().copy()
        slot=env.task_step-self.start
        a[-1]=self.warm if slot<8 else 0.
        if self.point is None:
            if slot in SLOTS or 8<=slot<=40:
                candidate=price_opportunity(state)
                group,buy,sell=candidate
                first=8<=slot<=40 and group!='flat' and group not in self.seen
                if first or slot in SLOTS:
                    data=[state.obs.tolist(),state.tasks.tolist(),list(state.ids)]
                    self.samples[slot]=dict(slot=slot,state=data,inventory=float(env.bess_energy_kWh),group=group,
                        buy_exit=slot+buy,sell_exit=slot+sell,fingerprint=digest([data,raw.tolist(),order,self.rng.get_state().tolist()]))
                if first:self.seen.add(group)
        else:
            p=self.point
            if slot==p['slot']:
                data=[state.obs.tolist(),state.tasks.tolist(),list(state.ids)]
                assert digest([data,raw.tolist(),order,self.rng.get_state().tolist()])==p['fingerprint']
                self.verified=True
                a[:-1]=self.compute
                a[-1]=self.battery
            if self.battery:
                turn=p['slot']+1 if self.continuation=='immediate' else p['buy_exit' if self.battery<0 else 'sell_exit']
                if turn<=slot<turn+3:
                    a[-1]=recovery_level(float(env.bess_energy_kWh),p['inventory'])
        return a,order,{}


def prefix(job):
    folder,config,dates,q,o,warm=job
    actor=CrossedAction(q,warm)
    run_trajectory(actor,config,dates,q,SEED,folder,f'prefix_{o}')
    return list(actor.samples.values())


def measure(job):
    folder,config,dates,q,o,warm,p,mode,ci=job
    slot=p['slot'];days=[]
    for bi,level in enumerate(STORAGE):
        tag=f'cell_{o}_{slot}_{mode}_{ci}_{bi}'
        actor=CrossedAction(q,warm,p,COMPUTE[ci],level,mode)
        rows=run_trajectory(actor,config,dates,q,SEED,folder,tag)
        assert actor.verified
        days.append(rows)
    out=[]
    for bi,rows in enumerate(days):
        tag=f'cell_{o}_{slot}_{mode}_{ci}_{bi}'
        t=rows[slot//48]['action_trace'][slot%48]
        assert t['raw'][:-1]==[COMPUTE[ci]]*20 and t['raw'][-1]==STORAGE[bi]
        d=compare(days[1],rows)
        out.append(dict(tag=tag,score=price_score(d),comparison=d,energy=[t['charge_kwh'],t['discharge_kwh']],
            work=t['served_deferrable_work'],grid=t['grid_kw']))
    return o,slot,mode,ci,out


def measure_run(folder,part):
    reg=json.loads((SOURCE/'registration.json').read_text());proof=json.loads((ROOT/'docs/research/2026-11-15-r13-dispatch-repair.json').read_text())
    assert sha(PARENT/'storage.pt')==proof['r13c']['checkpoint_sha']
    offsets=FIT if part=='fit' else CHECK
    opening={int(k):q for k,q in json.loads((PARENT/'openings.json').read_text()).items()}
    bind=dict(protocol='r14-crossed-actions-v1',part=part,offsets=offsets,slots=SLOTS,seed=SEED,parent=sha(PARENT/'storage.pt'),
        source=sha(Path(__file__)),origins=reg['train_origins'],scenario=reg['scenario_hash'])
    atomic_json(folder/'registration.json',bind)
    common=dict(config=bind,seed=SEED,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],
        dependency_lock_hash=sha(ROOT/'uv.lock'),command=f'python -m scripts.measure_coupled_dispatch --part {part} --run {folder.name}')
    write_run(folder.name,report={},metrics=pd.DataFrame(),status='running',**common)
    for o in offsets:
        if o not in opening:
            start=max(k for k in opening if k<o)
            _,_,_,opening[o]=sequence(ResearchReference('fixed'),reg['config'],None,reg['train_origins'][start:o],folder,
                f'history_{start}_{o}',queue=opening[start])
    atomic_json(folder/'openings.json',{str(o):opening[o] for o in offsets})
    args=[(folder,reg['config'],reg['train_origins'][o:o+6],opening[o],o,(-.5,0.,.5)[i%3]) for i,o in enumerate(offsets)]
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        points=list(pool.map(prefix,args))
        jobs=[];groups={}
        for argument,pp in zip(args,points,strict=True):
            for p in pp:
                for mode in (('issued','immediate') if p['slot']==24 else ('issued',)):
                    key=(argument[4],p['slot'],mode)
                    groups[key]=dict(offset=key[0],point=p,mode=mode,rows=[])
                    jobs.extend((*argument,p,mode,ci) for ci in range(3))
        print(part,len(groups),'matrices',len(jobs)*3,'closed branches',flush=True)
        for o,slot,mode,ci,row in pool.map(measure,jobs):
            group=groups[o,slot,mode];group['rows'].append(row)
            if ci==2:
                anchor=settled(folder,group['rows'][1][1]['tag'])
                for choices in group['rows']:
                    for cell in choices:
                        d=compare(anchor,settled(folder,cell['tag']))
                        cell['joint']=d;cell['joint_score']=price_score(d)
                atomic_json(folder/f'matrix_{o}_{slot}_{mode}.json',group)
    hashes={p.name:sha(p) for p in folder.iterdir() if p.suffix=='.gz' or p.name.startswith('matrix_')}
    report=dict(matrices=len(groups),branches=len(jobs)*3,sha256=hashes,openings=sha(folder/'openings.json'))
    write_run(folder.name,report=report,metrics=pd.DataFrame([dict(matrices=len(groups),branches=len(jobs)*3)]),**common)


def guarded(run,fn,*args):
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.set_num_threads(1);torch.manual_seed(0)
        try:fn(folder,*args)
        except Exception as exc:
            write_run(folder.name,config={},metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,command=fn.__module__+'.'+fn.__name__,data_hash=MODEL_SHA)
            raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--part',choices=('fit','check'),required=True);ap.add_argument('--run',required=True)
    a=ap.parse_args();guarded(a.run,measure_run,a.part)
