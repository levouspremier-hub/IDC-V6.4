"""Same-state single-action interventions in the registered train-only IDC trajectories."""
import argparse
from copy import deepcopy
from pathlib import Path
import gzip
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from runs.writer import run_path, write_run
from safe_rl_v2.battery_credit_r10 import BatteryPolicy
from safe_rl_v2.grid_pv_learning import return_targets
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, traces
from scripts.ranked_experiment import atomic_json, digest, episode
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_grid_pv_control import sequence

SOURCE = Path('/srv/idc/training/r10-joint-100k/runs/v54_r10_joint_100k_s0_20261114')
CHECKPOINTS = ('initialization', 'actor_step_25152', 'actor_step_50112', 'actor_step_75072', 'boundary')
SLOTS = (0, 8, 16, 24, 32, 40)
COMPUTE = (0., .5, 1.)
BATTERY = (-.5, 0., .5)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model(source, name):
    reg = json.loads((source/'registration.json').read_text())
    report = json.loads((source/'report.json').read_text())
    path = source/(name+'.pt')
    if sha(path) != report['sha256'][path.name]:
        raise ValueError('unbound checkpoint')
    state = read_checkpoint(path)
    if state['binding'] != digest(reg) or state['schema'] != reg['protocol']:
        raise ValueError('wrong joint checkpoint')
    policy = BatteryPolicy()
    policy.load_state_dict(state['policy'], strict=True)
    return policy.eval(), state, reg


class OneAction:
    """Replay consumes the frozen actor's original draws, including at the intervention."""
    def __init__(self, model, rng, slot, component, value):
        self.model = model
        self.rng = rng
        self.slot = slot
        self.component = component
        self.value = value
        self.choice = None

    @torch.no_grad()
    def act_env(self, env, state):
        raw, order, _, _ = self.model.act(state,self.rng,rank=True)
        action = raw.numpy().copy()
        if self.slot == env.task_step:
            logits = self.model.parameters_for(state)[0]
            self.choice = dict(raw_compute=float(raw[0]),raw_battery=float(raw[-1]),
                order=[state.ids[i] for i in order], compute_p=logits[:3].double().softmax(0).tolist(),
                battery_p=logits[3:].double().softmax(0).tolist(),
                flexible=sum(float(t.remaining_work) for t in env.candidates()
                             if not t.requires_immediate_response and t.latest_finish_time-env.task_step>1),
                initial_kwh=float(env.bess_energy_kWh))
            if self.component=='compute':
                action[:20]=self.value
            elif self.component=='battery':
                action[-1]=self.value
        return action,order,{'intervened':self.slot==env.task_step and self.component is not None}


def simulate(model,cfg,dates,folder,tag,seed,slot,component,value,*,opening=None):
    actor = OneAction(model,torch.Generator().manual_seed(seed),slot,component,value)
    rows,_,energy,q = sequence(actor,cfg,None,dates[:4],folder,tag,queue=opening)
    tail,_,_,_ = sequence(ResearchReference('fixed'),cfg,None,dates[4:6],folder,tag+'_settled',energy=energy,queue=q)
    return rows+tail,actor.choice


def step_data(rows, slot):
    t = next(t for r in rows for t in r['action_trace'] if t['task_step']==slot)
    return {k:t[k] for k in ('raw','order','mapped','actual','served','completed_work',
            'served_deferrable_work','end_kwh','charge_kwh','discharge_kwh','ppo_reward')}


def relative(base, alt):
    cmp = compare(base,alt)
    reward = lambda rs: sum(t['ppo_reward'] for r in rs for t in r['action_trace'])
    cmp['ppo_return_delta']=reward(alt)-reward(base)
    cmp['metered_return_delta']=-BILL_POINTS_PER_SGD*cmp['bill_delta']-CARBON_POINTS_PER_KG*cmp['carbon_delta']
    return cmp


def training_replay(source,folder):
    policy,state,reg = load_model(source,'boundary.previous')
    cursor=state['cursor']
    assert cursor==520
    dates=[reg['train_origins'][(4*cursor+i)%len(reg['train_origins'])] for i in range(4)]
    rng=torch.Generator().set_state(state['rng'])
    rows,batch,_,q=sequence(policy,reg['config'],rng,dates,folder,'batch521_replay',training=True,
                            energy=state['next_start_kwh'],queue=state['next_task_queue'])
    old=traces(source/'batch_521.json.gz')
    for r,s in zip(traces(folder/'batch521_replay.json.gz'),old,strict=True):
        assert r['action_trace']==s['action_trace'] and r['next_task_queue']==s['next_task_queue']
    last=read_checkpoint(source/'boundary.pt')
    assert q==last['next_task_queue'] and torch.equal(rng.get_state(),last['rng'])
    adv,_=return_targets(batch,reg['config'],average_signal=state['average_signal'])
    a=adv[:,0]+adv[:,4];norm=(a-a.mean())/a.std(unbiased=False).clamp_min(1e-6)
    with torch.no_grad():
        p=torch.stack([policy.parameters_for(t.state)[0][:3].double().softmax(0) for t in batch])
    def stats(ix):
        return dict(n=len(ix),mean_actor_advantage=float(norm[ix].mean()) if ix else None)
    return dict(batch=521,raw_logp_execution_and_rng_exact=True,
                by_compute={str(g):stats([i for i,t in enumerate(batch) if t.raw[0]==g]) for g in COMPUTE},
                mean_compute_p=p.mean(0).tolist(),mean_abs_normalized_adv=float(norm.abs().mean()))


def archive_meter(source):
    data=[]
    for name in ['initial','actor_step_25152','actor_step_50112','actor_step_75072','final']:
        v=np.zeros(9)
        for seed in range(200000,200008):
            tag=name if seed==200000 and name in ('initial','final') else f'{name}_seed{seed}'
            for i,row in enumerate(traces(source/(tag+'.json.gz'))):
                opening=row['inventory']['initial_energy_kwh']
                for t in row['action_trace']:
                    c,d=t['charge_kwh'],t['discharge_kwh'];lo=t['bounds']['energy_interval_kwh'][0]
                    compulsory=min(c,max(0.,lo-opening)/.95)
                    v += [c,d,compulsory,c*(t['raw'][-1]>=0),c*(i==3),d*(i==0),
                          t['price_sgd_per_kwh']*c,t['price_sgd_per_kwh']*d,t['price_sgd_per_kwh']*compulsory]
                    opening=t['end_kwh']
        data.append(dict(stage=name,charge=v[0]/8,discharge=v[1]/8,corridor_minimum_charge=v[2]/8,
            charge_at_noncharge_raw=v[3]/8,day4_charge=v[4]/8,day1_discharge=v[5]/8,
            charge_price=v[6]/v[0],discharge_price=v[7]/v[1],minimum_charge_price=v[8]/v[2] if v[2] else None))
    return data


def run(folder):
    from scripts.r10_joint_start import PROTOCOL
    proof=json.loads((ROOT/'docs/research/2026-11-14-r10-joint-100k-result.json').read_text())
    assert sha(SOURCE/'report.json')==proof['artifacts_sha256']['training']
    assert sha(SOURCE.with_name(SOURCE.name+'_audit')/'report.json')==proof['artifacts_sha256']['audit']
    model,_,reg=load_model(SOURCE,'boundary')
    assert reg['protocol']==PROTOCOL
    cfg=reg['config'];dates=reg['train_origins'][:6]
    spec=dict(source=str(SOURCE),sources={n:sha(SOURCE/(n+'.pt')) for n in CHECKPOINTS},
              slots=SLOTS,compute=COMPUTE,battery=BATTERY,dates=dates,seed=200000)
    atomic_json(folder/'registration.json',spec)
    result=dict(training_replay=training_replay(SOURCE,folder))
    base,_=simulate(model,cfg,dates,folder,'control',200000,None,None,None)
    ref=traces(SOURCE/'final.json.gz')
    for a,b in zip(base[:4],ref,strict=True):
        for x,y in zip(a['action_trace'],b['action_trace'],strict=True):
            for k in ('raw','order','mapped','actual','served','end_kwh'):
                assert digest(x[k])==digest(y[k]),k
    for name,levels in [('compute',COMPUTE),('battery',BATTERY)]:
        out=[]
        for slot in SLOTS:
            for k,level in enumerate(levels):
                rows,choice=simulate(model,cfg,dates,folder,f'{name}_{slot}_{k}',200000,slot,name,level)
                first=step_data(rows,slot); original=step_data(base,slot)
                assert first['order']==original['order']
                assert (first['raw'][-1]==original['raw'][-1] if name=='compute' else first['raw'][:20]==original['raw'][:20])
                out.append(dict(slot=slot,level=level,choice=choice,first=first,baseline=original,
                                result=relative(base,rows)))
        result[name]=out
        atomic_json(folder/(name+'_results.json'),out)
    result['meter']=archive_meter(SOURCE)
    common=dict(config=spec,metrics=pd.DataFrame([dict(component=c,slot=r['slot'],level=r['level'],**r['result'])
        for c in ('compute','battery') for r in result[c]]),report=result,seed=0,data_hash=MODEL_SHA,
        command='python -m scripts.diagnose_joint_actions --run '+folder.name,
        scenario_hash=reg['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'))
    write_run(folder.name,**common)


if __name__=='__main__':
    import fcntl
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    p=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p.mkdir(exist_ok=False);torch.set_num_threads(1)
        with forbid_online_optimization():run(p)
