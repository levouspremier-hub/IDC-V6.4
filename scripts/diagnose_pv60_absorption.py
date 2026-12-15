"""Frozen PV60 checkpoint: attribute unused solar, intervene on charging, replay failed settlement."""
import argparse
from collections import Counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog
from scipy.sparse import diags, eye, hstack

from envs.ranked_dispatch import dispatch_command
from evaluation.solar_accounting import readings
from runs.writer import write_run
from scripts import ranked_experiment
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, traces, sha
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.r15_joint_start import load_start
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_continuation_storage import settled
from scripts.train_coupled_dispatch import read
from scripts.train_grid_pv_control import sequence

EPS = 1e-6
ETA = .95
SOURCE = ROOT.parent/'mixed-pv60-main/runs/v54_r15_pv60_joint_100k_s0_20261115'
ARCHIVE = ROOT.parent/'pv60-interim-diag/runs/pv60_interim_15936_20261115'
RECEIPT = 'docs/research/2026-11-15-pv60-15936-result.json'


def flatten(days):
    return [t for d in days for t in d['action_trace']]


def account(days):
    """Successive AC-side ceilings on each observed state, never reused as a multi-slot policy."""
    tally = Counter()
    for t in flatten(days):
        pv = .5*(t['bounds']['supply_kw']-18)
        spare = max(0.,pv-t['idc_kwh'])
        if spare <= 1e-9:
            continue
        charge = min(t['charge_kwh'],spare)
        b = t['bounds']
        e = t['end_kwh']-ETA*t['charge_kwh']+t['discharge_kwh']/ETA
        power = min(spare,10.)
        soc = min(power,max(0.,(90-e)/ETA))
        phys = min(soc,max(0.,(b['physical_interval_kwh'][1]-e)/ETA))
        allowed = min(phys,max(0.,(b['energy_interval_kwh'][1]-e)/ETA))
        if charge > allowed+EPS:
            raise ValueError('meter exceeds action interval')
        raw = t['raw'][-1]
        direction = 'hold' if raw==0 else 'discharge' if raw>0 else 'charge'
        tally.update(spare=spare,captured=charge,power_limit=spare-power,soc_limit=power-soc,
                     reserve_limit=soc-phys,closing_limit=phys-allowed,unused=allowed-charge,slots=1)
        tally['unused_'+direction] += allowed-charge
        tally['slots_'+direction] += 1
        tally['slots_large_charge'] += int(raw<=-.5)
        tally['slots_with_fill_room'] += int(allowed-charge>EPS)
        tally['start_soc_sum'] += e
    assert abs(sum(tally[k] for k in ('captured','power_limit','soc_limit','reserve_limit','closing_limit','unused'))
               -tally['spare']) < EPS
    return dict(tally)


def solar_ceiling(days):
    """Fixed metered work, ideal foresight, no grid charging or dumping battery output into surplus."""
    s = readings(days)
    n = len(s['pv'])
    deficit = np.maximum(0.,s['site']-s['pv'])
    base = np.array([.5*t['bounds']['base_kw'] for t in flatten(days)])
    dmin = np.maximum(0.,deficit-9.)
    dmax = np.minimum.reduce([np.full(n,10.),deficit,base])
    cmax = np.minimum(s['spare'],10.)
    ident = eye(n,format='csr')
    matrix = hstack([-ETA*ident,ident/ETA,ident-diags([1.],[-1],shape=(n,n))],format='csr')
    rhs=np.zeros(n)
    rhs[0]=days[0]['inventory']['initial_energy_kwh']
    bounds=[(0.,x) for x in cmax]+list(zip(dmin,dmax,strict=True))+[(10.,90.)]*(n-1)+[(50.,50.)]
    sol=linprog(np.r_[-np.ones(n),np.zeros(2*n)],A_eq=matrix,b_eq=rhs,bounds=bounds)
    if not sol.success:
        raise ValueError(sol.message)
    c,d,e=np.split(sol.x,3)
    assert np.minimum(c,d).max()<EPS and abs(e[-1]-50)<EPS and abs(sol.fun+c.sum())<EPS
    return float(c.sum())


class Probe:
    def __init__(self, model, seed, *, init=None, prefer_solar=False, override=None):
        self.model=model
        self.init=init
        self.rng=torch.Generator().manual_seed(seed)
        self.prefer_solar=prefer_solar
        self.override=override
        self.index=0
        self.probs=[]
        self.issued=None

    @torch.no_grad()
    def act_env(self,env,state):
        raw,order,_,_=self.model.act(state,self.rng,rank=True)
        original=float(raw[-1])
        if self.init is not None:
            ci=int(torch.nonzero(self.model.compute_support==raw[0]).item())
            probs=[]
            for m in (self.init,self.model):
                p=m.parameters_for(state)[0][3:].reshape(3,13)[ci].softmax(0)
                probs.append([float(p[m.battery_support==0].sum()),float(p[m.battery_support<0].sum()),
                              float(p[m.battery_support<=-.5].sum())])
            self.probs.append(probs)
        if self.prefer_solar:
            # PV above even full-site demand is known before allocating the current tasks.
            pv=float(env.pv_t[env.current_step])
            full=env._idc_power_kw(env.base_load+env.max_task_load_per_server,env.T_amb[env.current_step])
            guaranteed=max(0.,pv-full)*env.delta_t_hours
            if guaranteed>EPS:
                ids=[state.ids[i] for i in order]
                _,_,b=dispatch_command(env,raw.numpy(),ids)
                lo,hi=b['energy_interval_kwh']
                e=env.bess_energy_kWh
                neutral=np.clip(e,lo,hi)
                target=min(hi,e+ETA*guaranteed)
                if target>neutral+EPS:
                    level=-(target-neutral)/(hi-neutral)
                    if level<original:
                        raw=raw.clone()
                        raw[-1]=level
        if self.index==3*48+29:
            future=slice(env.current_step+1,env.horizon)
            arrival=np.maximum(0.,env.task_arrival_forecast[future])
            backlog=sum(t.remaining_work for t in env.candidates())
            ratio=(arrival+backlog/len(arrival))/env._group_capacity_per_step().sum()
            loads=env.base_load+np.clip(ratio,0.,env.max_task_load_per_server)
            demand=[env._idc_power_kw(np.full(env.model.N,l),t) for l,t in
                    zip(loads,env.temperature_forecast_t[future],strict=True)]
            self.issued=dict(pv=env.pv_forecast_t[future].tolist(),demand=demand,
                             wind=env.wind_forecast_t[future].tolist())
        if self.override is not None and self.index==self.override[0]:
            raw=raw.clone()
            raw[-1]=self.override[1]
        self.index+=1
        return raw.numpy(),order,dict(sampled_battery=original,applied=float(raw[-1]))


def failure_arm(folder,reg,ck,model,override,label):
    cursor=ck['cursor']
    dates=[reg['train_origins'][(4*cursor+i)%len(reg['train_origins'])] for i in range(4)]
    policy=Probe(model,100000+cursor,override=override)
    environments=[]
    make=ranked_experiment.make_day_env
    def capture(*args,**kwargs):
        e=make(*args,**kwargs)
        environments.append(e)
        return e
    error=None
    with patch.object(ranked_experiment,'make_day_env',capture):
        try:
            sequence(policy,reg['config'],None,dates,folder,label,energy=10.,queue=ck['next_task_queue'])
        except ValueError as exc:
            if not str(exc).startswith('actual closing energy'):
                raise
            error=str(exc)
    assert len(environments)==4 and all(len(e.trace)==48 for e in environments)
    steps=[t for e in environments for t in e.trace]
    return steps,policy.issued,error


def forecast_differences(issued,steps):
    anchor=steps[3*48+29]
    tail=steps[3*48+30:]
    observed_pv=np.array([t['bounds']['supply_kw']-18 for t in tail])
    reserve=np.array([t['bounds']['reserved_idc_kw'] for t in tail])
    issued_pv=np.array(issued['pv'])
    issued_load=np.array(issued['demand'])
    assert not any(issued['wind'])
    def net(pv,load):
        return float(ETA*.5*np.clip(18+pv-load,0,20).sum())
    ff=net(issued_pv,issued_load)
    af=net(observed_pv,issued_load)
    fa=net(issued_pv,reserve)
    aa=net(observed_pv,reserve)
    credit=anchor['bounds']['forecast_charge_credit_kwh']
    assert abs(ff/2-credit)<EPS
    assert abs(aa-(tail[-1]['end_kwh']-anchor['end_kwh']))<2e-5
    return dict(pv_forecast_kwh=.5*issued_pv.sum(),pv_actual_kwh=.5*observed_pv.sum(),
                load_forecast_kwh=.5*issued_load.sum(),reserved_actual_kwh=.5*reserve.sum(),
                raw_forecast_gain=ff,actual_solar_forecast_load=af,forecast_solar_actual_reserve=fa,
                actual_gain=aa,credited_after_margin=credit,
                all_tail_slots_at_limit=all(abs(t['end_kwh']-t['bounds']['physical_interval_kwh'][1])<EPS for t in tail),
                peak_grid_kw=max(t['grid_kw'] for t in tail),slots_at_grid_limit=sum(abs(t['grid_kw']-18)<1e-4 for t in tail))


def intervention_record(steps,base,error):
    chosen=steps[3*48+29]
    delivered=Counter()
    for row,sign in ((steps,1),(base,-1)):
        for t in row:
            for k,amount in t['served'].items(): delivered[k]+=sign*amount
    return dict(error=error,actual_close=steps[-1]['end_kwh'],slot29_raw=chosen['raw'][-1],
                slot29_solar_minus_load=.5*(chosen['bounds']['supply_kw']-18)-chosen['idc_kwh'],
                slot29_ac_charge=chosen['charge_kwh'],slot29_grid=.5*chosen['grid_kw'],
                slot29_end=chosen['end_kwh'],slot30_raw=steps[3*48+30]['raw'][-1],
                per_task_max_work_delta=max(abs(v) for v in delivered.values()),
                bill_delta=sum(t['purchase_sgd']+t['wear_sgd'] for t in steps)-sum(t['purchase_sgd']+t['wear_sgd'] for t in base),
                carbon_delta=sum(t['carbon_kg'] for t in steps)-sum(t['carbon_kg'] for t in base))


def audit(folder):
    receipt=read(ROOT/RECEIPT)
    assert sha(ARCHIVE/'report.json')==receipt['host_evidence']['audit_report_sha256']
    history=read(ARCHIVE/'report.json')
    assert sha(SOURCE/'boundary.pt')==history['source_sha256']
    reg=read(SOURCE/'registration.json')
    ck=read_checkpoint(SOURCE/'boundary.pt')
    assert ck['cursor']==83 and ck['binding']==digest(reg)
    init,origin=load_start()
    assert origin==reg['r15_start']
    model,_=load_start()
    model.load_state_dict(ck['policy'])
    spec=dict(checkpoint=history['source_sha256'],source=RECEIPT,scope='four pairs used for the published absorption rate',
              changes='train-only frozen diagnostics; no PPO updates; interventions are never training samples',
              matching_offsets=[[r['offset'],r['seed']] for r in history['comparisons'] if r['partial_vs_initial']['matched']])
    atomic_json(folder/'registration.json',spec)
    cases=[]
    for o,seed in spec['matching_offsets']:
        tag=f'partial_{o}_{seed}'
        for ext in ('.json.gz','_tail.json.gz'):
            assert sha(ARCHIVE/(tag+ext))==history['sha256'][tag+ext]
        old=settled(ARCHIVE,tag)
        dates=reg['train_origins'][o:o+6]
        q=traces(SOURCE/f'batch_{o//4:03}.json.gz')[-1]['next_task_queue']
        monitor=Probe(model,seed,init=init)
        replay=run_trajectory(monitor,reg['config'],dates,q,seed,folder,'observer_'+tag)
        for a,b in zip(flatten(old),flatten(replay),strict=True):
            assert (a['raw'],tuple(a['order']),a['served'],a['end_kwh'])==(b['raw'],tuple(b['order']),b['served'],b['end_kwh'])
        s=readings(old[:4])
        surplus=s['spare']>1e-9
        probs=np.array(monitor.probs)[surplus]
        forced=run_trajectory(Probe(model,seed,prefer_solar=True),reg['config'],dates,q,seed,folder,'solar_'+tag)
        new=readings(forced[:4])
        cases.append(dict(offset=o,seed=seed,meters=account(old[:4]),solar_ceiling=solar_ceiling(old[:4]),
                          probability_sums=probs.sum(axis=0).tolist(),probes=len(probs),
                          closed_loop=dict(spare=float(new['spare'].sum()),solar_charge=float(new['solar_charge'].sum()),
                              grid_charge=float((new['charge']-new['solar_charge']).sum()),compare=compare(old,forced))))
        print('measured',o,seed,flush=True)
    base,issued,error=failure_arm(folder,reg,ck,model,None,'failed_replay')
    orig=history['failure']['last_day']
    assert all(t['end_kwh']==a['end_kwh'] and t['raw'][-1]==a['raw_battery'] for t,a in zip(base[-48:],orig,strict=True))
    branches={'unchanged':intervention_record(base,base,error)}
    for slot,level in [(29,-.25),(30,-1.)]:
        tag=f'slot{slot}_charge{abs(level):g}'
        steps,_,error=failure_arm(folder,reg,ck,model,(3*48+slot,level),tag)
        assert all(a['end_kwh']==b['end_kwh'] and a['raw']==b['raw'] and a['order']==b['order']
                   for a,b in zip(base[:3*48+slot],steps[:3*48+slot],strict=True))
        branches[tag]=intervention_record(steps,base,error)
    result=dict(cases=cases,prior_replacement=float(model.replacement),failure_forks=branches,
                forecast=forecast_differences(issued,base),sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    write_run(folder.name,config=spec,metrics=pd.DataFrame([dict(offset=c['offset'],seed=c['seed'],**c['meters']) for c in cases]),
              report=result,command=f'python -m scripts.diagnose_pv60_absorption --run {folder.name}',seed=0,
              scenario_hash=reg['scenario_hash'],data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    guarded(parser.parse_args().run,audit)
