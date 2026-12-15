"""Independently re-evaluate saved probabilities, matched returns, settlement and end inventory."""
import argparse
import gzip
import json
import numpy as np
import pandas as pd
import torch
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from safe_rl_v2.conservative_joint_credit import ConservativePolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare,traces
from scripts.train_joint_metered_credit import ROOT,MODEL_SHA,CHECK,UPDATES,run_path,write_run,sha,digest


def read_rows(path):
    with gzip.open(path) as stream:return json.load(stream)


def flows(days):
    charge=discharge=minimum=charge_cost=discharge_value=0.
    first_discharge=last_charge=0.
    for i,day in enumerate(days[:4]):
        energy=day['inventory']['initial_energy_kwh']
        for slot in day['action_trace']:
            c,d=slot['charge_kwh'],slot['discharge_kwh']
            lo=slot['bounds']['energy_interval_kwh'][0]
            minimum+=min(c,max(0.,lo-energy)/.95)
            charge+=c
            discharge+=d
            charge_cost+=c*slot['price_sgd_per_kwh']
            discharge_value+=d*slot['price_sgd_per_kwh']
            first_discharge+=d if i==0 else 0.
            last_charge+=c if i==3 else 0.
            energy=slot['end_kwh']
    return dict(charge=charge,discharge=discharge,minimum_charge=minimum,
        charge_tariff_total=charge_cost,discharge_tariff_total=discharge_value,
        first_day_discharge=first_discharge,fourth_day_charge=last_charge)


def stage_metrics(source,original,stage):
    training = original if stage=='compute' else source
    data = training/(stage+'_branches.json.gz')
    registration = json.loads((training/'registration.json').read_text())
    rows=read_rows(data)
    assert len(rows)==40 and len({(r['offset'],r['slot']) for r in rows})==40
    for row in rows:
        scores = -BILL_POINTS_PER_SGD*np.array(row['bill_delta'])-CARBON_POINTS_PER_KG*np.array(row['carbon_delta'])
        np.testing.assert_allclose(scores,row['scores'],atol=1e-10,rtol=0)
        valid = np.array(row['valid'])
        assert (np.array(row['misses'])[valid]==0).all()
        np.testing.assert_allclose(row['end_kwh'],50,atol=1e-6,rtol=0)
    x=torch.tensor([r['point']['x'] for r in rows])
    idx=slice(0,3) if stage=='compute' else slice(3,None)
    old=torch.tensor([r['point']['logits'][idx] for r in rows]).double()
    results=[]
    for n in UPDATES:
        model=ConservativePolicy()
        ck=read_checkpoint(training/f'{stage}_{n}.pt')
        assert ck['binding']==digest(registration) and ck['data_sha256']==sha(data) and ck['cursor']==n
        if stage=='compute':
            missing,extra=model.load_state_dict(ck['policy'],strict=False)
            assert missing==['parent_compute_mass'] and not extra
        else:
            model.load_state_dict(ck['policy'],strict=True)
            parent=read_checkpoint(source/'compute.pt')['policy']
            for k,v in ck['policy'].items():
                if not k.startswith('battery_adjustment.') and k!='parent_compute_mass':
                    assert torch.equal(parent[k],v)
        head=model.compute_adjustment if stage=='compute' else model.battery_adjustment
        with torch.no_grad():
            if n==0:
                intercept=head(x).clone()
                start=ck['policy']
            assert all(torch.equal(v,start[k]) for k,v in ck['policy'].items() if not k.startswith(stage+'_adjustment.'))
            logits=old+head(x)-intercept
            p=logits.softmax(-1)
            if stage=='compute':p=.9*old.softmax(-1)+.1*p
        measures=[]
        for r,pr in zip(rows,p.numpy(),strict=True):
            q=np.array(r['scores']);v=np.array(r['valid'])
            if r['offset'] not in CHECK or v.sum()<2:continue
            best=v & (q>=q[v].max()-1e-6)
            if np.array_equal(best,v):continue
            pm=pr[best].sum();gap=q[v].max()-np.average(q[v],weights=pr[v])
            levels=np.array(r['levels'])
            if stage=='battery':
                directions=sorted(set(np.sign(levels[best])))
            else:directions=np.array(r['levels'])[best].tolist()
            measures.append(dict(offset=r['offset'],slot=r['slot'],best=directions,top_mass=pm,regret=gap,
                invalid_mass=pr[~v].sum(), action_mass={str(k):pr[levels==k].sum() for k in levels}))
        results.append(dict(updates=n,states=len(measures),top_mass=np.mean([a['top_mass'] for a in measures]),
            regret=np.mean([a['regret'] for a in measures]),invalid_mass=np.mean([a['invalid_mass'] for a in measures]),
            by_state=measures))
    return results


def run(source,original,folder):
    reg=json.loads((source/'registration.json').read_text());r=json.loads((source/'report.json').read_text())
    assert json.loads((source/'manifest.json').read_text())['status']=='success'
    for f,h in reg['source_hashes'].items():assert sha(ROOT/f)==h
    for f,h in r['sha256'].items():assert sha(source/f)==h
    assert sha(original/'compute_branches.json.gz')==reg['compute_data']
    assert sha(original/'compute_128.pt')==reg['compute_checkpoint']
    out={}
    for stage in ('compute','battery'):
        check=stage_metrics(source,original,stage)
        hist=r[stage]['curve' if stage=='compute' else 'fit']
        for actual,expected in zip(check,hist,strict=True):
            assert actual['states']==expected['check']['states']
            assert abs(actual['top_mass']-expected['check']['top_mass'])<1e-6
            assert abs(actual['regret']-expected['check'].get('regret',expected['check'].get('matched_expected_regret')))<1e-7
        closed=[]
        for ex in r[stage]['execution']:
            key=f"{ex['offset']}_{ex['seed']}"
            def settled(label):
                return traces(source/f'{label}_{key}.json.gz')+traces(source/f'{label}_{key}_tail.json.gz')
            ref,test=settled('start'),settled(stage)
            assert compare(ref,test)==ex['comparison']
            head=[t for day in test[:4] for t in day['action_trace']]
            for row in test:
                e=row['inventory']['initial_energy_kwh']
                for t in row['action_trace']:
                    c,d=t['charge_kwh'],t['discharge_kwh'];e+=.95*c-d/.95
                    assert abs(e-t['end_kwh'])<1e-7 and 10-1e-7<=e<=90+1e-7 and min(c,d)<1e-8 and t['grid_kw']<=18+1e-6
            assert abs(e-50)<1e-6
            baseline=settled('compute') if stage=='battery' else ref
            current_flows=flows(test)
            assert all(abs(current_flows[k]-ex[k])<1e-7 for k in ('charge','discharge','minimum_charge'))
            closed.append(dict(offset=ex['offset'],seed=ex['seed'],half=ex['half'],misses=ex['due']-ex['on_time'],matched=ex['comparison']['matched'],
                due=ex['due'],versus_previous_stage=compare(baseline,test),
                start_flows=flows(ref),flows=current_flows,
                charge=ex['charge'],discharge=ex['discharge'],minimum_charge=ex['minimum_charge'],
                charge_price=sum(t['price_sgd_per_kwh']*t['charge_kwh'] for t in head)/ex['charge'] if ex['charge'] else None,
                discharge_price=sum(t['price_sgd_per_kwh']*t['discharge_kwh'] for t in head)/ex['discharge'] if ex['discharge'] else None,
                bill_delta=ex['comparison']['comparable_bill_delta'],carbon_delta=ex['comparison']['comparable_carbon_delta']))
        out[stage]=dict(checkpoints=check,closed=closed)
    write_run(folder.name,config={'source':source.name,'report_sha256':sha(source/'report.json')},
        metrics=pd.DataFrame(),report={'verification_passed':True,**out},seed=0,data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'),
        command='python -m scripts.audit_conservative_joint_credit --run '+folder.name+' --source '+source.name+' --original '+str(original))


if __name__=='__main__':
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--original',required=True);ap.add_argument('--run',required=True);a=ap.parse_args()
    out=run_path(a.run,ROOT/'runs');out.mkdir(exist_ok=False)
    torch.set_num_threads(1);run(run_path(a.source,ROOT/'runs'),Path(a.original),out)
