"""Read-only behavioral audit of bounded repair candidates (train dates only)."""
import argparse,gzip,hashlib,io,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from runs.writer import write_run
from scripts.train_economic_repair import matched,rollout,summarize
from scripts.ranked_train_inputs import ROOT,MODEL_SHA
from safe_rl_v2.economic_learning import EconomicPolicy
from safe_rl_v2.coordinated_economic import CoordinatedEconomicPolicy
from safe_rl_v2.ranked_policy import State

def read_checkpoint(path):
    envelope=torch.load(path,weights_only=True,map_location='cpu')
    if hashlib.sha256(envelope['payload']).hexdigest()!=envelope['sha256']:raise ValueError('checkpoint digest mismatch')
    return torch.load(io.BytesIO(envelope['payload']),weights_only=True,map_location='cpu')

def behavior(rows):
    traces=[t for r in rows[:-1] for t in r['action_trace']]
    raw=np.array([t['raw'] for t in traces]);battery=raw[:,-1]
    return dict(raw_charge_slots=int((battery<0).sum()),raw_discharge_slots=int((battery>0).sum()),
        raw_battery_min=float(battery.min()),raw_battery_max=float(battery.max()),
        actual_charge_kwh=sum(t['charge_kwh'] for t in traces),actual_discharge_kwh=sum(t['discharge_kwh'] for t in traces),
        compute_mean_min=float(raw[:,:20].mean(1).min()),compute_mean_max=float(raw[:,:20].mean(1).max()))

def comparisons(report,suffix):
    b=report['final'+suffix];result={}
    for name in ['neutral','initial']:
        a=report[name+suffix]
        result[name]=dict(matched=matched(a,b),cost_delta=b['bill_plus_wear_sgd']-a['bill_plus_wear_sgd'],
            carbon_delta=b['carbon_kg']-a['carbon_kg'],work_delta=b['work']-a['work'],
            low_work_delta=b['bands']['low']-a['bands']['low'],high_work_delta=b['bands']['high']-a['bands']['high'])
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--run',required=True);ap.add_argument('--sequence-days',type=int,default=0);args=ap.parse_args()
    if args.sequence_days not in (0,212):raise ValueError('only predeclared full train-calendar audit supported')
    source=ROOT/'runs'/args.source;folder=ROOT/'runs'/args.run
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir();torch.set_num_threads(1)
    binding=json.loads((source/'registration.json').read_text());report=json.loads((source/'report.json').read_text())
    if binding.get('research_scenario') is not None:
        raise ValueError('use scripts.compare_research_candidate for versioned research scenarios')
    cfg=binding['config'];coordinated='actor' in cfg['training']['economic_learning']
    policy=CoordinatedEconomicPolicy() if coordinated else EconomicPolicy()
    policy.load_state_dict(read_checkpoint(source/'boundary.pt')['policy'])
    states=[];original=policy.act
    def capture(state,*a,**kw):
        states.append(state);return original(state,*a,**kw)
    policy.act=capture
    # Predeclared four-day window, no retuning or selection from a day sweep.
    rows,_,_,_=rollout(policy,cfg,torch.Generator().manual_seed(0),binding['train_origins'][:4],folder,'replayed_four')
    four=summarize(rows);suffix='_four' if coordinated else ''
    result=dict(source=args.source,original_learning_acceptance=report['learning_acceptance'],
        eight_day=comparisons(report,''),four_day_final=four,behavior_four=behavior(rows))
    if coordinated:
        result['four_day']=comparisons(report,'_four')
        result['four_day_replay_identical']=four==report['final_four']
        if not result['four_day_replay_identical']:raise ValueError('sealed final policy replay changed')
    metrics=[]
    with torch.no_grad():
        for i,state in enumerate(states):
            lo=state.obs.clone();hi=lo.clone();lo[520]=.1;hi[520]=.9
            low=policy.parameters_for(State(lo,state.tasks,state.ids))[1][4]
            high=policy.parameters_for(State(hi,state.tasks,state.ids))[1][4]
            mean,value,_=policy.parameters_for(state)
            metrics.append(dict(step=i,energy_value=float(value[4]),inventory_delta=float(high-low),
                learned_residual_delta=float(high-low)-1.6,battery_mean=float(mean[-1])))
    for k in ['energy_value','inventory_delta','learned_residual_delta']:
        x=np.array([m[k] for m in metrics]);result[k]=dict(minimum=float(x.min()),maximum=float(x.max()),std=float(x.std()),positive=int((x>0).sum()))
    result['scope']='bounded training-date replay; includes fixed inventory critic prior; not generalization or formal evaluation'
    if args.sequence_days:
        policy.act=original
        dates=binding['train_origins'][:args.sequence_days]
        (folder/'sequence_registration.json').write_text(json.dumps(dict(days=dates,source=args.source,objective='all original work, due service, pending queue and battery matched; lower bill+wear and carbon; low-price more, high-price less'),indent=2))
        initial=CoordinatedEconomicPolicy() if coordinated else EconomicPolicy()
        initial.load_state_dict(read_checkpoint(source/'initialization.pt')['policy'])
        sequence={}
        for name,p,arm in [('neutral',initial,'A'),('initial',initial,'D1'),('final',policy,'D1')]:
            seq,_,_,_=rollout(p,cfg,torch.Generator().manual_seed(0),dates,folder,'sequence_'+name,arm=arm)
            sequence[name]=summarize(seq)
            if name=='final':sequence['behavior']=behavior(seq)
            print('sequence finished',name,flush=True)
        sequence['comparison']=comparisons(sequence,'')
        sequence['passed']=all(c['matched'] and c['cost_delta']<0 and c['carbon_delta']<0 and c['low_work_delta']>0 and c['high_work_delta']<0 for c in sequence['comparison'].values()) and sequence['behavior']['actual_charge_kwh']>0 and sequence['behavior']['actual_discharge_kwh']>0
        result['sequence']=sequence
    result['source_sha256']={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ['registration.json','report.json','boundary.pt']}
    write_run(folder.name,config=binding,metrics=pd.DataFrame(metrics),report=result,command='python -m scripts.audit_economic_repair '+' '.join(__import__('sys').argv[1:]),seed=binding['seed'],data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest())
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
