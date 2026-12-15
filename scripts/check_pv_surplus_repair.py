"""Host-only train-split verification of early settlement and the solar PPO reward."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from envs import pv_surplus_control as solar
from envs.mixed_cloud import mixed_queue
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.grid_pv_control import ControlPolicy, configure, update_actor
from safe_rl_v2.grid_pv_learning import fit_critic, learning_signals, optimizers
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.diagnose_pv60_absorption import ARCHIVE, SOURCE, RECEIPT, failure_arm, flatten
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.joint_sampling import collect_batch, sampling_pool
from scripts.measure_coupled_dispatch import guarded
from scripts.r15_joint_start import load_start
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA, registered
from scripts.train_coupled_dispatch import read
from scripts.train_grid_pv_control import sequence

BATCHES = 4
OFFSET = 56
PROBE_SEED = 200001
PAIRS = ((56,200001), (56,200002), (88,200002), (148,200002))


def recovery(steps, error):
    energy = 10.
    required = []
    served = Counter()
    for i, t in enumerate(steps):
        energy += .95*t['charge_kwh'] - t['discharge_kwh']/.95
        assert abs(energy-t['end_kwh']) < 1e-6 and 10.-1e-6 <= energy <= 90.+1e-6
        assert min(t['charge_kwh'], t['discharge_kwh']) < 1e-8 and t['grid_kw'] <= 18.+1e-6
        served.update(t['served'])
        if t['bounds'].get('required_charge_kwh', 0.) > 1e-6:
            required.append(i)
    close = [i for i in range(96, 192) if min(s['end_kwh'] for s in steps[i:]) >= 50.-1e-6]
    return dict(error=error, end_kwh=energy, kwh_at_9h=steps[-19]['end_kwh'],
                first_required_hours_left=(192-required[0])*.5 if required else None,
                maintained_50_hours=(191-close[0])*.5 if close else None,
                max_grid_kw=max(t['grid_kw'] for t in steps), work=sum(served.values()),
                bill_wear_sgd=sum(t['purchase_sgd']+t['wear_sgd'] for t in steps),
                carbon_kg=sum(t['carbon_kg'] for t in steps),
                deferrable_misses=sum(t['due_settlement']['deferrable_missed'] for t in steps),
                immediate_miss_slots=sum(t['due_settlement']['immediate_miss_points'] < 0 for t in steps))


def frozen(folder, reg, ck):
    model, _ = load_start()
    model.load_state_dict(ck['policy'])
    old, _, err = failure_arm(folder,reg,ck,model,None,'old_low_soc')
    archived = read(ARCHIVE/'report.json')['failure']['last_day']
    assert all(t['end_kwh']==a['end_kwh'] and t['raw'][-1]==a['raw_battery']
               for t,a in zip(old[-48:], archived, strict=True))
    patched = deepcopy(reg)
    solar.configure_legacy(patched['config'])
    reserve = deepcopy(patched)
    del reserve['config']['training']['solar_reward']
    del reserve['config']['training']['solar_action_credit']
    guard, _, guard_err = failure_arm(folder,reserve,ck,model,None,'guard_low_soc')
    both, _, both_err = failure_arm(folder,patched,ck,model,None,'both_low_soc')
    for a,b in zip(guard,both,strict=True):
        assert (a['raw'],a['order'],a['end_kwh'],a['served']) == (b['raw'],b['order'],b['end_kwh'],b['served'])
        for name in ('ppo_reward','energy_reward'):
            assert abs(b[name]-a[name]-b['solar_reward']['points']) < 1e-9
    assert all(a['raw']==b['raw'] and a['end_kwh']==b['end_kwh'] for a,b in zip(old[:96],both[:96],strict=True))
    before = recovery(old, err)
    after = recovery(both, both_err)
    assert err and guard_err is both_err is None and abs(after['end_kwh']-50.) < 1e-6
    assert after['maintained_50_hours'] >= solar.READY_HOURS and after['first_required_hours_left'] > 9.
    return dict(old=before, repaired=after, reward_only_equal_executions=len(both))


@torch.no_grad()
def probe_probability(model, states):
    readings = []
    for state in states:
        logits = model.parameters_for(state)[0]
        battery = logits[3:].reshape(-1, len(model.battery_support)).softmax(-1)
        charge = battery[:, model.battery_support < 0].sum(-1)
        readings.append(float(charge[0] if len(charge)==1 else logits[:3].softmax(0) @ charge))
    return float(np.mean(readings))


def outcome(days):
    s = readings(days[:4])
    return dict(solar_charge_kwh=float(s['solar_charge'].sum()), surplus_kwh=float(s['spare'].sum()),
                absorption=float(s['solar_charge'].sum()/s['spare'].sum()))


def fresh_arm(folder, reg, cfg, arm, pool, states, dates, opening):
    torch.manual_seed(0)
    model = ControlPolicy()
    actor, critic = optimizers(model,cfg)
    assert not actor.state and not critic.state
    rng, shuffle = _generators(0)
    origins = reg['train_origins']
    queue, energy = mixed_queue(origins[0]), 50.
    _, calibration, _, _ = sequence(model,cfg,torch.Generator().manual_seed(200000),origins[:4],
                                    folder,'calibrate_'+arm,training=True)
    average = learning_signals(calibration).mean(0)
    reference = run_trajectory(model,cfg,dates,opening,PROBE_SEED,folder,'start_'+arm)
    def checkpoint(cursor):
        save_checkpoint(folder/f'{arm}_{cursor}.pt',dict(schema='pv60-fresh-paired-probe-v1',
            binding=digest(read(folder/'registration.json')), arm=arm, cursor=cursor, policy=model.state_dict(),
            actor_optimizer=actor.state_dict(), critic_optimizer=critic.state_dict(), rng=rng.get_state(),
            shuffle=shuffle.get_state(), torch_rng=torch.get_rng_state(), next_start_kwh=energy,
            next_task_queue=queue, average_signal=average.tolist()))
    checkpoint(0)
    history = [probe_probability(model,states)]
    # Keep trajectories of both arms separately, including each low/high-inventory branch.
    arm_folder = folder/arm
    arm_folder.mkdir()
    for i in range(BATCHES):
        rows,batch,energy,queue,adv,fit_states,targets,starts = collect_batch(
            pool,model,cfg,rng,origins[4*i:4*i+4],arm_folder,i,energy,queue,average)
        for row, transition in zip(flatten(rows),batch,strict=True):
            if transition.solar_uptake is not None:
                b = row['bounds']
                unit = min(b['request_surplus_ac_kwh'],b['rated_ac_charge_kwh'])
                actual_bin = model.battery_support == transition.raw[-1]
                assert transition.solar_uptake[actual_bin].item()*unit <= row['solar_reward']['solar_charge_kwh']+1e-6
        fit_critic(model,critic,fit_states,targets,pairs=[starts],steps=cfg['training']['economic_repair']['critic_steps'])
        update_actor(batch,model,actor,shuffle,cfg,adv)
        rate = cfg['training']['economic_repair']['average_rate']
        average = (1-rate)*average + rate*learning_signals(batch).mean(0)
        history.append(probe_probability(model,states))
        checkpoint(i+1)
        print(arm, i+1, history[-1], flush=True)
    final = run_trajectory(model,cfg,dates,opening,PROBE_SEED,folder,'end_'+arm)
    return dict(prob_charge=history, initial=outcome(reference), final=outcome(final),
                settled=compare(reference,final), initial_weights=policy_state_hash(read_checkpoint(folder/f'{arm}_0.pt')['policy']))


def paired_execution(folder, cfg, reg):
    result = []
    for offset, seed in PAIRS:
        dates = reg['train_origins'][offset:offset+6]
        opening = traces(SOURCE/f'batch_{offset//4:03}.json.gz')[-1]['next_task_queue']
        arms = {}
        for label, ck_name in [('initial','with_action_credit_0'),('no_reward','reserve_only_4'),
                               ('final','with_action_credit_4')]:
            policy = ControlPolicy()
            policy.load_state_dict(read_checkpoint(folder/f'{ck_name}.pt')['policy'])
            arms[label] = run_trajectory(policy,cfg,dates,opening,seed,folder,f'paired_{offset}_{seed}_{label}')
        result.append(dict(offset=offset,seed=seed,meters={k:outcome(v) for k,v in arms.items()},
                           final_vs_initial=compare(arms['initial'],arms['final']),
                           final_vs_no_reward=compare(arms['no_reward'],arms['final'])))
    return result


def audit(folder):
    reg = read(SOURCE/'registration.json')
    ck = read_checkpoint(SOURCE/'boundary.pt')
    assert ck['cursor']==83 and ck['binding']==digest(reg)
    assert sha(ARCHIVE/'report.json')==read(ROOT/RECEIPT)['host_evidence']['audit_report_sha256']
    assert sha(SOURCE/'boundary.pt')==read(ARCHIVE/'report.json')['source_sha256']
    cfg = configure(registered()[2])
    cfg['research_scenario'] = reg['config']['research_scenario']
    solar.configure_legacy(cfg)
    spec = dict(scenario=cfg['research_scenario'], checkpoint=sha(SOURCE/'boundary.pt'),
                frozen='batch 84, 10 kWh opening, same queue and RNG, old/guard/both',
                fresh='seed 0, four ordinary on-policy batches per arm, identical architecture and empty optimizers',
                config=cfg,batches=BATCHES, probe_offset=OFFSET, probe_seed=PROBE_SEED, paired_cases=PAIRS)
    atomic_json(folder/'registration.json',spec)
    with forbid_online_optimization(), sampling_pool(3) as pool:
        replay = frozen(folder,reg,ck)
        print('recovery', replay, flush=True)
        dates = reg['train_origins'][OFFSET:OFFSET+6]
        opening = traces(SOURCE/f'batch_{OFFSET//4:03}.json.gz')[-1]['next_task_queue']
        torch.manual_seed(0)
        days,batch,_,_ = sequence(ControlPolicy(),cfg,torch.Generator().manual_seed(PROBE_SEED),
                                  dates[:4],folder,'probe',training=True,queue=opening)
        states = [t.state for t,row in zip(batch,flatten(days),strict=True)
                  if t.battery_controllable and row['solar_reward']['surplus_kwh'] > 1e-6
                  and row['bounds']['energy_interval_kwh'][1] > row['end_kwh']-.95*row['charge_kwh']+row['discharge_kwh']/.95+1e-5
                  and row['bounds'].get('required_charge_kwh',0.) < 1e-6]
        assert states
        arms = {}
        for arm in ('reserve_only','with_reward','with_action_credit'):
            variant = deepcopy(cfg)
            if arm!='with_action_credit':
                del variant['training']['solar_action_credit']
            if arm=='reserve_only':
                del variant['training']['solar_reward']
            arms[arm] = fresh_arm(folder,reg,variant,arm,pool,states,dates,opening)
        assert len({a['initial_weights'] for a in arms.values()}) == 1
        settled = [traces(folder/f'end_{a}.json.gz')+traces(folder/f'end_{a}_tail.json.gz') for a in arms]
        pairs = paired_execution(folder,cfg,reg)
    result=dict(paired=pairs,frozen=replay,matched_opportunity_states=len(states),arms=arms,final_cross_arm=compare(settled[0],settled[-1]),
                credit_vs_meter_only=compare(settled[1],settled[2]),
                sha256={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()})
    metrics=pd.DataFrame([dict(arm=a,main_steps=i*192,charge_probability=v) for a,r in arms.items()
                          for i,v in enumerate(r['prob_charge'])])
    write_run(folder.name,config=spec,metrics=metrics,report=result,
              command=f'python -m scripts.check_pv_surplus_repair --run {folder.name}',
              seed=0,scenario_hash=reg['scenario_hash'],data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'))


def opportunity_groups(rows,batch):
    groups = {'discretionary_surplus':[], 'expensive_deficit':[]}
    for t,r in zip(batch,flatten(rows),strict=True):
        b = r['bounds']
        if not t.battery_controllable or b.get('required_charge_kwh',0.) > 1e-6:
            continue
        if b['energy_interval_kwh'][1] <= b['start_kwh']+1e-5:
            continue
        if r['solar_reward']['surplus_kwh'] > 1e-6:
            groups['discretionary_surplus'].append(t.state)
        elif r['price_sgd_per_kwh'] >= solar.PRICE_REFERENCE and r['idc_kwh']-.5*(b['supply_kw']-18.) > 1e-6:
            groups['expensive_deficit'].append(t.state)
    return groups


def specificity(folder, source_name):
    """Check whether the fresh policy also increases charging in expensive non-solar slots."""
    from runs.writer import run_path
    path = Path(source_name)
    source = run_path(path.name, path.parent if path.is_absolute() else ROOT/'runs')
    result = read(source/'report.json')
    assert read(source/'manifest.json')['status'] == 'success'
    for name, expected in result['sha256'].items():
        assert sha(source/name) == expected, name
    reg = read(SOURCE/'registration.json')
    cfg = read(source/'registration.json')['config']
    origins = reg['train_origins'][OFFSET:OFFSET+4]
    opening = traces(SOURCE/f'batch_{OFFSET//4:03}.json.gz')[-1]['next_task_queue']
    torch.manual_seed(0)
    policy = ControlPolicy()
    rows,batch,_,_ = sequence(policy,cfg,torch.Generator().manual_seed(PROBE_SEED),
                              origins,folder,'states',training=True,queue=opening)
    groups = opportunity_groups(rows,batch)
    assert len(groups['discretionary_surplus']) == result['matched_opportunity_states']
    stats = {}
    for arm in ('reserve_only','with_reward','with_action_credit'):
        stats[arm] = []
        for i in (0,BATCHES):
            policy.load_state_dict(read_checkpoint(source/f'{arm}_{i}.pt')['policy'])
            stats[arm].append({k:probe_probability(policy,states) for k,states in groups.items()})
        assert abs(stats[arm][-1]['discretionary_surplus']-result['arms'][arm]['prob_charge'][-1]) < 1e-8
    bind = dict(source=source_name, source_report=sha(source/'report.json'),
                source_manifest=sha(source/'manifest.json'), seed=PROBE_SEED, offset=OFFSET)
    atomic_json(folder/'registration.json',bind)
    write_run(folder.name,config=bind,metrics=pd.DataFrame([dict(arm=k,**v[-1]) for k,v in stats.items()]),
              report=dict(counts={k:len(v) for k,v in groups.items()},probabilities=stats,
                          verified_artifacts=len(result['sha256'])),
              command=f'python -m scripts.check_pv_surplus_repair --source {source_name} --run {folder.name}',
              seed=0,scenario_hash=reg['scenario_hash'],data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True)
    ap.add_argument('--source',help='completed three-arm run to audit for opportunity specificity')
    args=ap.parse_args()
    if args.source:
        guarded(args.run,specificity,args.source)
    else:
        guarded(args.run,audit)
