"""Same-scenario frozen learned-component comparisons; refuses legacy scenario weights."""
import argparse
import hashlib
import json
import sys

import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from runs.writer import run_path, write_run
from safe_rl_v2.coordinated_economic import CoordinatedEconomicPolicy
from scenario.research_grid_pv import scenario_binding
from scripts.audit_economic_repair import read_checkpoint
from scripts.ranked_experiment import digest, atomic_json
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_economic_repair import rollout, summarize, matched


def require_scenario_binding(binding, name):
    if binding.get('research_scenario') != scenario_binding(name) or binding.get('initialization') != 'fresh':
        raise ValueError('candidate must be freshly trained under this exact research scenario')
    if binding.get('version') != 'v5.4-learning-r2-grid-pv-v1':
        raise ValueError('requires the explicitly versioned coordinated research candidate')


class Component:
    """Frozen intervention, never a PPO training sample or a separately trained arm."""
    def __init__(self, policy, *, task=True, battery=True):
        self.policy, self.task, self.battery = policy, task, battery

    def act(self, state, rng, **kwargs):
        if not kwargs.get('deterministic'): raise ValueError('component interventions are nontraining only')
        raw,order,_,values=self.policy.act(state,rng,**kwargs)
        raw=raw.clone()
        if not self.task:
            raw[:-1]=1.
            # State features encode relative deadline and priority; use explicit
            # environment-bound EDF reference for the task-disabled arm below.
        if not self.battery:raw[-1]=0.
        return raw,order,torch.tensor(0.),values


class BatteryOnly:
    def __init__(self, policy):self.policy=policy

    def act_env(self, env, state):
        raw,order,detail=ResearchReference('fixed').act_env(env,state)
        action,_,_,_=self.policy.act(state,None,rank=True,deterministic=True)
        raw[-1]=float(action[-1])
        return raw,order,dict(detail,arm='learned_battery_only',kind='frozen_component_intervention')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--scenario',default='pv25',choices=['pv25','grid_only','pv12_5','pv50','legacy_rich'])
    args=ap.parse_args()
    source=run_path(args.source,ROOT/'runs');folder=run_path(args.run,ROOT/'runs')
    if folder.exists():raise FileExistsError(folder)
    binding=json.loads((source/'registration.json').read_text())
    require_scenario_binding(binding,args.scenario)
    # Refuse changing execution/model code between fitting and comparison.
    for name, expected in binding['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'candidate source has changed: {name}')
    models={}
    for label,filename in [('initial','initialization.pt'),('final','boundary.pt')]:
        state=read_checkpoint(source/filename)
        if state['binding']!=digest(binding):raise ValueError('checkpoint/scenario binding mismatch')
        models[label]=CoordinatedEconomicPolicy();models[label].load_state_dict(state['policy'])
    variants={'fixed':ResearchReference('fixed'),'initial':models['initial'],
              'learned_task_only':Component(models['final'],battery=False),
              'learned_battery_only':BatteryOnly(models['final']), 'learned_joint':models['final'],
              'joint_rule':ResearchReference('joint_rule'),
              'task_rule_storage_mpc':ResearchReference('task_rule_storage_mpc')}
    dates=binding['train_origins'][:4];torch.set_num_threads(1);folder.mkdir()
    spec=dict(schema='research-component-comparison-v1',source=args.source,source_binding=digest(binding),
        scenario=scenario_binding(args.scenario),dates=dates,arms=list(variants),
        checkpoint_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['initialization.pt','boundary.pt']},
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['scripts/compare_research_candidate.py','evaluation/research_dispatch.py']},
        limitation='frozen interventions, not independently retrained ablations; strict pending/work matching required')
    atomic_json(folder/'registration.json',spec);report={};metrics=[]
    for label,policy in variants.items():
        rows,_,_,_=rollout(policy,binding['config'],None,dates,folder,label,research_scenario=args.scenario)
        r=summarize(rows);report[label]=r
        for reference in ['fixed','initial']:
            if reference not in report:continue
            base=report[reference];equal=matched(base,r)
            metrics.append(dict(arm=label,reference=reference,matched=equal,
                bill_delta=r['bill_plus_wear_sgd']-base['bill_plus_wear_sgd'] if equal else None,
                carbon_delta=r['carbon_kg']-base['carbon_kg'] if equal else None,
                work_delta=r['work']-base['work']))
    write_run(folder.name,config=spec,metrics=pd.DataFrame(metrics),report=report,
        command='python -m scripts.compare_research_candidate '+' '.join(sys.argv[1:]),seed=binding['seed'],
        data_hash=MODEL_SHA,scenario_hash=binding['scenario_hash'],
        dependency_lock_hash=hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest())


if __name__=='__main__':main()
