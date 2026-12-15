"""Compare one storage action under three observable continuation policies on train dates."""
import argparse
import fcntl
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.joint_metered_credit import credit_features
from safe_rl_v2.tempered_battery_policy import TemperedBatteryPolicy
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_conservative_joint_credit import flows
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, traces
from scripts.diagnose_joint_actions import SOURCE, sha
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_grid_pv_control import sequence
from scripts.train_settled_battery import ORIGINAL
from scripts.train_economic_repair import summarize
from runs.writer import run_path, write_run

PARENT = ROOT.parent / 'r11d-credit/runs/tempered_battery_short_20261114'
TRAIN = (8, 52, 104, 132)
CHECK = (62, 176)
SLOTS = (0, 8, 24, 72, 144, 168)
ACTIONS = (-.5, 0., .5)
CONTINUATIONS = ('parent', 'hold', 'replenish')
SEED = 200000


def load_parent():
    ck = read_checkpoint(PARENT/'round_3.pt')
    model = TemperedBatteryPolicy()
    model.load_state_dict(ck['policy'])
    return model.eval()


def setup(folder):
    parent_reg = json.loads((PARENT/'registration.json').read_text())
    proof = json.loads((ROOT/'docs/research/2026-11-14-r11-joint-credit.json').read_text())['r11d']
    if sha(PARENT/'report.json') != proof['report_sha256'] or sha(PARENT/'round_3.pt') != proof['final_checkpoint_sha256']:
        raise ValueError('wrong parent artifacts')
    ck = read_checkpoint(PARENT/'round_3.pt')
    if ck['binding'] != digest(parent_reg) or ck['schema'] != parent_reg['protocol']:
        raise ValueError('wrong parent protocol')
    for path, expected in parent_reg['sources'].items():
        if sha(ROOT/path) != expected:
            raise ValueError('parent source mismatch: '+path)
    cfg = parent_reg['config']
    original_reg = json.loads((SOURCE/'registration.json').read_text())
    dates = original_reg['train_origins']
    opened = {}
    for before, after in ((0,8),(8,52),(52,104),(104,156)):
        opened[after] = traces(ORIGINAL/f'prefix_{before}_{after}.json.gz')[-1]['next_task_queue']
    for before, after in ((52,62),(104,132),(156,176)):
        _, _, _, opened[after] = sequence(ResearchReference('fixed'), cfg, None, dates[before:after],
            folder, f'prefix_{before}_{after}', queue=opened[before])
    atomic_json(folder/'openings.json', {str(o):opened[o] for o in (*TRAIN,*CHECK)})
    return cfg, dates, opened, original_reg


def refill(state):
    """Below the target, restore only at a low currently visible tariff."""
    x = credit_features(state)
    step = round((1-float(state.obs[522]))*48)
    visible = state.obs[136:184][step:] * 4.5
    if x[0] > visible.quantile(.25) or x[11] >= .5:
        return 0.
    max_fraction = float((.5-x[11])*100/(.95*10))
    return -max(v for v in (0.,1/32,1/16,1/8,.25,.5,1.) if v <= max_fraction)


class Intervention:
    def __init__(self, model, slot, prefix, level, continuation):
        self.model = model
        self.rng = torch.Generator().manual_seed(SEED)
        self.slot, self.prefix = slot, prefix
        self.level, self.continuation = level, continuation
        self.point = None

    @torch.no_grad()
    def act_env(self, env, state):
        raw, order, lp, _ = self.model.act(state, self.rng, rank=True)
        action = raw.numpy().copy()
        t = env.task_step
        mode = self.prefix if t < self.slot else self.continuation
        if t == self.slot:
            logits = self.model.parameters_for(state)[0][3:]
            self.point = dict(obs_sha=digest([state.obs.tolist(),state.tasks.tolist(),list(state.ids)]),
                features=credit_features(state).tolist(), parent_logits=logits.tolist(),
                raw=raw.tolist(), parent_logp=float(lp), order=list(order),
                opening_kwh=float(env.bess_energy_kWh), rng_sha=digest(self.rng.get_state().tolist()))
            action[-1] = self.level
        elif mode == 'hold':
            action[-1] = 0
        elif mode == 'replenish':
            action[-1] = refill(state)
        return action, order, {}


def state_job(job):
    folder, cfg, dates, opening, offset, slot = job
    prefix = ('parent','hold')[SLOTS.index(slot)%2]
    start = opening['day_index']*48
    model = load_parent()
    records = []
    common_point = None
    with torch.no_grad(), forbid_online_optimization():
        for continuation in CONTINUATIONS:
            variants = {}
            for i, level in enumerate(ACTIONS):
                actor = Intervention(model, start+slot, prefix, level, continuation)
                name = f'branch_{offset}_{slot}_{continuation}_{i}'
                head, _, energy, queue = sequence(actor,cfg,None,dates[:4],folder,name,queue=opening)
                tail, _, _, _ = sequence(ResearchReference('fixed'),cfg,None,dates[4:6],folder,
                    name+'_tail',energy=energy,queue=queue)
                if actor.point is None:
                    raise ValueError('missing intervention')
                if common_point is None:
                    common_point = actor.point
                if common_point != actor.point:
                    raise ValueError('different pre-action observation, parent draw, order or RNG')
                variants[level] = head+tail
            base = variants[0.]
            for i, level in enumerate(ACTIONS):
                trajectory = variants[level]
                comparison = compare(base, trajectory)
                total = summarize(trajectory)
                first = trajectory[slot//48]['action_trace'][slot%48]
                records.append(dict(continuation=continuation,level=level,tag=f'branch_{offset}_{slot}_{continuation}_{i}',
                    comparison=comparison,score=-BILL_POINTS_PER_SGD*comparison['bill_delta']-CARBON_POINTS_PER_KG*comparison['carbon_delta'],
                    flows=flows(trajectory),wear_sgd=total['wear_sgd'],due=total['due'],on_time=total['on_time'],
                    charge_at_intervention=first['charge_kwh'],discharge_at_intervention=first['discharge_kwh']))
    return dict(offset=offset,slot=slot,prefix=prefix,point=common_point,records=records)


def collect(folder,cfg,dates,openings,offsets):
    jobs=[(folder,cfg,dates[o:o+6],openings[o],o,s) for o in offsets for s in SLOTS]
    rows=[]
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),
            initializer=torch.set_num_threads,initargs=(1,)) as pool:
        for row in pool.map(state_job,jobs):
            rows.append(row)
            atomic_json(folder/f"state_{row['offset']}_{row['slot']}.json",row)
            print('paired',row['offset'],row['slot'],flush=True)
    return rows


def aligned_targets(row):
    scores=np.array([r['score'] for r in row['records']]).reshape(len(CONTINUATIONS),len(ACTIONS))
    valid=np.array([r['comparison']['matched'] for r in row['records']]).reshape(scores.shape)
    expected=[(c,l) for c in CONTINUATIONS for l in ACTIONS]
    if [(r['continuation'],r['level']) for r in row['records']] != expected:
        raise ValueError('invalid continuation/action mapping')
    return scores.min(axis=0), valid.all(axis=0)


def run(folder):
    cfg,dates,openings,reg=setup(folder)
    bind=dict(protocol='r12-paired-continuations-v1',train=TRAIN,check=CHECK,slots=SLOTS,actions=ACTIONS,
              continuations=CONTINUATIONS,seed=SEED,parent=sha(PARENT/'round_3.pt'),openings=sha(folder/'openings.json'),
              source=sha(Path(__file__)),parent_registration=sha(PARENT/'registration.json'))
    atomic_json(folder/'registration.json',bind)
    cmd='python -m scripts.diagnose_storage_continuations --run '+folder.name
    common=dict(config=bind,seed=0,data_hash=MODEL_SHA,scenario_hash=reg['scenario_hash'],
                dependency_lock_hash=sha(ROOT/'uv.lock'),command=cmd)
    write_run(folder.name,report={},metrics=pd.DataFrame(),status='running',**common)
    rows=collect(folder,cfg,dates,openings,TRAIN)
    summary=[]
    for row in rows:
        q,valid=aligned_targets(row)
        summary.append(dict(offset=row['offset'],slot=row['slot'],targets=q.tolist(),valid=valid.tolist(),
            discharge_by_continuation=[v['score'] for v in row['records'] if v['level']==.5]))
    report=dict(summary=summary,sha256={p.name:sha(p) for p in sorted(folder.iterdir()) if p.suffix=='.gz' or p.name.startswith('state_')})
    write_run(folder.name,metrics=pd.DataFrame(summary),report=report,**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(args.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False)
        torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            atomic_json(folder/'failure.json',{'error':repr(exc)})
            raise
