"""Cross frozen task, ranking and battery outputs and decompose the historical storage decision."""
import argparse
import fcntl
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from runs.writer import run_path,write_run
from safe_rl_v2.continuation_storage_value import ContinuationStoragePolicy
from safe_rl_v2.joint_metered_credit import credit_features
from safe_rl_v2.tempered_battery_policy import TemperedBatteryPolicy
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare,traces
from scripts.diagnose_storage_continuations import Intervention,load_parent,aligned_targets
from scripts.diagnose_joint_actions import sha
from scripts.ranked_experiment import atomic_json,digest
from scripts.ranked_train_inputs import ROOT,MODEL_SHA
from scripts.train_continuation_storage import DIAG,settled
from scripts.train_grid_pv_control import sequence
from scripts.train_economic_repair import summarize

SOURCE=ROOT.parent/'r12-joint-million/runs/v54_r12_joint_1m_s0_20261115'
SHORT=ROOT.parent/'r12-value/runs/continuation_value_20261115'
MID='actor_step_750144'
FINAL='boundary'
SEEDS=tuple(range(200000,200008))
KEYS=('low_task_delta','high_task_delta','bill_delta','carbon_delta')


def load_model(tag):
    model=ContinuationStoragePolicy()
    ck=read_checkpoint(SOURCE/(tag+'.pt'))
    model.load_state_dict(ck['policy'])
    return model.eval()


class CrossedPolicy(ContinuationStoragePolicy):
    def __init__(self,flags):
        super().__init__()
        self.models=torch.nn.ModuleList([load_model(MID),load_model(FINAL)])
        self.flags=tuple(map(int,flags))

    def parameters_for(self,state):
        outputs=[m.parameters_for(state) for m in self.models]
        c,r,b=self.flags
        return torch.cat((outputs[c][0][:3],outputs[b][0][3:])),outputs[0][1],outputs[r][2]


def run_trajectory(policy,cfg,dates,opening,seed,out,tag):
    with torch.no_grad(),forbid_online_optimization():
        head,_,energy,q=sequence(policy,cfg,torch.Generator().manual_seed(seed),dates[:4],out,tag,queue=opening)
        tail,_,_,_=sequence(ResearchReference('fixed'),cfg,None,dates[4:6],out,tag+'_tail',energy=energy,queue=q)
    return head+tail


def worker(job):
    flags,seed,cfg,dates,out=job
    tag=f'cross_{flags}_{seed}'
    candidate=run_trajectory(CrossedPolicy(flags),cfg,dates,None,seed,out,tag)
    fixed=traces(SOURCE/'fixed.json.gz')+traces(SOURCE/'fixed_settlement.json.gz')
    if flags in ('000','111'):
        lab=(f'{MID}_seed{seed}' if flags=='000' else ('final' if seed==200000 else f'final_seed{seed}'))
        original=traces(SOURCE/(lab+'.json.gz'))
        for a,b in zip(candidate[:4],original,strict=True):
            assert digest(a['action_trace'])==digest(b['action_trace']) and digest(a['next_task_queue'])==digest(b['next_task_queue'])
    return dict(flags=flags,seed=seed,tag=tag,comparison=compare(fixed,candidate))


def marginal_effects(pairs):
    out={}
    for seed in SEEDS:
        values={p['flags']:p['comparison'] for p in pairs if p['seed']==seed}
        if not all(v['matched'] for v in values.values()):continue
        effects={axis:{k:0. for k in KEYS} for axis in ('compute','rank','battery')}
        for perm in itertools.permutations(range(3)):
            flags=list('000')
            for i in perm:
                prev=values[''.join(flags)]
                flags[i]='1'
                curr=values[''.join(flags)]
                for k in KEYS:effects[('compute','rank','battery')[i]][k]+=(curr[k]-prev[k])/6
        for k in KEYS:assert abs(sum(v[k] for v in effects.values())-(values['111'][k]-values['000'][k]))<1e-7
        out[seed]=effects
    return out


def probe_state(out):
    o,s=62,24
    row=json.loads((SHORT/f'state_{o}_{s}.json').read_text())
    queue=json.loads((DIAG/'openings.json').read_text())[str(o)]
    cfg=json.loads((SOURCE/'registration.json').read_text())
    class Capture(Intervention):
        state=None
        def act_env(self,env,state):
            if env.task_step==queue['day_index']*48+s:
                assert digest([state.obs.tolist(),state.tasks.tolist(),list(state.ids)])==row['point']['obs_sha']
                self.state=state
            return super().act_env(env,state)
    cap=Capture(load_parent(),10**10,'parent',0.,'parent')
    with torch.no_grad():
        sequence(cap,cfg['config'],None,cfg['train_origins'][o:o+4],out,'probe_prefix',queue=queue)
    assert cap.state is not None
    return cap.state,row


@torch.no_grad()
def probabilities(model,state):
    x=credit_features(state)
    parent=TemperedBatteryPolicy.parameters_for(model,state)[0][3:]
    combined,student=model.distributions(parent,x)
    pos=model.battery_support>0
    return dict(parent=float(parent.softmax(0)[pos].sum()),student=float(student[2]),
        combined=float(combined[pos].sum()),value=model.advantages(x).tolist())


def battery_diagnosis(folder):
    state,row=probe_state(folder)
    tags=('initialization','actor_step_100032','actor_step_250176','actor_step_500160',MID,FINAL)
    stages={tag:probabilities(load_model(tag),state) for tag in tags}
    cross={}
    for a,b in [('actor_step_500160',MID),(MID,FINAL),('initialization',FINAL)]:
        m,n=load_model(a),load_model(b)
        vals={}
        for i,j in itertools.product((0,1),repeat=2):
            hybrid=load_model(a)
            if i: hybrid.base.actor.load_state_dict(n.base.actor.state_dict())
            if j: hybrid.battery_adjustment.load_state_dict(n.battery_adjustment.state_dict())
            vals[str(i)+str(j)]=probabilities(hybrid,state)['parent']
        assert abs(vals['00']-stages[a]['parent'])<1e-9 and abs(vals['11']-stages[b]['parent'])<1e-9
        cross[a+'_'+b]=vals
    q,valid=aligned_targets(row)
    return dict(offset=62,slot=24,q=q.tolist(),valid=valid.tolist(),obs_sha=row['point']['obs_sha'],stages=stages,parents=cross)


def run(folder):
    proof=json.loads((ROOT/'docs/research/2026-11-15-r12-million-result.json').read_text())
    reg=json.loads((SOURCE/'registration.json').read_text())
    report=json.loads((SOURCE/'report.json').read_text())
    assert sha(SOURCE/'report.json')==proof['hashes']['training']
    assert sha(SOURCE.with_name(SOURCE.name+'_audit')/'report.json')==proof['hashes']['audit']
    for f,h in report['sha256'].items():
        if f.endswith('.pt'):assert sha(SOURCE/f)==h
    bind=dict(source=str(SOURCE),middle=sha(SOURCE/(MID+'.pt')),final=sha(SOURCE/'boundary.pt'),
        seeds=SEEDS,script=sha(Path(__file__)),scenario_hash=reg['scenario_hash'],train_only=True)
    atomic_json(folder/'registration.json',bind)
    common=dict(config=bind,seed=0,scenario_hash=reg['scenario_hash'],data_hash=MODEL_SHA,dependency_lock_hash=sha(ROOT/'uv.lock'),
                command='python -m scripts.diagnose_joint_reversal --run '+folder.name)
    write_run(folder.name,metrics=pd.DataFrame(),report={},status='running',**common)
    battery=battery_diagnosis(folder)
    atomic_json(folder/'battery.json',battery)
    flags=[''.join(x) for x in itertools.product('01',repeat=3)]
    jobs=[(f,s,reg['config'],reg['train_origins'][:6],folder) for f in flags for s in SEEDS]
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        pairs=list(pool.map(worker,jobs))
    effects=marginal_effects(pairs)
    write_run(folder.name,metrics=pd.DataFrame([dict(seed=p['seed'],flags=p['flags'],**p['comparison']) for p in pairs]),
        report=dict(battery=battery,pairs=pairs,effects=effects,sha256={p.name:sha(p) for p in folder.glob('*.gz')}),**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    if not str(ROOT).startswith('/srv/idc/training/'):raise RuntimeError('host only')
    folder=run_path(a.run,ROOT/'runs')
    with (ROOT.parent/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);folder.mkdir(exist_ok=False);torch.set_num_threads(1)
        try:run(folder)
        except Exception as exc:
            registration=json.loads((folder/'registration.json').read_text())
            write_run(folder.name,config=registration,metrics=pd.DataFrame(),report={'error':repr(exc)},status='failed',
                failure_classification=type(exc).__name__,command='scripts.diagnose_joint_reversal',data_hash=MODEL_SHA,
                scenario_hash=registration['scenario_hash'],dependency_lock_hash=sha(ROOT/'uv.lock'))
            raise
