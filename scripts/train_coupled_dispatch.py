"""Learn both components from matched action matrices and calibrate on closed training trajectories."""
import argparse
import itertools
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import pandas as pd
import torch
import torch.nn.functional as F
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.coupled_dispatch_policy import CoupledDispatchPolicy,joint_features
from scripts.audit_conservative_joint_credit import flows
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare
from scripts.audit_paired_dispatch import segment_summary,summarize_pairs
from scripts.diagnose_joint_reversal import SOURCE,run_trajectory
from scripts.measure_coupled_dispatch import FIT,CHECK,SEED,PARENT,guarded,parent
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json
from scripts.train_continuation_storage import ROOT,MODEL_SHA,settled,sha,write_run
from scripts.train_deficit_storage import renewable_spill
from scripts.train_economic_repair import summarize
from scripts.train_green_dispatch import state_of

FIT_RUN=ROOT.parent/'r14-matrices/runs/r14_fit_matrix_20261115'
EXEC_SEEDS=(200001,200002)
TRAIN_SEEDS=(0,1)
NAMES=('charge','hold','discharge')


def read(path):
    return json.loads(path.read_text())


def matrices(source):
    r=read(source/'report.json')
    if read(source/'manifest.json')['status']!='success':raise ValueError('incomplete intervention run')
    assert sha(source/'openings.json')==r['openings']
    files=sorted(source.glob('matrix_*.json'))
    assert len(files)==r['matrices']
    for f in files:assert sha(f)==r['sha256'][f.name]
    return [read(f) for f in files]


def model_for(checkpoint=None):
    old=parent()
    model=CoupledDispatchPolicy(len(old.labels))
    missing,extra=model.load_state_dict(old.state_dict(),strict=False)
    assert not extra and set(missing)=={'battery_mass','task_mass','hold_bias','factorized',
        'battery_head.weight','battery_head.bias','task_head.weight','task_head.bias'}
    if checkpoint is not None:model.load_state_dict(read_checkpoint(checkpoint)['policy'])
    return model.eval()


def winner(scores):
    best=max(scores)
    tied=[i for i,s in enumerate(scores) if best-s<=1e-6]
    return tied[0] if len(tied)==1 else None


def examples(groups):
    bx=[];by=[];tasks=[];qvals=[]
    for g in groups:
        if g['mode']!='issued':continue
        x=joint_features(state_of(g['point']))
        for c,row in enumerate(g['rows']):
            if not all(cell['comparison']['matched'] for cell in row):continue
            label=winner([cell['score'] for cell in row])
            if label is not None:bx.append(x[c]);by.append(label)
        if all(cell['joint']['matched'] for row in g['rows'] for cell in row):
            tasks.append(x)
            qvals.append([[cell['joint_score'] for cell in row] for row in g['rows']])
    if len(set(by))!=3 or not tasks:raise ValueError('missing matched conditioning classes or joint matrices')
    return torch.stack(bx),torch.tensor(by),torch.stack(tasks),torch.tensor(qvals,dtype=torch.float64)


def update(model,optimizer,rng,data):
    bx,by,tx,q=data
    counts=by.bincount(minlength=3).double()
    weights=(counts.mean()/counts).sqrt()
    for indices in torch.randperm(len(by),generator=rng).split(24):
        logits=model.battery_head(bx[indices])+model.student_prior.log()
        loss=F.cross_entropy(logits,by[indices],weight=weights)
        with torch.no_grad():
            battery=(model.battery_head(tx)+model.student_prior.log()).softmax(-1)
            returns=(battery*q).sum(-1)
            target=(returns/.015).softmax(-1)
        task=-(target*model.task_head(tx).squeeze(-1).log_softmax(-1)).sum(-1).mean()
        decay=.015*(model.battery_head.weight.square().sum()+model.task_head.weight.square().sum())
        optimizer.zero_grad();(loss+task+decay).backward();optimizer.step()


def configure(model,bmass,tmass,bias,independent=False):
    model.battery_mass.fill_(bmass);model.task_mass.fill_(tmass)
    model.hold_bias.fill_(bias);model.factorized.fill_(independent)
    return model


@torch.no_grad()
def behavior(model,groups,mode='issued'):
    choices=[[] for _ in NAMES];regrets=[];coupled=[];spreads=[];task_regret=[]
    task_success=[];opposites=0;full=0
    for g in groups:
        if g['mode']!=mode:continue
        state=state_of(g['point']);logits=model.parameters_for(state)[0]
        pc=logits[:3].softmax(0)
        cond=logits[3:].reshape(3,13).softmax(1) if len(logits)==42 else logits[3:].softmax(0).expand(3,13)
        # Absolute probability across the thirteen raw actions. Expected score below
        # is conditional on the three tested levels; other levels have no measured label.
        thirds=torch.stack([cond[:,model.battery_support<0].sum(1),cond[:,model.battery_support==0].sum(1),
                            cond[:,model.battery_support>0].sum(1)],1)
        tested=cond[:,[2,6,10]];tested=tested/tested.sum(1,keepdim=True)
        winners=[]
        for ci,row in enumerate(g['rows']):
            if not all(b['comparison']['matched'] for b in row):continue
            scores=[b['score'] for b in row];w=winner(scores)
            if w is None:continue
            winners.append(w);choices[w].append(float(thirds[ci,w]))
            regrets.append(max(scores)-float(tested[ci]@tested.new_tensor(scores)))
        if all(cell['joint']['matched'] for row in g['rows'] for cell in row):
            full+=1
            if len(set(winners))>1:opposites+=1
            q=cond.new_tensor([[b['joint_score'] for b in row] for row in g['rows']])
            spreads.append(float((q[:,2]-q[:,1]).max()-(q[:,2]-q[:,1]).min()))
            coupled.append(float(q.max()-(pc[:,None]*tested*q).sum()))
            expected=(tested*q).sum(1)
            task_regret.append(float(expected.max()-pc@expected))
            w=winner(expected.tolist())
            if w is not None:task_success.append(float(pc[w]))
    def avg(v):return mean(v) if v else None
    return dict(directions={n:dict(n=len(v),mean=avg(v)) for n,v in zip(NAMES,choices,strict=True)},
        storage_regret=avg(regrets),joint_regret=avg(coupled),compute_regret=avg(task_regret),best_compute_probability=avg(task_success),
        complete_matrices=full,different_winners=opposites,mean_discharge_interaction=avg(spreads))


def rollout(job):
    folder,config,dates,queue,o,s,tag,ck,params=job
    policy=ResearchReference('fixed') if ck=='fixed' else (parent() if ck=='parent' else configure(model_for(ck),*params))
    tag=f'{tag}_{o}_{s}'
    real=run_trajectory(policy,config,dates,queue,s,folder,tag)
    ref=real if ck=='fixed' else settled(folder,f'fixed_{o}_{s}')
    prior=real if ck in ('fixed','parent') else settled(folder,f'parent_{o}_{s}')
    result=summarize(real);fixed=summarize(ref)
    base4,m4=segment_summary(ref[:4]),segment_summary(real[:4])
    return dict(offset=o,seed=s,tag=tag,fixed=compare(ref,real),parent=compare(prior,real),due=result['due'],on_time=result['on_time'],
        first4={k:m4[k]-v for k,v in base4.items()},flows=flows(real),spill=renewable_spill(real),inventory=result['closing_kwh'],
        bill=result['bill_plus_wear_sgd'],carbon=result['carbon_kg'],fixed_bill=fixed['bill_plus_wear_sgd'],fixed_carbon=fixed['carbon_kg'])


def batch(pool,folder,source,indices,tag,ck=None,params=()):
    reg=read(SOURCE/'registration.json');queues=read(source/'openings.json')
    jobs=[(folder,reg['config'],reg['train_origins'][o:o+6],queues[str(o)],o,s,tag,ck,params) for o,s in indices]
    return list(pool.map(rollout,jobs))


def brief(rows):
    valid=[v for v in rows if v['fixed']['matched'] and v['parent']['matched']]
    def avg(k):return mean(v['first4'][k] for v in valid) if valid else None
    return dict(fixed=summarize_pairs([v['fixed'] for v in rows]),parent=summarize_pairs([v['parent'] for v in rows]),
        common=len(valid),misses=sum(v['due']-v['on_time'] for v in rows),
        low=avg('low'),high=avg('high'),shift=sum(v['first4']['low']>0>v['first4']['high'] for v in valid))


def select(entries):
    def key(e):
        m=e['summary'];cost=m['fixed']['mean'];dirs=[v['mean'] for v in e['behavior']['directions'].values()]
        eligible=m['common']>=6 and m['misses']==0
        direction=all(v is not None and v>=1/3 for v in dirs)
        shifts=bool(m['common'] and m['low']>0>m['high'])
        dual=bool(cost and cost['bill_delta']<=0 and cost['carbon_delta']<=0)
        return (not eligible,not direction,not shifts,not dual,-m['common'],
                cost['bill_delta']/12+cost['carbon_delta']/34 if cost else float('inf'))
    return min(range(len(entries)),key=lambda i:key(entries[i]))


def pool_for_run():
    return ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn'),initializer=torch.set_num_threads,initargs=(1,))


def train(folder):
    groups=matrices(FIT_RUN);data=examples(groups)
    files=['safe_rl_v2/coupled_dispatch_policy.py','scripts/measure_coupled_dispatch.py','scripts/train_coupled_dispatch.py']
    bind=dict(protocol='r14-coupled-policy-v1',fit=FIT,check=CHECK,fit_seeds=TRAIN_SEEDS,exec_seeds=EXEC_SEEDS,
        parent=sha(PARENT/'storage.pt'),fit_report=sha(FIT_RUN/'report.json'),sources={f:sha(ROOT/f) for f in files},
        scenario=read(FIT_RUN/'registration.json')['scenario'],epochs=[0,16,64])
    atomic_json(folder/'registration.json',bind)
    common=dict(config=bind,data_hash=MODEL_SHA,scenario_hash=bind['scenario'],dependency_lock_hash=sha(ROOT/'uv.lock'),
        command='python -m scripts.train_coupled_dispatch --run '+folder.name)
    write_run(folder.name,metrics=pd.DataFrame(),report={},status='running',**common)
    history={}
    with pool_for_run() as pool:
        ids=[(o,SEED) for o in FIT];batch(pool,folder,FIT_RUN,ids,'fixed','fixed');batch(pool,folder,FIT_RUN,ids,'parent','parent')
        for seed in TRAIN_SEEDS:
            rng=torch.Generator().manual_seed(seed);model=model_for()
            opt=torch.optim.Adam(list(model.battery_head.parameters())+list(model.task_head.parameters()),lr=.025)
            for epoch in range(65):
                if epoch:update(model,opt,rng,data)
                if epoch in (0,16,64):
                    configure(model,.99,.35,0.)
                    save_checkpoint(folder/f'fit_{seed}_{epoch}.pt',dict(schema=bind['protocol'],binding=sha(folder/'registration.json'),
                        epoch=epoch,seed=seed,policy=model.state_dict(),optimizer=opt.state_dict(),shuffle_rng=rng.get_state(),
                        torch_rng=torch.get_rng_state(),complete=True))
            ck=folder/f'fit_{seed}_64.pt';entries=[]
            for i,(bias,task_mass) in enumerate(itertools.product((0.,1.5,3.5),(.15,.45))):
                params=(.99,task_mass,bias,False)
                rows=batch(pool,folder,FIT_RUN,ids,f'fit_{seed}_choice{i}',ck,params)
                entries.append(dict(params=params,rows=rows,summary=brief(rows),behavior=behavior(configure(model,*params),groups)))
            pick=select(entries);params=entries[pick]['params']
            end=read_checkpoint(ck);end.update(policy=configure(model,*params).state_dict(),calibration=params,selected=pick)
            save_checkpoint(folder/f'final_{seed}.pt',end)
            history[str(seed)]=dict(index=pick,entries=entries)
            atomic_json(folder/'fit_progress.json',history)
            print('fit',seed,pick,entries[pick]['summary'],entries[pick]['behavior']['directions'],flush=True)
    report=dict(seeds=history,examples=dict(storage=dict(Counter(data[1].tolist())),task=len(data[2])),
        sha256={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.pt','.gz')})
    write_run(folder.name,report=report,metrics=pd.DataFrame([dict(seed=s,selected=h['index']) for s,h in history.items()]),**common)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    guarded(a.run,train)
