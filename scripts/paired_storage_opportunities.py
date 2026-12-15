"""Identify storage opportunities from matched six-day meters at causally selected states."""
import torch
from statistics import mean

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from safe_rl_v2.paired_dispatch_policy import price_context
from safe_rl_v2.ranked_policy import State
from scripts.audit_grid_pv_training import compare
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.ranked_experiment import atomic_json, digest
from scripts.train_continuation_storage import settled

DIRECTIONS = ('charge','hold','discharge')
LEVELS = (-.5,0.,.5)


def price_opportunity(state):
    price, window = price_context(state)
    if len(window)<4:
        return None
    ahead=window[1:]
    buy=float(ahead.max()*.95**2-price-.02*(1+.95**2))
    sell=float(price-ahead.min()/.95**2-.02*(1+1/.95**2))
    group='flat' if max(buy,sell)<=0 else ('buy' if buy>=sell else 'sell')
    return group, 1+int(ahead.argmax()), 1+int(ahead.argmin())


def recovery_level(energy, target):
    debt=energy-target
    limit=abs(debt)*.95/10 if debt>0 else abs(debt)/(.95*10)
    magnitude=max(i for i in (0.,1/32,1/16,1/8,.25,.5,1.) if i<=limit+1e-8)
    return magnitude if debt>0 else -magnitude


class OpportunityActor:
    def __init__(self,model,seed,start,point=None,level=0.):
        self.model=model
        self.rng=torch.Generator().manual_seed(seed)
        self.start=start
        self.point=point
        self.level=level
        self.collected={}
        self.verified=False

    @torch.no_grad()
    def act_env(self,env,state):
        raw,order,_,_=self.model.act(state,self.rng,rank=True)
        action=raw.numpy().copy()
        action[-1]=0.
        slot=env.task_step-self.start
        if self.point is None:
            candidate=price_opportunity(state) if slot<96 else None
            if candidate:
                group,buy_exit,sell_exit=candidate
                key=(slot//48,group)
                if key not in self.collected:
                    serialized=[state.obs.tolist(),state.tasks.tolist(),list(state.ids)]
                    self.collected[key]=dict(slot=slot,group=group,state=serialized,
                        fingerprint=digest([serialized,raw.tolist(),list(order),self.rng.get_state().tolist()]),
                        inventory=float(env.bess_energy_kWh),buy_exit=slot+buy_exit,sell_exit=slot+sell_exit)
        else:
            point=self.point
            if slot==point['slot']:
                serialized=[state.obs.tolist(),state.tasks.tolist(),list(state.ids)]
                assert digest([serialized,raw.tolist(),list(order),self.rng.get_state().tolist()])==point['fingerprint']
                self.verified=True
                action[-1]=self.level
            exit_slot=point['buy_exit'] if self.level<0 else point['sell_exit']
            if exit_slot<=slot<exit_slot+3:
                action[-1]=recovery_level(float(env.bess_energy_kWh),point['inventory'])
        return action,order,{}


def prefix(job):
    from scripts.train_paired_dispatch import make_model, ZERO_BAT, TRAIN_SEED
    folder,cfg,dates,queue,o,task=job
    actor=OpportunityActor(make_model(task,ZERO_BAT),TRAIN_SEED,queue['day_index']*48)
    run_trajectory(actor,cfg,dates,queue,TRAIN_SEED,folder,f'oprefix_{o}')
    return list(actor.collected.values())


def intervene(job):
    from scripts.train_paired_dispatch import make_model, ZERO_BAT, TRAIN_SEED
    folder,cfg,dates,queue,o,task,point=job
    slot=point['slot']
    ref=settled(folder,f'oprefix_{o}')
    model=make_model(task,ZERO_BAT)
    branches=[]
    for level in LEVELS:
        tag=f'oprefix_{o}'
        rows=ref
        if level:
            actor=OpportunityActor(model,TRAIN_SEED,queue['day_index']*48,point,level)
            tag=f'opp_{o}_{slot}_{DIRECTIONS[LEVELS.index(level)]}'
            rows=run_trajectory(actor,cfg,dates,queue,TRAIN_SEED,folder,tag)
            assert actor.verified
        delta=compare(ref,rows)
        score=-BILL_POINTS_PER_SGD*delta['bill_delta']-CARBON_POINTS_PER_KG*delta['carbon_delta']
        meter=rows[slot//48]['action_trace'][slot%48]
        branches.append(dict(level=level,tag=tag,score=score,comparison=delta,charge=meter['charge_kwh'],discharge=meter['discharge_kwh']))
    scores=[b['score'] for b in branches]
    peaks=[i for i,v in enumerate(scores) if max(scores)-v<=1e-6]
    best=DIRECTIONS[peaks[0]] if len(peaks)==1 and all(r['comparison']['matched'] for r in branches) else None
    return dict(offset=o,point=point,branches=branches,best=best)


def collect(pool,folder,reg,queues,offsets,task):
    jobs=[(folder,reg['config'],reg['train_origins'][o:o+6],queues[o],o,task) for o in offsets]
    groups=list(pool.map(prefix,jobs))
    measurements=list(pool.map(intervene,[(*job,p) for job,points in zip(jobs,groups,strict=True) for p in points]))
    for r in measurements:
        atomic_json(folder/f"opportunity_{r['offset']}_{r['point']['slot']}.json",r)
    print('metered opportunities',offsets,{d:sum(r['best']==d for r in measurements) for d in (*DIRECTIONS,None)},flush=True)
    return measurements


@torch.no_grad()
def probabilities_by_class(model,rows):
    groups={d:[] for d in DIRECTIONS}
    for r in rows:
        if r['best'] is None:
            continue
        obs,tasks,ids=r['point']['state']
        s=State(torch.tensor(obs),torch.tensor(tasks).reshape(-1,10),tuple(ids))
        p=model.parameters_for(s)[0][3:].softmax(0)
        masks=(model.battery_support<0,model.battery_support==0,model.battery_support>0)
        groups[r['best']].append(float(p[masks[DIRECTIONS.index(r['best'])]].sum()))
    return {d:dict(n=len(x),mean=mean(x) if x else None) for d,x in groups.items()}
