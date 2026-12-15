"""Recompute paired R13 decisions, checkpoint isolation and six-day bills from sealed host files."""
import argparse
import itertools
import json
import math
from collections import Counter
from statistics import mean

import torch

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare,traces
from scripts.diagnose_joint_reversal import SOURCE, SEEDS, KEYS
from scripts.paired_storage_opportunities import DIRECTIONS,probabilities_by_class
from scripts.ranked_experiment import atomic_json
from scripts.train_continuation_storage import ROOT,settled,sha
from scripts.train_economic_repair import summarize
from scripts.train_paired_dispatch import TRAIN,CHECK,CHECK_SEEDS,ZERO_TASK,ZERO_BAT,make_model,choose,metrics


def read(p):
    return json.loads(p.read_text())


def summarize_pairs(pairs):
    fair=[p for p in pairs if p['matched']]
    return dict(matched=len(fair),total=len(pairs),mean={k:mean(x[k] for x in fair) for k in KEYS} if fair else None,
        both_lower=sum(x['bill_delta']<0 and x['carbon_delta']<0 for x in fair),
        shift=sum(x['low_task_delta']>0>x['high_task_delta'] for x in fair))


def band_flows(rows):
    out=Counter()
    for day in rows[:4]:
        ordered=sorted(day['action_trace'],key=lambda t:t['price_sgd_per_kwh'])
        for band,steps in [('low',ordered[:12]),('high',ordered[-12:])]:
            for step in steps:
                for name in ['charge_kwh','discharge_kwh','grid_kw','served_deferrable_work']:
                    key='grid_kwh' if name=='grid_kw' else name
                    out[band+'_'+key]+=step[name]*(.5 if name=='grid_kw' else 1)
                out[band+'_requested_full']+=step['raw'][0]==1
                out[band+'_requested_half']+=step['raw'][0]==.5
    return out


def segment_summary(rows):
    totals=summarize(rows)
    return dict(low=totals['bands']['low'],high=totals['bands']['high'],bill=totals['bill_plus_wear_sgd'],
        carbon=totals['carbon_kg'],total_work=totals['work'],closing_work=totals['closing_work'])


def segment_effects(samples,fixed):
    mid,final='000','111'
    values={f:{k:mean(v[k] for v in group) for k in fixed} for f,group in samples.items()}
    effects={component:{k:0. for k in fixed} for component in ('compute','rank','battery')}
    for perm in itertools.permutations(range(3)):
        f=list(mid)
        for i in perm:
            previous=values[''.join(f)];f[i]='1';current=values[''.join(f)]
            for k in fixed:effects[('compute','rank','battery')[i]][k]+=(current[k]-previous[k])/6
    return dict(fixed=fixed,mid=values[mid],final=values[final],effects=effects)


def diagnose(folder):
    r=read(folder/'report.json')
    assert read(folder/'manifest.json')['status']=='success'
    for name,h in r['sha256'].items():assert sha(folder/name)==h
    fixed=traces(SOURCE/'fixed.json.gz')+traces(SOURCE/'fixed_settlement.json.gz')
    bands={}
    segments={key:{} for key in ('policy4','settle2')}
    for p in r['pairs']:
        rows=settled(folder,p['tag'])
        assert compare(fixed,rows)==p['comparison'] and p['comparison']['matched']
        bands[(p['flags'],p['seed'])]=band_flows(rows)
        for name,part in [('policy4',rows[:4]),('settle2',rows[4:])]:
            segments[name].setdefault(p['flags'],[]).append(segment_summary(part))
    # Map only the battery output from middle to final, averaged over seed and task/ranking choices.
    diffs=[]
    for a,b,seed in itertools.product('01','01',SEEDS):
        x,y=bands[(a+b+'0',seed)],bands[(a+b+'1',seed)]
        diffs.append({k:y[k]-x[k] for k in x})
    endpoints={k:summarize_pairs([p['comparison'] for p in r['pairs'] if p['flags']==k]) for k in ('000','111')}
    return dict(report_sha=sha(folder/'report.json'),n=len(r['pairs']),battery=r['battery'],endpoints=endpoints,
        segments={k:segment_effects(segments[k],segment_summary(v)) for k,v in [('policy4',fixed[:4]),('settle2',fixed[4:])]},
        crossed_effects={axis:{k:mean(e[axis][k] for e in r['effects'].values()) for k in KEYS}
            for axis in ('compute','rank','battery')},battery_only_band_difference={k:mean(d[k] for d in diffs) for k in diffs[0]},
        endpoint_band_means={f:{k:mean(bands[f,s][k] for s in SEEDS) for k in bands[f,SEEDS[0]]} for f in ('000','111')})


def opportunities(folder):
    ops=[]
    for file in sorted(folder.glob('opportunity_*.json')):
        r=read(file);o=r['offset'];ref=settled(folder,f'oprefix_{o}');scores=[]
        for b in r['branches']:
            c=compare(ref,settled(folder,b['tag']))
            score=-BILL_POINTS_PER_SGD*c['bill_delta']-CARBON_POINTS_PER_KG*c['carbon_delta']
            assert c==b['comparison'] and score==b['score']
            scores.append(score)
        winners=[i for i,v in enumerate(scores) if max(scores)-v<=1e-6]
        best=DIRECTIONS[winners[0]] if len(winners)==1 and all(b['comparison']['matched'] for b in r['branches']) else None
        assert best==r['best']
        ops.append(r)
    return ops


def audit(folder,diagnostic):
    report=read(folder/'report.json');reg=read(folder/'registration.json')
    assert read(folder/'manifest.json')['status']=='success' and sha(SOURCE/'boundary.pt')==reg['parent']
    for f,h in reg['sources'].items():assert sha(ROOT/f)==h
    for f,h in report['sha256'].items():assert sha(folder/f)==h
    ops=opportunities(folder)
    inds=set(itertools.product(CHECK,CHECK_SEEDS))
    train_ops=[o for o in ops if o['offset'] in TRAIN]
    check_ops=[o for o in ops if o['offset'] in CHECK]
    assert len(train_ops)+len(check_ops)==len(ops) and train_ops and check_ops
    fixed_cache={};verified={}
    def checked(entry):
        o,s,tag=entry['offset'],entry['seed'],entry['tag']
        if tag not in verified:
            if (o,s) not in fixed_cache:fixed_cache[o,s]=settled(folder,f'fixed_{o}_{s}')
            rows=settled(folder,tag)
            c=compare(fixed_cache[o,s],rows)
            assert c==entry['comparison']
            verified[tag]=c
        return verified[tag]
    parent=read_checkpoint(SOURCE/'boundary.pt')['policy']
    for stage in ('task','battery'):
        for step,h in enumerate(report[stage],1):
            for e in h['entries']:
                assert {v['offset'] for v in e['rows']}==set(TRAIN)
                for v in e['rows']:checked(v)
                assert metrics(e['rows'])==e['metrics']
            assert choose(h['entries'],stage,h['entries'][0]['metrics'])==h['chosen']
            ck=read_checkpoint(folder/f'{stage}_{step}.pt')
            assert ck['binding']==sha(folder/'registration.json') and ck['full_batch'] and ck['round']==step
            assert all(torch.equal(ck['policy'][k],v) for k,v in parent.items())
            assert ck['policy']['task_fit'].tolist()==ck['task'] or tuple(ck['policy']['task_fit'].tolist())==tuple(ck['task'])
            assert tuple(ck['policy']['storage_fit'].tolist())==tuple(ck['battery'])
            assert tuple(h['entries'][h['chosen']]['params'])==tuple(ck['task' if stage=='task' else 'battery'])
    stages=[]
    for h in report['history']:
        label=h['label']
        model=make_model(ZERO_TASK,ZERO_BAT)
        if label!='initial':
            ck=read_checkpoint(folder/f'{label[:-1]}_{label[-1]}.pt')
            model.load_state_dict(ck['policy'])
        assert tuple(model.task_fit.tolist())==tuple(h['task']) and tuple(model.storage_fit.tolist())==tuple(h['battery'])
        p=probabilities_by_class(model,check_ops)
        for k in p:
            assert p[k]['n']==h['opportunities'][k]['n']
            if p[k]['n']:assert math.isclose(p[k]['mean'],h['opportunities'][k]['mean'],abs_tol=1e-12)
        rows=h['closed'];assert {(v['offset'],v['seed']) for v in rows}==inds
        details=[]
        for v in rows:
            c=checked(v);o,s=v['offset'],v['seed']
            real=settled(folder,v['tag']); t=summarize(real); ref=summarize(fixed_cache[o,s])
            parent_c=compare(settled(folder,f'initial_{o}_{s}'),real)
            assert parent_c==v['vs_parent'] and t['due']==v['due'] and t['on_time']==v['on_time']
            if label.startswith('battery'):
                assert compare(settled(folder,f'task2_{o}_{s}'),real)==v['vs_task']
            details.append(dict(offset=o,seed=s,vs_fixed=c,vs_parent=parent_c,bill=t['bill_plus_wear_sgd'],carbon=t['carbon_kg'],
                fixed_bill=ref['bill_plus_wear_sgd'],fixed_carbon=ref['carbon_kg'],due=t['due'],on_time=t['on_time'],
                closing_kwh=t['closing_kwh'],band_flows=band_flows(real),battery=v['flows']))
        stages.append(dict(label=label,task=h['task'],battery=h['battery'],data=details,
            directions=p,historical_discharge=h['historical_discharge'],fixed=summarize_pairs([v['vs_fixed'] for v in details]),
            parent=summarize_pairs([v['vs_parent'] for v in details]),
            vs_task=summarize_pairs([v['vs_task'] for v in rows]) if label.startswith('battery') else None))
    return dict(protocol=reg,diagnostic=diagnose(diagnostic),training_manifest=read(folder/'manifest.json'),
        training_report_sha=sha(folder/'report.json'),checksums={k:v for k,v in report['sha256'].items() if k.endswith('.pt')},
        artifacts_checked=len(report['sha256']),policies_rechecked=len(verified),stages=stages,
        selection={s:[{k:v for k,v in h['entries'][h['chosen']].items() if k!='rows'} for h in report[s]] for s in ('task','battery')},
        opportunities=[dict(offset=r['offset'],slot=r['point']['slot'],fingerprint=r['point']['fingerprint'],group=r['point']['group'],best=r['best'],
            all_matched=all(b['comparison']['matched'] for b in r['branches']),scores=[b['score'] for b in r['branches']]) for r in ops])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--diagnostic',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args()
    from pathlib import Path
    torch.set_num_threads(1)
    out=Path(args.out)
    if out.exists():raise FileExistsError(out)
    atomic_json(out,audit(Path(args.source),Path(args.diagnostic)))
