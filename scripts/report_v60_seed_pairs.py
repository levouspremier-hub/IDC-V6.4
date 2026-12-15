"""Compare a fresh v6.0 seed against R6 and both rules on the registered train-only replays."""
import argparse
from pathlib import Path

import pandas as pd

from runs.writer import write_run
from scripts.audit_grid_pv_training import sha, traces
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
import numpy as np
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.storage_wait_study import meters as battery_meters, steps
from scripts.train_economic_repair import summarize
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.report_storage_wait_million import read
from scripts.storage_wait_study import parallel


RELEASE = read(ROOT/'configs/experiments/v6.0-R6.json')
BACKUP = Path(RELEASE['host_backup'])


def policy(arm):
    if arm != 'R6':
        return ResearchReference(arm)
    assert sha(BACKUP/'R6.pt') == RELEASE['copies']['R6.pt']['sha256']
    assert sha(BACKUP/'registration.json') == RELEASE['copies']['registration.json']['sha256']
    checkpoint = read_checkpoint(BACKUP/'R6.pt')
    assert checkpoint['binding'] == digest(read(BACKUP/'registration.json'))
    model = ServiceStorageWaitPolicy()
    model.load_state_dict(checkpoint['policy'])
    return model.eval()


def read_days(folder, tag):
    return traces(folder/(tag+'.json.gz')) + traces(folder/(tag+'_tail.json.gz'))


def energy(days):
    readings4 = readings(days[:4])
    high = readings4['price'] >= .188
    deficit = np.maximum(readings4['site']-readings4['pv'], 0.)
    discharge = np.array([step['discharge_kwh'] for step in steps(days)])
    summary = summarize(days)
    return dict(**battery_meters(days), deficit=float(deficit[high].sum()),
                discharge=float(np.minimum(deficit, discharge)[high].sum()),
                direct=float(np.minimum(readings4['pv'], readings4['site']).sum()),
                bill=summary['cost_sgd'], wear_bill=summary['bill_plus_wear_sgd'],
                carbon=summary['carbon_kg'])


def replay(job):
    folder, review, source, reg, case, hashes = job
    off, seed = case['offset'], case['seed']
    tag = f'{off}_{seed}'
    for name, expected in hashes.items():
        assert sha(review/name) == expected
    fixed = read_days(review, tag + '_fixed')
    final = read_days(review, tag + '_boundary')
    band = bands(fixed)
    batch, index = divmod(off-1, 4)
    queue = traces(source/f'batch_{batch+1:03}.json.gz')[index]['next_task_queue']
    assert digest(queue) == case['queue_hash']
    result = dict(offset=off, seed=seed, energy=energy(final), comparisons={})
    for arm in ('fixed', 'joint_rule', 'R6'):
        ref = fixed
        if arm != 'fixed':
            with record_jobs():
                ref = run_trajectory(policy(arm), reg['config'], case['dates'], queue,
                                     seed, folder, tag + '_' + arm)
        delta = relative(ref, final, band)
        result['comparisons'][arm] = dict(matched=delta['matched'], shift=delta['shift'],
            net=delta['same_jobs_high_to_low']-delta['same_jobs_low_to_high'], energy=energy(ref))
    return result


def study(folder, review):
    report = read(review/'report.json')
    assert read(review/'manifest.json')['status'] == 'success'
    source = Path(report['registration']['source'])
    reg = read(source/'registration.json')
    spec = dict(review=review.name, review_hash=sha(review/'report.json'), source=source.name,
                script_hash=sha(Path(__file__)), split='train', service_executor=reg['config'])
    atomic_json(folder/'registration.json', spec)
    jobs = []
    for c in report['cases']:
        names = [f"{c['offset']}_{c['seed']}_{arm}{tail}.json.gz"
                 for arm in ('fixed', 'boundary') for tail in ('', '_tail')]
        hashes = {n: report['trajectories'][n] for n in names}
        jobs.append((folder, review, source, reg, c, hashes))
    cases = parallel(replay, jobs)
    metrics = pd.DataFrame([dict(offset=c['offset'], seed=c['seed'], **c['energy']) for c in cases])
    write_run(folder.name, config=spec, metrics=metrics, report=dict(cases=cases, registration=spec),
              seed=reg['seed'], command=f'python -m scripts.report_v60_seed_pairs --review {review.name} --run {folder.name}',
              data_hash=MODEL_SHA, scenario_hash=reg['scenario_hash'], dependency_lock_hash=sha(ROOT/'uv.lock'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--review', required=True)
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    guarded(args.run, study, ROOT/'runs'/args.review)
