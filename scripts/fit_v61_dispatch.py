"""Fit V6.1 task timing on the current run's train trajectories."""
import json
from copy import deepcopy

import torch

from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.task_service_margin import ServiceMarginTaskPolicy
from scripts import r6_task_windows as study
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.r6_task_service_margin import SERVICE_MARGIN
from scripts.ranked_experiment import atomic_json, replay_calendar
from scripts.ranked_train_inputs import ROOT, load_input

PROFILE = json.loads((ROOT / 'configs/experiments/V6.1.json').read_text())
PROTOCOL = PROFILE['protocol']


def new_policy(origins):
    policy = ServiceMarginTaskPolicy()
    policy.tariff_days = study.build_tariff_library(origins)
    return policy


def fit_window(job):
    policy, cfg, start, dates, folder = job
    # Each worker owns its policy, queue, sampling stream and output names.
    def rollout(model, arm, seed):
        return run_trajectory(model, cfg, dates, None, seed, folder, f'{start}_{arm}_{seed}')

    rows = []
    with replay_calendar('train', dates, load_input), record_jobs():
        fixed = rollout(ResearchReference('fixed'), 'fixed', study.SEEDS[0])
        strong = rollout(ResearchReference('joint_rule'), 'joint_rule', study.SEEDS[0])
        band = bands(fixed)
        for arm, choice in enumerate((None, *study.CHOICES)):
            model = deepcopy(policy)
            if choice is not None:
                model.margin_fit.copy_(model.margin_fit.new_tensor(SERVICE_MARGIN))
                model.dispatch_fit.copy_(model.dispatch_fit.new_tensor(choice))
            for seed in study.SEEDS:
                try:
                    days = rollout(model, arm, seed)
                except ValueError as exc:
                    if choice is None or str(exc) not in ('incomplete R4 trajectory', 'R4 periodic physical SOC closure failed'):
                        raise
                    rows.append(dict(arm=arm, start=start, seed=seed, error=str(exc)))
                    continue
                shift = relative(strong, days, band)
                rows.append(dict(arm=arm, start=start, seed=seed, energy=study.energy(days),
                    joint_rule=dict(match=shift['matched'], low=shift['shift']['low'], high=shift['shift']['high'],
                                    net=shift['same_jobs_high_to_low']-shift['same_jobs_low_to_high'])))
    return rows


def fit(policy, cfg, origins, folder, pool):
    folder.mkdir()
    jobs = [(policy, cfg, start, origins[start:start+6], folder) for start in study.TRAIN]
    groups = map(fit_window, jobs) if pool is None else pool.map(fit_window, jobs)
    rows = [row for group in groups for row in group]
    scores, index = select(rows)
    choice = study.CHOICES[index]
    policy.dispatch_fit.copy_(policy.dispatch_fit.new_tensor(choice))
    policy.margin_fit.copy_(policy.margin_fit.new_tensor(SERVICE_MARGIN))
    receipt = dict(split='train', starts=study.TRAIN, seeds=study.SEEDS, choices=study.CHOICES,
                   service_margin=SERVICE_MARGIN, winner=index, selected=choice, scores=scores)
    atomic_json(folder/'rows.json', rows)
    atomic_json(folder/'selection.json', receipt)
    return receipt

def select(rows):
    prior = [row for row in rows if row['arm'] == 0]
    expected = {(date, seed) for date in study.TRAIN for seed in study.SEEDS}
    scores = []
    for arm in range(1, len(study.CHOICES)+1):
        trials = [r for r in rows if r['arm']==arm]
        if {(r['start'], r['seed']) for r in trials} != expected or len(trials)!=len(expected):
            raise ValueError('incomplete task calibration')
        scores.append(None if any('error' in r for r in trials) else study.assess(trials, prior, study.SEEDS))

    def ranking(i):
        score = scores[i]
        lcb = score['net_lcb']
        return (score['guard'], score['count']>=3, score['rate'], lcb if lcb is not None else -1e10)

    eligible = [i for i, score in enumerate(scores) if score is not None]
    if not eligible:
        raise ValueError('no task calibration candidate completed every window')
    return scores, max(eligible, key=ranking)
