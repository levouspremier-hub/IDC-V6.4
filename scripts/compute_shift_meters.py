"""Four-day work by task and fixed-reference energy band; common two-day settlement."""
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from evaluation.solar_accounting import readings
from safe_rl_v2.ranked_policy import completion_slack
from scripts.ranked_experiment import Episode
from scripts.train_economic_repair import summarize
from scripts.audit_grid_pv_training import compare


@contextmanager
def record_jobs():
    original = Episode.step
    def instrument(env, action):
        jobs = {str(t.task_id): (t.response_mode, completion_slack(t, env.task_step),
                                t.latest_finish_time-env.task_step) for t in env.candidates()}
        result = original(env, action)
        step = env.trace[-1]
        flexible = {k:v for k,v in step['served'].items() if jobs[k][0] == 'deferrable'}
        step['deferrable_by_id'] = flexible
        step['last_start_work'] = sum(v for k,v in flexible.items() if jobs[k][1] < 1.-1e-7)
        step['final_slot_work'] = sum(v for k,v in flexible.items() if jobs[k][2] == 1)
        assert abs(sum(flexible.values())-step['served_deferrable_work']) < 1e-6
        return result
    with patch.object(Episode, 'step', instrument):
        yield


def bands(reference):
    meters = readings(reference[:4])
    price = meters['price'].reshape(-1, 48)
    order = np.argsort(price, axis=1, kind='stable')
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, order[:, -12:], True, axis=1)
    return ['solar' if spare>1e-7 else 'low' if cheap else 'high' if costly else 'other'
            for spare,cheap,costly in zip(meters['spare'], meters['low'], high.ravel(), strict=True)]


def meters(days, band):
    m = readings(days[:4])
    by_id = {k:Counter() for k in ('solar','low','high','other')}
    levels = {k:Counter() for k in by_id}
    last = Counter()
    final_slot = Counter()
    for b, t in zip(band, (t for day in days[:4] for t in day['action_trace']), strict=True):
        by_id[b].update(t['deferrable_by_id'])
        levels[b][str(t['raw'][0])] += 1
        last[b] += t['last_start_work']
        final_slot[b] += t['final_slot_work']
    result = summarize(days)
    return dict(work={k:sum(v.values()) for k,v in by_id.items()}, jobs=by_id, levels=levels,
                last_start=last, final_slot=final_slot, due=result['due'], missed=result['due']-result['on_time'],
                solar_direct=float(np.minimum(m['site'], m['pv']).sum()), solar_storage=float(m['solar_charge'].sum()),
                spill=float(m['spill'].sum()), costly_grid_charge=float(m['grid_charge'][m['price']>=.188].sum()),
                bill=result['bill_plus_wear_sgd'], carbon=result['carbon_kg'])


def relative(before, after, band):
    left, right = meters(before, band), meters(after, band)
    delta = {b:right['work'][b]-left['work'][b] for b in left['work']}
    ids = set().union(*(set(w) for m in (left,right) for w in m['jobs'].values()))
    moved = reverse = 0.
    for job in ids:
        low, high = (right['jobs'][b][job]-left['jobs'][b][job] for b in ('low','high'))
        moved += max(0., min(low, -high))
        reverse += max(0., min(-low, high))
    stats = compare(before, after)
    stats.update(shift=delta, same_jobs_high_to_low=moved, same_jobs_low_to_high=reverse,
                 solar_use_delta=(right['solar_direct']+right['solar_storage']-left['solar_direct']-left['solar_storage']))
    return stats
