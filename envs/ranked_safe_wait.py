"""Book a shared, forecast-conditioned service allowance for visible unfinished work."""

from fractions import Fraction
from math import nextafter

import numpy as np

from envs.idc_price_env import visible_window_slice
from envs.mixed_cloud import RESTORE_FRACTION
from envs.ranked_v3_action import fill_within_power


def future_group_capacity(env, deadline):
    """An achievable box of group capacities, within the issued temperature window.

    Count grid supply only. No battery or future wind/PV energy is promised to jobs.
    Simultaneously running every group at the returned capacity fits the model's
    power budget at forecast temperature; smaller loads fit by monotonicity.
    """
    now = env.current_step
    _, end = visible_window_slice(now, env.forecast_cutoff, env.horizon)
    caps = env._group_capacity_per_step() * env.max_task_load_per_server
    forecasts = env.temperature_forecast_t
    if np.shares_memory(forecasts, env.T_amb):
        # Debug environments can alias the forecast to future truth.
        return np.zeros((0, len(caps)))
    stop = min(end, deadline)
    if stop <= now + 1:
        return np.zeros((0, len(caps)))
    low = np.zeros_like(caps)
    high = np.ones_like(caps)
    # A joint rollout owns its day's hardware. Key by every input to the power
    # curve as well, so an updated forecast or changed budget is priced afresh.
    cache = getattr(env, 'forecast_capacity_cache', None)
    if cache is not None:
        m = env.model
        hardware = (env.access_limit_kw, np.asarray(env.base_load).tobytes(),
                    np.asarray(env.max_task_load_per_server).tobytes(), m.P_idle.tobytes(),
                    m.P_max.tobytes(), m.k, m.delta_P_loss, m.alpha, m.T_target, m.beta,
                    m.gamma, m.P_others)
        if cache.get('hardware') != hardware:
            cache.clear()
            cache.update(hardware=hardware, fractions={})
        by_temperature = cache['fractions']
    fractions = []
    for t in forecasts[now + 1:stop]:
        if cache is None:
            fraction = fill_within_power(env, low, high, env.access_limit_kw, t)
        else:
            if t not in by_temperature:
                by_temperature[t] = fill_within_power(env, low, high, env.access_limit_kw, t)
            fraction = by_temperature[t]
        fractions.append(fraction)
    return np.asarray(fractions) * caps


def reserve_future(tasks, step, capacities, *, slot_bookings=None):
    """Book future group work. A delayed start is valid only while the job stays idle."""
    # Exact planning ledger: repeated floating subtraction can advertise a
    # full future completion even when the encoded rate leaves positive work.
    free = np.array([[Fraction(float(c)) for c in row] for row in capacities],dtype=object).reshape(capacities.shape)
    booked = {str(t.task_id): 0.0 for t in tasks}
    must_stay_idle = set()

    def running(t):
        return not t.interruptible and t.start_time is not None

    for task in sorted(
        tasks, key=lambda t: (not running(t), t.latest_finish_time, -t.priority, str(t.task_id))
    ):
        slots = task.latest_finish_time - step - 1
        if slots <= 0 and not running(task):
            continue
        window = free if slots <= 0 else free[:slots]
        rate = Fraction(float(task.workload / task.duration))
        per_slot = window.sum(axis=1) if task.parallelizable else window.max(axis=1)
        available = np.minimum(per_slot, rate)
        start = 0
        if not task.interruptible:
            # Prefer the next-slot prefix. A job which has not started may instead
            # defer its entire start into a later contiguous run with enough space.
            positive = available > 0
            edges = np.diff(np.r_[False, positive, False].astype(int))
            for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                if lo > 0 and running(task):
                    break
                if available[lo:hi].sum() >= task.remaining_work:
                    start = lo
                    break
        initial = Fraction(float(task.remaining_work))
        left = initial
        training = getattr(task, "profile_key", None) == "model_training"
        # Reservation asks what can be served if the current slot is skipped.
        started = task.start_time is not None
        previous_service = False
        ledger = [0.] * start if slot_bookings is not None else None
        for groups in window[start:]:
            limit = min(left, rate)
            placed = Fraction(0)
            for g in np.argsort(-groups, kind="stable"):
                take = min(limit - placed, groups[g])
                groups[g] -= take
                placed += take
                if not task.parallelizable or placed >= limit:
                    break
            restoring = training and started and not previous_service
            useful = placed * Fraction(float(1.0 - RESTORE_FRACTION)) if restoring else placed
            left -= useful
            if ledger is not None:
                amount = float(useful)
                ledger.append(nextafter(amount, 0.) if Fraction(amount) > useful else amount)
            previous_service = placed > 0
            started |= previous_service
            if left <= 0 or (placed == 0 and not task.interruptible):
                break
        if slots > 0 and left <= rate and (start == 0 or left <= 0):
            key = str(task.task_id)
            credit=initial-left
            encoded=float(credit)
            if Fraction(encoded)>credit:encoded=nextafter(encoded,0.)
            booked[key] = encoded
            if slot_bookings is not None:
                slot_bookings[key] = ledger
            if start > 0:
                must_stay_idle.add(key)
    return booked, must_stay_idle


def wait_refund(env, tasks, step, bounds, info):
    """Credit only unserved, reserved work; reproduce legacy waiting denominators."""
    unfinished = [t for t in tasks if not t.is_finished and t.status not in ("failed", "finished")]
    booked = bounds["reserved_future_work"]
    work = urgent = age = 0.0
    for t in unfinished:
        key = str(t.task_id)
        if t.requires_immediate_response or (
            key in bounds["deferred_start_ids"] and t.start_time is not None
        ):
            continue
        credit = min(t.remaining_work, booked[key])
        work += credit
        if t.latest_finish_time - step <= 3 or t.priority >= 4.0:
            urgent += credit
        age += max(0, step - t.arrival_time) * credit / t.remaining_work
    credits = {
        "r_queue": env.reward_queue_weight * work / env.queue_ref,
        "r_urgent_backlog": env.reward_urgent_backlog_weight * urgent / env.queue_ref,
        "r_waiting": env.reward_waiting_weight * age / (max(1, len(unfinished)) * env.horizon),
    }
    refund = 0.0
    for term, credit in credits.items():
        original = info[term]
        info[term] = min(0.0, original + credit)
        refund += info[term] - original
    return work, refund


def apply_service_speed_rewards(env, tasks, step, count_ref, info):
    """Reprice only the three task-speed terms using the actual per-task execution ledger."""
    previous = info["r_done"] + info["r_finished_task"] + info["r_priority_finish"]
    work = 0.0
    finished = 0
    priority = 0.0
    for task in tasks:
        if not task.requires_immediate_response or not task.execution_log:
            continue
        last = task.execution_log[-1]
        if last["hour"] != step:
            continue
        work += last["work"]
        if task.finish_time == step + 1:
            finished += 1
            priority += task.priority
    info["r_done"] = env.reward_done_weight * work / env.queue_ref
    info["r_finished_task"] = env.reward_finished_task_weight * finished / count_ref
    info["r_priority_finish"] = env.reward_priority_finish_weight * priority / (5.0 * count_ref)
    return info["r_done"] + info["r_finished_task"] + info["r_priority_finish"] - previous
