"""Deadline-aware execution and grid-side feedback for the dispatch-short profile."""

from functools import lru_cache
from math import nextafter

from envs.mixed_cloud import RESTORE_FRACTION
from envs.ranked_v3_action import map_action

RESTORE_RESERVATION = "restore-aware-v1"
EXACT_RESERVATION = "restore-aware-exact-v2"


def balance_before_service(later_balance, useful_work):
    """Round the opening balance down if the actual debit would leave too much work."""
    opening = later_balance + useful_work
    if opening - useful_work > later_balance:
        return nextafter(opening, 0.0)
    return opening


@lru_cache(maxsize=2048)
def full_rate_balance(rate, slots):
    """A starting balance that binary64 per-slot subtraction can actually clear."""
    balance = 0.0
    for _ in range(slots):
        balance = balance_before_service(balance, rate)
    return balance


def restart_reservation(task, later_slots, rate, needed, *, exact=False):
    """Account for a skipped slot and the cost of resuming in the current one."""
    efficiency = 1.0 - RESTORE_FRACTION
    remaining = task.remaining_work
    if later_slots:
        # If a started job skips now, its first later service is a restart.
        # Allocation is capped at the remaining work *before* restoration.
        first = min(remaining, rate) * efficiency
        later_useful = first + (later_slots - 1) * rate
        if exact:
            # The restart is debited first, then each full slot separately.
            safe = balance_before_service(full_rate_balance(rate, later_slots - 1), first)
            if needed <= 0 and safe < remaining <= later_useful:
                # Move the planned restart service forward intact. An ulp-sized
                # resumption would clear the pause flag for almost no recovery cost.
                needed = first
            later_useful = safe
        needed = max(needed, min(rate, remaining - later_useful))
    occupied = needed
    if task.is_paused and needed > 0:
        occupied = needed / efficiency
        if occupied * efficiency < needed:
            occupied = nextafter(occupied, float("inf"))
    return needed, min(remaining, rate, occupied)



def dispatch_command(env, raw, sampled_order, *, future_capacity=None):
    active = {str(t.task_id): t for t in env.candidates()}
    if len(sampled_order) != len(active) or set(sampled_order) != set(active):
        raise ValueError("dispatch requires exactly the visible unfinished tasks")
    caps = env._group_capacity_per_step() * env.max_task_load_per_server
    booked = None
    if getattr(env, "safe_wait", False):
        from envs.ranked_safe_wait import future_group_capacity, reserve_future

        tasks = list(active.values())
        deadline = max((t.latest_finish_time for t in tasks), default=env.task_step)
        future = (future_group_capacity(env, deadline - env.task_day_start) if future_capacity is None
                  else future_capacity[:max(0, deadline-env.task_step-1)])
        slot_bookings = {} if getattr(getattr(env, "policy", None), "task_slot_bookings", False) else None
        booked, deferred_start_ids = reserve_future(tasks, env.task_step, future, slot_bookings=slot_bookings)
    version = getattr(env, "deadline_reservation", None)
    restore_aware = version in (RESTORE_RESERVATION, EXACT_RESERVATION)
    minimum = {}
    useful_minimum = {}
    for key, task in active.items():
        slots = task.latest_finish_time - env.task_step
        if slots <= 0:
            continue
        group_limit = caps.sum() if task.parallelizable else caps.max()
        rate = min(task.workload / task.duration, group_limit)
        # Even full service in each later slot could not replace this much work.
        later = slots - 1
        future_limit = full_rate_balance(float(rate), later) if version == EXACT_RESERVATION else later * rate
        needed = min(rate, task.remaining_work - future_limit)
        if booked is not None and slots - 1 <= len(future):
            needed = max(needed, min(rate, task.remaining_work - booked[key]))
        occupied = needed
        if restore_aware and task.profile_key == "model_training" and task.start_time is not None:
            needed, occupied = restart_reservation(
                task, slots - 1, rate, needed, exact=version == EXACT_RESERVATION
            )
        if needed > 0:
            minimum[key] = occupied
            if restore_aware:
                useful_minimum[key] = needed
    # Stable ties preserve the sampled order. Keep it separately for PPO likelihoods.
    execution = sorted(
        sampled_order,
        key=lambda k: (k not in minimum, active[k].latest_finish_time if k in minimum else 0),
    )
    command, bounds = map_action(env, raw, execution, deadline_work=minimum)
    bounds["deadline_work"] = minimum
    if restore_aware:
        bounds["deadline_useful_work"] = useful_minimum
    if booked is not None:
        bounds["reserved_future_work"] = booked
        if slot_bookings is not None:
            bounds["task_slot_bookings"] = slot_bookings
        bounds["deferred_start_ids"] = sorted(deferred_start_ids)
    return command, execution, bounds


def due_outcomes(due_tasks):
    """A due original job succeeds exactly when all its members finish on time."""
    outcomes = {}
    for t in due_tasks:
        key = ("cohort", t.cohort.cohort_id) if t.cohort else ("task", t.task_id)
        completed = t.remaining_work == 0 and t.status != "failed"
        on_time = completed and (t.finish_time or 0) <= t.latest_finish_time
        outcomes[key] = outcomes.get(key, True) and on_time
    return outcomes


def due_feedback(due_tasks):
    outcomes = due_outcomes(due_tasks)
    return -sum(not ok for ok in outcomes.values()) / max(1, len(outcomes))


def peak_feedback(previous_peak, actual_grid_kw, weight, reference_kw):
    """The undiscounted step penalties sum to the daily maximum in frozen reference units."""
    return -weight * max(0.0, actual_grid_kw - previous_peak) / reference_kw
