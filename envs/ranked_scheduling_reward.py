"""Refund artificial switching penalties for causally feasible deferrable work.

The allocator, restore overhead and metered bills remain untouched. This is a
reward-only correction based on actual per-task events and a pre-action shared
reservation, never hindsight about whether a task eventually finished.
"""

from copy import deepcopy

PROTOCOL = "causal-scheduling-refund-v1"


def configure(cfg):
    cfg = deepcopy(cfg)
    cfg["training"]["scheduling_reward"] = PROTOCOL
    return cfg


def event_snapshot(tasks):
    return {str(t.task_id): (int(getattr(t, "pause_count", 0)),
                             int(getattr(t, "resume_count", 0))) for t in tasks}


def refund_switching_penalties(tasks, before, step, bounds, info):
    """Only refund events on work that can still meet its original deadline.

    reserved_future_work was computed before execution using visible forecasts,
    shared grid capacity and the real resume overhead. After current execution,
    remaining work must fit entirely in that reservation. Finishing by this slot
    also qualifies. Other tasks/events keep their original normalized penalty.
    """
    eligible = {"pause": [], "resume": []}
    for task in tasks:
        key = str(task.task_id)
        if (not task.interruptible or task.requires_immediate_response
                or task.status == "failed" or task.latest_finish_time < step + 1):
            continue
        if task.is_finished:
            safe = task.finish_time is not None and task.finish_time <= task.latest_finish_time
        else:
            safe = task.remaining_work <= bounds["reserved_future_work"].get(key, 0.)
        if not safe:
            continue
        for i, event in enumerate(("pause", "resume")):
            delta = int(getattr(task, event + "_count", 0)) - before[key][i]
            if delta not in (0, 1):
                raise ValueError("unexpected per-slot switching event count")
            if delta:
                eligible[event].append(key)
    result = dict(protocol=PROTOCOL, refund=0.)
    for event in ("pause", "resume"):
        term = "r_" + event
        original = float(info[term])
        total = int(info[event + "_count_this_step"])
        count = len(eligible[event])
        if count > total:
            raise ValueError("switching refund exceeds actual event count")
        # Keep the exact original scale and denominator; no cohort reweighting.
        credit = -original * count / total if total else 0.
        info[term] = min(0., original + credit)
        result["refund"] += info[term] - original
        result[event] = dict(original_points=original, effective_points=info[term],
                             total_events=total, refunded_task_ids=eligible[event])
    return result
