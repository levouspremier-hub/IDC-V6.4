"""Shared train-only six-day experiment and task/electricity ledger."""

import gzip
import json
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch

from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from safe_rl_v2.direct_task_service import ServiceActor, ServiceController
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_grid_pv_training import compare
from scripts.compute_shift_meters import record_jobs
from scripts.fit_booked_task_dispatch import R6, policy
from scripts.ranked_train_inputs import ROOT
from scripts.train_compute_only_dispatch import Archive
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import outcome, steps
from scripts.v6_task_value import opening, registered

HOLD = (0, 72, 138, 152, 202)
NOISE = 202646
TRAIN = tuple(i for i in range(0, 207) if all(abs(i - j) >= 6 for j in HOLD))


@lru_cache(maxsize=1)
def setup():
    torch.set_num_threads(1)
    source, reg, _ = registered("R6")
    archive = Archive(ROOT.parent / "v62-power19/runs/v62_power19_s0")
    cfg = archive.spec["config"]
    if cfg["research_scenario"] != "pv60_surplus":
        raise ValueError("expected registered PV60")
    return source, reg, cfg, policy(R6)


def rollout(
    mode, weights, off, noise, folder, tag, *, sample=False, flip=None, tape=None, persist=False
):
    source, reg, cfg, donor = setup()
    dates, queue = opening(source, reg, off)
    if mode in ("marginal", "solar_reserved"):
        from safe_rl_v2.marginal_task_service import MarginalActor, MarginalController

        actor, controller = MarginalActor(), MarginalController
    else:
        actor, controller = ServiceActor(), ServiceController
    if weights is not None:
        actor.load_state_dict(weights, strict=True)
    ctrl = controller(
        donor, actor.eval(), mode, noise, sample=sample, flip=flip, battery_tape=tape
    )
    return controlled_rollout(ctrl, cfg, dates, queue, noise, folder, tag, persist=persist)


def controlled_rollout(ctrl, cfg, dates, queue, noise, folder, tag, *, persist=False):
    mode = ctrl.mode
    with (
        torch.no_grad(),
        record_jobs(),
        nullcontext() if mode == "rolling" else forbid_online_optimization(),
    ):
        head, _, energy, q = sequence(
            ctrl,
            cfg,
            torch.Generator().manual_seed(noise),
            dates[:4],
            folder,
            tag,
            queue=queue,
            persist=False,
        )
        tail, _, _, _ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            dates[4:],
            folder,
            tag + "_tail",
            energy=energy,
            queue=q,
            persist=False,
        )
    days = head + tail
    for slot in steps(head):
        rows = slot["task_decision"]["decisions"]
        if mode != "r6" and {r["id"] for r in rows} != set(slot["active_ids"]):
            raise RuntimeError("service ledger does not cover all visible jobs")
        for row in rows:
            useful = slot["served"].get(row["id"], 0.0)
            expected = row["requested"] * (0.9 if row["restore"] else 1.0)
            if abs(useful - expected) > 1e-7:
                raise RuntimeError(f"service request changed at {slot['task_step']}: {row['id']}")
            row.update(executed=useful, recovery_occupation=row["requested"] - useful)
    if persist:
        for label, rows in ((tag, head), (tag + "_tail", tail)):
            with gzip.open(folder / (label + ".json.gz"), "wt", compresslevel=2) as stream:
                json.dump(rows, stream, allow_nan=False)
    return days


def strict(a, b):
    return compare(a, b)["matched"] and all(outcome(d)["missed"] == 0 for d in (a, b))


def moves(reference, candidate):
    """Pair residual service chronologically per ID after cancelling unchanged service."""
    a, b = readings(reference), readings(candidate)
    price = a["price"].reshape(-1, 48)
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, np.argsort(price, axis=1, kind="stable")[:, -12:], True, axis=1)
    high = high.ravel()
    delta = b["work"] - a["work"]
    records = defaultdict(lambda: [[], []])
    for i, (old, new) in enumerate(zip(steps(reference), steps(candidate), strict=True)):
        x, y = old["deferrable_by_id"], new["deferrable_by_id"]
        for key in x.keys() | y.keys():
            diff = y.get(key, 0.0) - x.get(key, 0.0)
            if abs(diff) > 1e-10:
                records[key][int(diff > 0)].append([i, abs(diff)])
    matched = []
    for key, (loss, gain) in records.items():
        j = k = 0
        while j < len(loss) and k < len(gain):
            source, left = loss[j]
            dest, right = gain[k]
            quantity = min(left, right)
            matched.append(
                dict(
                    id=key,
                    source=source,
                    destination=dest,
                    work=quantity,
                    high_to_low=bool(high[source] and a["low"][dest]),
                    high_grid_to_spill=bool(
                        high[source]
                        and a["grid"][source] > 1e-7
                        and a["spill"][dest] - b["spill"][dest] > 1e-7
                    ),
                    low_to_high=bool(a["low"][source] and high[dest]),
                )
            )
            loss[j][1] -= quantity
            gain[k][1] -= quantity
            j += int(left <= right)
            k += int(right <= left)
    return dict(
        low=float(delta[a["low"]].sum()),
        high=float(delta[high].sum()),
        high_to_low=sum(m["work"] for m in matched if m["high_to_low"]),
        low_to_high=sum(m["work"] for m in matched if m["low_to_high"]),
        high_grid_to_spill=sum(m["work"] for m in matched if m["high_grid_to_spill"]),
        tail_grid_delta_kwh=float((b["grid"] - a["grid"])[192:].sum()),
    ), matched


def paired(reference, candidate):
    a, b = outcome(reference), outcome(candidate)
    move, ids = moves(reference, candidate)
    return dict(
        matched=strict(reference, candidate),
        bill=a["bill"] - b["bill"],
        wear_bill=a["wear_bill"] - b["wear_bill"],
        carbon=a["carbon"] - b["carbon"],
        due=b["due"],
        missed=b["missed"],
        **move,
    ), ids
