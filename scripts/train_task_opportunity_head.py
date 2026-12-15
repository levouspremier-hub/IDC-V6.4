"""Paired six-day training for task service given a released compute/storage policy."""

import argparse
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from safe_rl_v2.task_opportunity_head import CLASSES, EPS, PROTOCOL, TaskOpportunityPolicy
from scripts.audit_grid_pv_training import compare, sha
from scripts.compute_shift_meters import record_jobs
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.r6_task_windows import energy
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import Episode, atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.storage_wait_service import DATES
from scripts.train_compute_only_dispatch import Archive, assess, load_fixed_compute_policy
from scripts.v6_task_value import opening, registered

FIT = (0, 12, 24, 36, 60, 72, 108, 120, 138, 150, 184, 204)
NOISE = (201341, 201342, 201343)
PER_WINDOW = {"must": 1, "price": 3, "surplus": 3}


def steps(days):
    return [s for d in days for s in d["action_trace"]]


def trajectory(policy, cfg, dates, queue, seed, out, tag):
    original = Episode.choose

    def common(env, obs):
        if env.rng is not None:
            env.rng.manual_seed(seed * 100000 + env.task_step)
        return original(env, obs)

    with patch.object(Episode, "choose", common), record_jobs():
        return run_trajectory(policy, cfg, dates, queue, seed, out, tag)


def outcome(days):
    meters = energy(days)
    meters["spill_kwh"] = float(readings(days)["spill"].sum())
    return meters


def opening_key(row):
    return [row[k] for k in ("raw", "order", "mapped", "active_ids", "bounds")]


def changes_slot_work(first):
    advance, wait = first
    if advance["target_work"] <= wait["target_work"] + EPS:
        return False
    # The archived fork format records every served job. Immediate demand is
    # mandatory and identical at a common opening, so it cancels in this delta.
    if "deferrable_work" in advance:
        return advance["deferrable_work"] > wait["deferrable_work"] + EPS
    return sum(advance["by_id"].values()) > sum(wait["by_id"].values()) + EPS


def paired(advance, wait, index, target):
    a, b = steps(advance), steps(wait)

    def prefix(rows):
        return digest([[s["raw"], s["order"], s["served"], s["end_kwh"]] for s in rows[:index]])

    if prefix(a) != prefix(b) or opening_key(a[index]) != opening_key(b[index]):
        raise ValueError("paired task intervention differs before its fork")
    sa, sb = a[index], b[index]
    if any(s["task_decision"]["target"] != target for s in (sa, sb)):
        raise ValueError("target job or visible features differ")
    if [s["task_decision"]["action"] for s in (sa, sb)] != ["advance", "wait"]:
        raise ValueError("task fork not applied")
    r = compare(advance, wait)
    ma, mb = outcome(advance), outcome(wait)
    key = target["id"]
    work = [s["served"].get(key, 0.0) for s in (sa, sb)]
    required = target["required"]
    # Numerical tolerances measure physical values only; missed deadlines stay exact.
    if min(work) + EPS < required:
        raise ValueError("task branch lost mandatory service")
    gain = {k: mb[k] - ma[k] for k in ("bill", "wear_bill", "carbon", "spill_kwh")}
    first = []
    for s in (sa, sb):
        pv = 0.5 * (s["bounds"]["supply_kw"] - 18)
        first.append(
            dict(
                target_work=s["served"].get(key, 0.0),
                by_id=s["served"],
                deferrable_work=s["served_deferrable_work"],
                grid_kwh=0.5 * s["grid_kw"],
                spill_kwh=max(0.0, pv + s["discharge_kwh"] - s["idc_kwh"] - s["charge_kwh"]),
            )
        )
    label = None
    if r["matched"] and ma["missed"] == mb["missed"] == 0 and changes_slot_work(first):
        values = [gain[k] for k in ("bill", "wear_bill", "carbon")]
        if min(values) > 1e-4:
            label = 1
        elif max(values) < -1e-4:
            label = 0
    return dict(
        target=target,
        slot=index,
        opening_sha256=digest(opening_key(sa)),
        prefix_sha256=prefix(a),
        strict=r["matched"],
        max_task_difference=r["per_task_max_work_delta"],
        first=first,
        advance=ma,
        wait=mb,
        gain_for_advance=gain,
        label=label,
    )


def collect(model, cfg, source, reg, folder, prior):
    model.collect = True
    pairs = []
    counts = Counter()
    for off in FIT:
        dates, queue = opening(source, reg, off)
        seed = 200711 + off
        with TemporaryDirectory(dir=folder) as tmp:
            root = Path(tmp)
            model.intervention = None
            days = trajectory(model, cfg, dates, queue, seed, root, "reference")
            by_class = defaultdict(list)
            reference = steps(days[:4])
            for i, s in enumerate(reference):
                t = s["task_decision"]["target"]
                if t:
                    counts[t["kind"]] += 1
                    if s["raw"][0] > 0 or t["kind"] == "must":
                        by_class[t["kind"]].append((i, t))
            for kind, slots in by_class.items():
                rng = np.random.default_rng(seed + CLASSES.index(kind))
                for pos in rng.permutation(len(slots))[: PER_WINDOW[kind]]:
                    i, target = slots[pos]
                    old = prior.get((off, i, target["id"], kind))
                    if old is not None:
                        key = opening_key(reference[i])
                        key[-1] = {k: v for k, v in key[-1].items() if k != "task_slot_bookings"}
                        prefix = digest(
                            [
                                [s["raw"], s["order"], s["served"], s["end_kwh"]]
                                for s in reference[:i]
                            ]
                        )
                        if digest(key) != old["opening_sha256"] or prefix != old["prefix_sha256"]:
                            raise ValueError(
                                "candidate prior pair does not reproduce its physical opening"
                            )
                        counts["reused_pairs"] += 1
                        label = old["label"] if changes_slot_work(old["first"]) else None
                        pairs.append(dict(old, target=target, reused=True, label=label))
                        continue
                    arms = []
                    for action in ("advance", "wait"):
                        model.intervention = (queue["day_index"] * 48 + i, target["id"], action)
                        try:
                            arms.append(trajectory(model, cfg, dates, queue, seed, root, action))
                        except ValueError as exc:
                            if str(exc) not in (
                                "incomplete R4 trajectory",
                                "R4 periodic physical SOC closure failed",
                            ):
                                raise
                            counts["infeasible_" + kind] += 1
                            break
                    if len(arms) == 2:
                        pairs.append(dict(offset=off, **paired(*arms, i, target)))
        atomic_json(folder / "pairs.json", pairs)
        print(f"train window {off}, {len(pairs)} settled interventions", flush=True)
    model.intervention = None
    model.collect = False
    return pairs, counts


def fit(model, pairs):
    examples = [r for r in pairs if r["label"] is not None and r["target"]["kind"] != "must"]
    optimizer = torch.optim.Adam([model.task_weight], lr=0.035)
    active = []
    for i, k in enumerate(CLASSES):
        group = [r for r in examples if r["target"]["kind"] == k]
        if len(group) >= 4 and len({r["offset"] for r in group}) >= 2:
            model.supported[i] = True
            active += group
    losses = []
    if active:
        x = model.task_weight.new_tensor([r["target"]["x"] for r in active])
        ids = [CLASSES.index(r["target"]["kind"]) for r in active]
        labels = x.new_tensor([r["label"] for r in active])
        for _ in range(60):
            score = (model.task_weight[ids] * x).sum(-1)
            loss = (
                F.binary_cross_entropy_with_logits(score, labels)
                + 0.04 * model.task_weight.square().sum()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return optimizer, losses


def behavior(days):
    totals = defaultdict(Counter)
    for s in steps(days[:4]):
        d = s["task_decision"]
        totals["all"]["must_jobs"] += len(d["must_ids"])
        totals["all"]["must_work"] += sum(s["served"].get(k, 0.0) for k in d["must_ids"])
        totals["all"]["must_shortfalls"] += sum(
            v > EPS for v in s["reservation_shortfall"].values()
        )
        for kind in ("price", "surplus"):
            totals[kind]["opportunity_slots"] += d[kind + "_jobs"] > 0
            if d[kind + "_jobs"]:
                totals[kind]["deferrable_work"] += s["served_deferrable_work"]
                totals[kind]["grid_kwh"] += 0.5 * s["grid_kw"]
                totals[kind]["spill_kwh"] += max(
                    0.0,
                    0.5 * (s["bounds"]["supply_kw"] - 18)
                    + s["discharge_kwh"]
                    - s["idc_kwh"]
                    - s["charge_kwh"],
                )
        if (t := d["target"]) is not None:
            totals[t["kind"]][d["action"]] += 1
    return totals


def train(parent, archive, folder, spec, prior):
    cfg = archive.spec["config"]
    source, reg, _ = registered("R6")
    if set(i for o in FIT for i in range(o, o + 6)) & {i for o in DATES for i in range(o, o + 6)}:
        raise ValueError("train and confirmation calendars overlap")
    model = TaskOpportunityPolicy()
    model.load_state_dict(
        dict(parent.state_dict(), task_weight=model.task_weight, supported=model.supported)
    )
    assert [k for k, p in model.named_parameters() if p.requires_grad] == ["task_weight"]
    basehash = policy_state_hash(parent.state_dict())
    pairs, counts = collect(model, cfg, source, reg, folder, prior)
    optimizer, losses = fit(model, pairs)
    frozen = {k: v for k, v in model.state_dict().items() if k not in ("task_weight", "supported")}
    if policy_state_hash(frozen) != basehash:
        raise ValueError("a frozen parameter or buffer changed")
    save_checkpoint(
        folder / "candidate.pt",
        dict(
            schema=PROTOCOL,
            binding=digest(spec),
            policy=model.state_dict(),
            optimizer=optimizer.state_dict(),
            source_hash=basehash,
            epochs=len(losses),
        ),
    )
    ref = TaskOpportunityPolicy()
    ref.load_state_dict(model.state_dict())
    ref.collect = True  # Observe the same states while preserving the original execution.
    rows = []
    for off in DATES:
        dates, queue = opening(source, reg, off)
        for noise in NOISE:
            before = trajectory(ref, cfg, dates, queue, noise, folder, f"base_{off}_{noise}")
            try:
                after = trajectory(
                    model, cfg, dates, queue, noise, folder, f"learned_{off}_{noise}"
                )
            except ValueError as exc:
                if str(exc) not in (
                    "incomplete R4 trajectory",
                    "R4 periodic physical SOC closure failed",
                ):
                    raise
                rows.append(dict(offset=off, noise=noise, matched=False, error=str(exc)))
                continue
            delta = compare(before, after)
            rows.append(
                dict(
                    offset=off,
                    noise=noise,
                    matched=delta["matched"],
                    parent=outcome(before),
                    candidate=outcome(after),
                    base_behavior=behavior(before),
                    learned_behavior=behavior(after),
                )
            )
        atomic_json(folder / "windows.json", rows)
        print(f"confirmed train window {off}", flush=True)
    complete = all("candidate" in r for r in rows)
    summary = (
        assess(rows, NOISE) if complete else dict(passed=False, reason="incomplete trajectory")
    )
    by_kind = {}
    for k in CLASSES:
        group = [r for r in pairs if r["target"]["kind"] == k]
        by_kind[k] = dict(
            settled=len(group),
            strict=sum(r["strict"] for r in group),
            distinct_work=sum(changes_slot_work(r["first"]) for r in group),
            advance=sum(r["label"] == 1 for r in group),
            wait=sum(r["label"] == 0 for r in group),
            support=bool(model.supported[CLASSES.index(k)]),
        )
    passed = bool(
        summary["passed"]
        and all(r["learned_behavior"]["all"]["must_shortfalls"] == 0 for r in rows)
        and all(by_kind[k]["support"] for k in ("price", "surplus"))
    )
    return dict(
        schema=PROTOCOL,
        base_sha256=basehash,
        pairs_sha256=sha(folder / "pairs.json"),
        windows_sha256=sha(folder / "windows.json"),
        checkpoint_sha256=sha(folder / "candidate.pt"),
        opportunities=counts,
        by_kind=by_kind,
        confirmation=summary,
        accepted=passed,
    ), losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--prior-pairs", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    archive = Archive(a.source)
    parent = load_fixed_compute_policy(a.gate)
    expected = json.loads((ROOT / "docs/research/2026-11-20-compute-only-fit.json").read_text())[
        "frozen_reload"
    ]
    if policy_state_hash(parent.state_dict()) != expected["policy_sha256"]:
        raise ValueError("parent must be the released V6.2 gate")
    folder = run_path(a.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    spec = dict(
        protocol=PROTOCOL,
        parent_sha256=expected["checkpoint_sha256"],
        train=FIT,
        confirm=DATES,
        seeds=NOISE,
        train_split="train",
        forks_per_class=PER_WINDOW,
        feature_cutoff="current issued day",
    )
    prior = {}
    if a.prior_pairs:
        spec["prior_pairs_sha256"] = sha(a.prior_pairs)
        if (
            spec["prior_pairs_sha256"]
            != "e262b65acc47de7f430ab7a5a6e50f7f9ae1d22a653c228ed38c8aabd511d4c5"
        ):
            raise ValueError("unverified pilot fork archive")
        prior = {
            (r["offset"], r["slot"], r["target"]["id"], r["target"]["kind"]): r
            for r in json.loads(a.prior_pairs.read_text())
        }
    common = dict(
        config=spec,
        seed=0,
        base_dir=str(ROOT / "runs"),
        data_hash=MODEL_SHA,
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        scenario_hash=archive.spec["scenario_hash"],
        command=shlex.join(["python", "-m", "scripts.train_task_opportunity_head", *sys.argv[1:]]),
    )
    write_run(a.run, metrics=pd.DataFrame(), report=dict(phase="train"), status="running", **common)
    try:
        report, loss = train(parent, archive, folder, spec, prior)
        write_run(a.run, metrics=pd.DataFrame({"loss": loss}), report=report, **common)
    except BaseException as exc:
        write_run(
            a.run,
            metrics=pd.DataFrame(),
            report=dict(error=str(exc)),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
