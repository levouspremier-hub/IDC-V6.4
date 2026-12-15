"""Registered 200064-step per-seed direct-task PPO with six-day causal settlement."""

import argparse
import gzip
import json
import multiprocessing as mp
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.direct_task_learning import update
from safe_rl_v2.direct_task_service import SCHEMA, ServiceActor, option_indices
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.direct_service_windows import HOLD, NOISE, TRAIN, paired, rollout, setup, strict
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_task_opportunity_head import outcome, steps

CHECKS = (0, 261, 521, 782, 1042)
WORKERS = 8


def branch_evidence(original, other, slot, decision):
    before, after = steps(original), steps(other)

    def prefix(rows):
        return digest([(s["raw"], s["served"], s["end_kwh"]) for s in rows[:slot]])

    if prefix(before) != prefix(after) or before[slot]["raw"] != after[slot]["raw"]:
        raise ValueError("single-decision fork changed its prefix")
    key = decision["id"]
    a, b = before[slot]["task_decision"]["decisions"], after[slot]["task_decision"]["decisions"]
    j = next(i for i, r in enumerate(a) if r["id"] == key)
    if a[:j] != b[:j] or a[j]["features"] != b[j]["features"] or a[j]["options"] != b[j]["options"]:
        raise ValueError("fork opening or earlier within-slot requests changed")
    ma, mb = outcome(original), outcome(other)
    return dict(
        slot=slot,
        id=key,
        actual=a[j]["a_raw"],
        alternate=b[j]["a_raw"],
        matched=strict(original, other),
        bill=float(mb["bill"] - ma["bill"]),
        carbon=float(mb["carbon"] - ma["carbon"]),
        service_change=a[j]["executed"] - b[j]["executed"],
    )


def training_window(job):
    index, off, noise, weights, folder = job
    if off not in TRAIN:
        raise ValueError("training window intersects the frozen panel")
    ref = rollout("strong", None, off, noise, folder, "reference")
    days = rollout("actor", weights, off, noise, folder, "train", sample=True)
    traces = steps(days)
    choices = [
        (i, r)
        for i, s in enumerate(traces[:192])
        for r in s["task_decision"]["decisions"]
        if "law" in r
    ]
    if not choices:
        raise ValueError("four-day trajectory has no controllable service")
    candidates = choices
    if index % 3 == 0:
        candidates = [
            (i, r) for i, r in choices if traces[i]["price_sgd_per_kwh"] >= 0.188
        ] or choices
    if index % 3 == 1:
        solar = readings(days)["spill"]
        candidates = [(i, r) for i, r in choices if solar[i] > 1e-7] or choices
    rng = np.random.default_rng(noise)
    slot, focal = candidates[int(rng.integers(len(candidates)))]
    n = len(focal["options"])
    alternate = (focal["a_raw"] + int(rng.integers(1, n))) % n
    other = rollout(
        "actor",
        weights,
        off,
        noise,
        folder,
        "fork",
        sample=True,
        flip=(focal["step"], focal["id"], alternate),
    )
    fork = branch_evidence(days, other, slot, focal)
    # Common exogenous-date reference is independent of sampled service.
    rewards = np.array(
        [b["purchase_sgd"] - a["purchase_sgd"] for a, b in zip(traces, steps(ref), strict=True)]
    )
    for i, s in enumerate(traces):
        due = s["due_settlement"]
        rewards[i] -= 2 * (due["deferrable_missed"] - due["immediate_miss_points"])
    returns = rewards.copy()
    for i in range(len(rewards) - 2, -1, -1):
        returns[i] += 0.99 * returns[i + 1]
    data = {
        k: []
        for k in (
            "x",
            "raw",
            "mask",
            "old",
            "value",
            "ret",
            "alt",
            "difference",
            "step",
            "id",
            "executed",
            "requested",
            "options",
        )
    }
    for i, row in choices:
        support = option_indices(len(row["law"]))
        label = i == slot and row["id"] == focal["id"] and fork["matched"]
        entries = (
            row["features"],
            support[row["a_raw"]],
            [k in support for k in range(3)],
            row["logp"],
            row["value"],
            returns[i],
            support[alternate] if label else -1,
            fork["bill"] if label else 0.0,
            row["step"],
            int(row["id"]),
            row["executed"],
            row["requested"],
            [row["options"][support.index(k)] if k in support else 0.0 for k in range(3)],
        )
        for k, v in zip(data, entries, strict=True):
            data[k].append(v)
    packed = {
        k: torch.as_tensor(
            np.array(v),
            dtype=torch.bool
            if k == "mask"
            else torch.long
            if k in ("raw", "alt", "step", "id")
            else torch.float32,
        )
        for k, v in data.items()
    }
    m = outcome(days)
    report = dict(
        index=index,
        offset=off,
        noise=noise,
        bill=float(m["bill"]),
        carbon=float(m["carbon"]),
        due=m["due"],
        missed=m["missed"],
        matched_strong=strict(ref, days),
        fork=fork,
    )
    return packed, report


def validation_window(job):
    off, weights, initial, folder = job

    def go(mode, state=None, **kw):
        return rollout(mode, state, off, NOISE, folder, f"{mode}_{off}", **kw)

    actor = go("actor", weights, persist=True)
    refs = {name: go(name) for name in ("r6", "strong", "rolling", "edf")}
    refs["initial"] = go("actor", initial)
    rows = {}
    for name, ref in refs.items():
        rows[name], ids = paired(ref, actor)
        if name in ("r6", "strong"):
            with gzip.open(folder / f"moves_{name}_{off}.json.gz", "wt") as f:
                json.dump(ids, f)
    # Original raw donor requests fixed throughout the four-day intervention.
    ts = steps(actor[:4])
    tape = {s["task_step"]: s["raw"][-1] for s in ts}
    candidates = [
        (i, r) for i, s in enumerate(ts) for r in s["task_decision"]["decisions"] if "law" in r
    ]
    if candidates:
        i, r = max(
            candidates,
            key=lambda v: (ts[v[0]]["price_sgd_per_kwh"], v[1]["options"][-1] - v[1]["floor"]),
        )
        alt = 0 if r["a_raw"] else len(r["options"]) - 1
        other = go("actor", weights, flip=(r["step"], r["id"], alt), tape=tape)
        rows["fork"] = branch_evidence(actor, other, i, r)
        rows["fork"]["battery_meter_equal"] = all(
            abs(s[k] - t[k]) <= 1e-7
            for s, t in zip(steps(actor), steps(other), strict=True)
            for k in ("charge_kwh", "discharge_kwh")
        )
    return dict(offset=off, comparisons=rows)


def acceptance(rows):
    def arms(name):
        return [r["comparisons"][name] for r in rows if "comparisons" in r]

    ok = len(rows) == len(HOLD) and {r["offset"] for r in rows} == set(HOLD)
    strong, r6, initial = map(arms, ("strong", "r6", "initial"))
    valid = ok and all(
        len(v) == len(HOLD) and all(t["matched"] for t in v) for v in (strong, r6, initial)
    )

    def better(arm):
        return sum(x["bill"] for x in arm) > 1e-7

    def price(x):
        return x["low"] > 1e-7 and x["high"] < -1e-7

    checks = dict(
        strict_delivery=valid,
        cheaper_than_rule=better(strong) and sum(x["bill"] > 1e-7 for x in strong) >= 3,
        cheaper_than_r6=better(r6),
        learned_savings=better(initial),
        carbon_protected=bool(strong) and sum(x["carbon"] for x in strong) >= -1e-7,
        bidirectional=sum(price(x) for x in r6) >= 3
        and price({k: sum(x[k] for x in r6) for k in ("low", "high")}),
        same_job_shift=sum(x["high_to_low"] for x in r6) > 1e-7,
    )
    return dict(passed=all(checks.values()), criteria={k: bool(v) for k, v in checks.items()})


def monitor_window(job):
    off, weights, folder = job
    ref = rollout("strong", None, off, NOISE + 1, folder, "monitor_strong")
    actor = rollout("actor", weights, off, NOISE + 1, folder, "monitor_actor")
    row, _ = paired(ref, actor)
    return dict(offset=off, **row)


def qualified_eval(job):
    try:
        return validation_window(job)
    except ValueError as exc:
        # A failed/incomplete window stays in the five-window denominator.
        return dict(offset=job[0], failure=str(exc))


def publish(folder, spec, status, report, rows):
    write_run(
        folder.name,
        base_dir=str(folder.parent),
        config=spec,
        metrics=pd.DataFrame(rows),
        report=report,
        seed=spec["seed"],
        command=shlex.join(sys.argv),
        data_hash=MODEL_SHA,
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        status=status,
        failure_classification=report.get("failure"),
    )


def train(seed, folder, resume):
    import fcntl

    torch.set_num_threads(1)
    src, reg, cfg, _ = setup()
    spec = dict(
        schema=SCHEMA,
        seed=seed,
        scenario_hash=digest(cfg),
        training="train",
        target=200064,
        checks=[x * 192 for x in CHECKS],
        hold=list(HOLD),
        train=list(TRAIN),
        noise=NOISE,
        r6_registration=sha(src / "registration.json"),
        workers=WORKERS,
        code={
            n: sha(ROOT / n)
            for n in (
                "scripts/train_direct_task_service.py",
                "safe_rl_v2/direct_task_learning.py",
                "safe_rl_v2/direct_task_service.py",
                "scripts/direct_service_windows.py",
                "envs/ranked_env.py",
                "idc_model/allocation.py",
                "scripts/train_grid_pv_control.py",
            )
        },
    )
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    lock = (folder / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binding = digest(spec)
    torch.manual_seed(seed)
    actor = ServiceActor()
    optimizer = torch.optim.Adam(actor.parameters(), lr=2e-4)
    shuffle = torch.Generator().manual_seed(460000 + seed)
    initial = {k: v.clone() for k, v in actor.state_dict().items()}
    cursor = 0
    history = []

    def save(path):
        save_checkpoint(
            path,
            dict(
                schema=SCHEMA,
                binding=binding,
                cursor=cursor,
                policy=actor.state_dict(),
                optimizer=optimizer.state_dict(),
                shuffle=shuffle.get_state(),
                torch_rng=torch.get_rng_state(),
                history=history,
                init_sha=policy_state_hash(initial),
            ),
        )

    if resume:
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["status"] == "success":
            raise FileExistsError("completed seed is immutable")
        ck = read_checkpoint(folder / "boundary.pt")
        if (
            ck["schema"] != SCHEMA
            or ck["binding"] != binding
            or ck["init_sha"] != policy_state_hash(initial)
        ):
            raise ValueError("checkpoint protocol or experiment binding changed")
        cursor, history = ck["cursor"], ck["history"]
        actor.load_state_dict(ck["policy"])
        optimizer.load_state_dict(ck["optimizer"])
        shuffle.set_state(ck["shuffle"])
        torch.set_rng_state(ck["torch_rng"])
    else:
        atomic_json(folder / "registration.json", spec)
        save(folder / "stage_0.pt")
        save(folder / "boundary.pt")
    publish(folder, spec, "running", dict(actor_steps=cursor * 192), [])
    try:
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("fork")) as pool:

            def monitor():
                path = folder / f"monitor_{cursor * 192}.json"
                rows = list(
                    pool.map(monitor_window, [(o, actor.state_dict(), folder) for o in (18, 98)])
                )
                atomic_json(path, rows)

            if cursor in CHECKS and not (folder / f"monitor_{cursor * 192}.json").is_file():
                monitor()
            while cursor < CHECKS[-1]:
                end = min(cursor + WORKERS, next(x for x in CHECKS if x > cursor))
                weights = actor.state_dict()
                before_hash = policy_state_hash(weights)
                jobs = []
                for i in range(cursor, end):
                    # Stateless calendar and execution noise permit exact restarts.
                    rng = np.random.default_rng([seed, 46, i])
                    jobs.append(
                        (
                            i,
                            TRAIN[int(rng.integers(len(TRAIN)))],
                            int(rng.integers(10000, 10000000)),
                            weights,
                            folder,
                        )
                    )
                items = list(pool.map(training_window, jobs))
                packs = [p for p, _ in items]
                stats = update(actor, optimizer, packs, shuffle)
                journal = folder / f"batch_{end:04}.pt"
                save_checkpoint(
                    journal,
                    dict(
                        schema=SCHEMA,
                        binding=binding,
                        cursor=cursor,
                        before=before_hash,
                        raw_transitions=packs,
                        windows=[w for _, w in items],
                        stats=stats,
                    ),
                )
                cursor = end
                history.append(
                    dict(
                        cursor=cursor,
                        steps=cursor * 192,
                        after=policy_state_hash(actor.state_dict()),
                        journal_sha=sha(journal),
                        missed=sum(w["missed"] for _, w in items),
                        **stats,
                    )
                )
                save(folder / "boundary.pt")
                if cursor in CHECKS:
                    save(folder / f"stage_{cursor * 192}.pt")
                    monitor()
                atomic_json(folder / "progress.json", history[-1])
            panel = list(
                pool.map(qualified_eval, [(o, actor.state_dict(), initial, folder) for o in HOLD])
            )
        atomic_json(folder / "panel.json", panel)
        result = acceptance(panel)
        report = dict(
            actor_steps=cursor * 192,
            acceptance=result,
            windows=panel,
            checkpoint_sha=sha(folder / "boundary.pt"),
        )
        publish(folder, spec, "success", report, history)
    except BaseException as exc:
        publish(
            folder,
            spec,
            "failed",
            dict(actor_steps=cursor * 192, failure=f"{type(exc).__name__}: {exc}"),
            history,
        )
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=(0, 2))
    ap.add_argument("--run", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    from runs.writer import run_path

    train(args.seed, run_path(args.run, ROOT / "runs"), args.resume)
