"""Paired six-day learning and independent replay of the PV60 battery wait decision."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from runs.writer import write_run
from safe_rl_v2.storage_wait_policy import StorageWaitPolicy, PROTOCOL, opportunity
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.check_pv_context_uptake import meters as solar_meters
from scripts.compute_shift_meters import record_jobs
from scripts.compute_shift_source import CHECK_SEED, registered_start, window
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import Episode, atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.train_economic_repair import summarize

FIT = (0, 8, 16, 24, 32, 40)
FRESH = (64, 80, 108, 124, 140, 156, 184, 204)
FRESH_SEED = 200029
FIT_SEED = 45016
EVIDENCE = ROOT / "docs/research/2026-11-16-costly-charge-replay.json"
RECEIPT = ROOT / "docs/research/2026-11-16-compute-shift.json"
SOURCE = ROOT.parent / "compute-rank16/runs"
ARCHIVE = ROOT.parent / "compute-rank-audit16/runs/compute_review16"


def parents(seed):
    model, reg, _ = registered_start()
    proof = json.loads(RECEIPT.read_text())["host"]["training"][f"B{seed}"]
    path = SOURCE / f"compute_B_s{seed}_16/batch_12.pt"
    assert sha(path) == proof["checkpoints"]["batch_12.pt"]
    ck = read_checkpoint(path)
    model.load_state_dict(ck["policy"])
    fixed = StorageWaitPolicy()
    missing, extra = fixed.load_state_dict(ck["policy"], strict=False)
    assert set(missing) == {"n_examples", "examples", "outcomes", "charge_levels"} and not extra
    return model, fixed, reg


def grid(t):
    b = t["bounds"]
    spare = max(0.0, (b["supply_kw"] - 18.0) * 0.5 - t["idc_kwh"])
    total = max(0.0, t["charge_kwh"] - spare)
    required = max(0.0, (b["energy_interval_kwh"][0] - b["start_kwh"]) / 0.95)
    return total, max(0.0, total - max(0.0, required - spare))


def steps(days):
    return [t for d in days[:4] for t in d["action_trace"]]


def meters(days):
    solar = solar_meters(days)
    rows = [grid(t) for t in steps(days) if t["price_sgd_per_kwh"] >= PRICE_REFERENCE]
    m = summarize(days)
    return dict(
        total=sum(t for t, _ in rows),
        voluntary=sum(v for _, v in rows),
        stored=solar["stored_kwh"],
        available=solar["stored_kwh"] + solar["missed_with_room_kwh"],
        spare=solar["spare_kwh"],
        extra_follow=solar["follow_extra_grid"],
        due=m["due"],
        missed=m["due"] - m["on_time"],
        end=m["closing_kwh"],
    )


@contextmanager
def capture(offset, log):
    choose = Episode.choose

    def take(env, obs):
        i = env.task_step - 48 * offset
        if i < 0 or i >= 192 or hasattr(env.policy, "act_env"):
            return choose(env, obs)
        before = env.rng.get_state()
        result = choose(env, obs)
        state, raw, order, _, _ = env.pending
        log[i] = (state, before, raw.clone(), order)
        return result

    with patch.object(Episode, "choose", take):
        yield


@contextmanager
def replace_action(offset, i, level):
    step = Episode.step

    def replace(env, raw):
        if env.task_step == 48 * offset + i:
            raw = np.array(raw, copy=True)
            raw[-1] = level
            state, old, order, lp, val = env.pending
            env.pending = (state, torch.from_numpy(raw).to(old), order, lp, val)
        return step(env, raw)

    with patch.object(Episode, "step", replace):
        yield


def replay(folder, reg, model, off, seed, tag):
    dates, q = window(reg, off)
    with record_jobs():
        return run_trajectory(model, reg["config"], dates, q, seed, folder, tag)


def label(wait, charge, extra):
    if extra < 1e-6:
        return None
    h, c = summarize(wait), summarize(charge)
    delta = compare(wait, charge)
    if h["due"] - h["on_time"] > 0 and c["due"] == c["on_time"]:
        return 1.0
    if h["due"] == h["on_time"] and c["due"] > c["on_time"]:
        return -1.0
    if not delta["matched"]:
        return None
    if delta["bill_delta"] > 1e-5:
        return -1.0
    if delta["bill_delta"] < -1e-5:
        return 0.5
    return None


def selected(days, log):
    """Choose observable openings before inspecting either intervention outcome."""
    groups = {}
    for i, t in enumerate(steps(days)):
        b = t["bounds"]
        if (
            b["energy_interval_kwh"][1] - b["start_kwh"] < 1
            or b["supply_kw"] * 0.5 - t["idc_kwh"] < 0.5
        ):
            continue
        price = t["price_sgd_per_kwh"]
        soc = b["start_kwh"]
        tag = "high" if price >= PRICE_REFERENCE else "cheap" if price <= 0.12 else "normal"
        bucket = (tag, "low" if soc <= 16 else "room")
        f = feature(log[i])
        # Prefer service-sensitive states near the floor and charges with headroom elsewhere.
        score = float(f[6] + f[7]) if soc <= 16 else -abs(soc - 50.0) / 10 + min(price, 1.0)
        if bucket not in groups or score > groups[bucket][0]:
            groups[bucket] = (score, i)
    return [i for _, i in groups.values()]


def feature(point):
    state, _, raw, _ = point
    return opportunity(state)[round(2 * float(raw[0]))]


def old_events():
    assert sha(EVIDENCE) == "2b769ac56605c323e59915abf53757f10c98772c5cfe735cadc6b72c5b60afc3"
    return json.loads(EVIDENCE.read_text())["events"]


def run_pair(job):
    folder, mode, off, s = job
    parent, _, reg = parents(s)
    execution = CHECK_SEED if mode == "original" else FIT_SEED
    tag = f"{mode}_{s}_{off}"
    log = {}
    with capture(off, log):
        base = replay(folder, reg, parent, off, execution, tag)
    rows = steps(base)
    if mode == "original":
        events = [e for e in old_events() if e["seed"] == s and e["offset"] == off]
        archived = traces(ARCHIVE / f"B{s}_12_{off}.json.gz")
        assert all(
            t["raw"] == u["raw"] and t["served"] == u["served"] and t["end_kwh"] == u["end_kwh"]
            for t, u in zip(rows, steps(archived), strict=True)
        )
        idx = [48 * e["day"] + e["slot"] for e in events]
    else:
        idx = selected(base, log)
    entries = []
    for ix, i in enumerate(idx):
        level = rows[i]["raw"][-1] if mode == "original" else -1.0

        def branch(action, suffix):
            if rows[i]["raw"][-1] == action:
                return base
            with replace_action(off, i, action):
                return replay(folder, reg, parent, off, execution, f"{tag}_{i}_{suffix}")

        wait = branch(0.0, "wait")
        charge = branch(level, "charge")
        wc, cc = steps(wait)[i], steps(charge)[i]
        assert wc["order"] == cc["order"] and wc["raw"][:-1] == cc["raw"][:-1]
        extra = grid(cc)[1] - grid(wc)[1]
        result = label(wait, charge, extra)
        if mode == "original":
            e = events[ix]
            comp = compare(charge, wait)
            assert (
                comp["matched"] == e["hold_vs_chosen"]["matched"]
                and abs(comp["bill_delta"] - e["hold_vs_chosen"]["bill_delta"]) < 1e-6
            )
        entries.append(
            dict(
                mode=mode,
                seed=s,
                offset=off,
                slot=i,
                target=result,
                action=level,
                features=feature(log[i]).tolist(),
                grid_difference=extra,
                charge_vs_wait=compare(wait, charge),
                wait_misses=meters(wait)["missed"],
                charge_misses=meters(charge)["missed"],
            )
        )
    if mode == "original":
        save_checkpoint(folder / f"points_{s}_{off}.pt", dict(points={i: log[i] for i in idx}))
    return entries


def parallel(fn, jobs):
    with ProcessPoolExecutor(
        5,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=torch.set_num_threads,
        initargs=(1,),
    ) as pool:
        return list(pool.map(fn, jobs))


def fit(folder):
    events = old_events()
    openings = sorted({(e["offset"], e["seed"]) for e in events})
    spec = dict(
        schema=PROTOCOL,
        parents=sha(RECEIPT),
        labels=sha(EVIDENCE),
        fit=FIT,
        check=FRESH,
        training_execution=FIT_SEED,
        check_execution=FRESH_SEED,
    )
    atomic_json(folder / "registration.json", spec)
    jobs = [(folder, "original", o, s) for o, s in openings] + [
        (folder, "training", o, 0) for o in FIT
    ]
    rows = [r for group in parallel(run_pair, jobs) for r in group]
    assert sum(r["mode"] == "original" for r in rows) == 13
    sizes = {}
    for stage in ("old", "final"):
        # A duplicated time slot under two parent seeds is one intervention for fitting.
        entries = {}
        for row in rows:
            if row["target"] is None or stage == "old" and row["mode"] != "original":
                continue
            key = (row["offset"], row["slot"])
            entry = (
                torch.tensor(row["features"], dtype=torch.float64),
                row["target"],
                int(row["action"] == -0.5),
            )
            if key in entries and entries[key][1] != entry[1]:
                raise ValueError("contradictory paired evidence at a repeated opening")
            entries.setdefault(key, entry)
        for s in (0, 1):
            _, model, _ = parents(s)
            model.fit(list(entries.values()))
            save_checkpoint(
                folder / f"{stage}_{s}.pt",
                dict(
                    schema=PROTOCOL,
                    policy=model.state_dict(),
                    parent_sha=sha(SOURCE / f"compute_B_s{s}_16/batch_12.pt"),
                    binding=digest(spec),
                    stage=stage,
                    complete=True,
                    fit_entries=list(entries),
                    sampling_protocol="inherited compute and rank; conditional six storage actions",
                ),
            )
        sizes[stage] = len(entries)
    write(folder, spec, dict(rows=rows, counts=sizes), "fit")


def load_stage(folder, stage, seed):
    _, model, _ = parents(seed)
    ck = read_checkpoint(folder / f"{stage}_{seed}.pt")
    assert ck["schema"] == PROTOCOL and ck["binding"] == digest(
        json.loads((folder / "registration.json").read_text())
    )
    assert ck["parent_sha"] == sha(SOURCE / f"compute_B_s{seed}_16/batch_12.pt")
    model.load_state_dict(ck["policy"])
    return model


def write(folder, spec, report, part):
    _, reg, _ = registered_start()
    report["sha256"] = {
        p.name: sha(p) for p in folder.iterdir() if p.suffix in (".gz", ".pt", ".json")
    }
    frame = pd.DataFrame(report["rows"] if part == "fit" else report["summary"])
    # Nested dictionaries are in the full report; keep the Parquet columns scalar.
    frame = frame[[c for c in frame if all(not isinstance(v, (list, dict)) for v in frame[c])]]
    write_run(
        folder.name,
        config=spec,
        report=report,
        metrics=frame,
        command=f"python -m scripts.storage_wait_study --part {part} --run {folder.name}"
        + (f" --fit {spec['fit_source']}" if part == "check" else ""),
        scenario_hash=reg["scenario_hash"],
        data_hash=MODEL_SHA,
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("fit", "check"), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fit", type=Path)
    args = ap.parse_args()
    if args.part == "fit":
        guarded(args.run, fit)
    else:
        from scripts.check_storage_wait import check

        guarded(args.run, check, args.fit.resolve())
