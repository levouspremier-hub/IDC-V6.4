"""Learn bounded task dispatch settings from six-day paired train-only rollouts."""

import argparse
import json
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from safe_rl_v2.solar_allocation import PREVIEW_SCHEMA, SolarAllocationPolicy
from safe_rl_v2.task_energy_dispatch import SCHEMA, TaskEnergyDispatch
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_compute_only_dispatch import Archive
from scripts.train_guarded_task_shift import checked_row
from scripts.train_task_opportunity_head import steps
from scripts.train_task_timing_value import CHECK, FIT, rollout
from scripts.v6_task_value import checkpoint, opening, registered

BASE = (0, 0)
R6 = (-1, 0)
BATTERY_PP = 0.5
EPS = 1e-6
METERS = ("site", "grid", "carbon", "bill", "cost", "high_out", "pv_in", "spill")


def make_model(parent, setting):
    if setting == R6:
        return checkpoint("R6", "boundary")
    ck = read_checkpoint(parent / "candidate.pt")
    if ck["schema"] != PREVIEW_SCHEMA:
        raise ValueError("expected metered solar candidate")
    if setting == BASE:
        m = SolarAllocationPolicy(preview_current=True, solar_follow=True)
        m.load_state_dict(ck["policy"])
    else:
        m = TaskEnergyDispatch()
        m.load_state_dict(dict(ck["policy"], task_energy_setting=torch.tensor(setting)))
    return m.requires_grad_(False).eval()


def tag(setting, off, seed):
    return f"policy_{setting[0]}_{setting[1]}_{off}_{seed}"


def worker(job):
    parent, cfg, folder, setting, off, seed, skip = job
    torch.set_num_threads(1)
    m = make_model(parent, setting)
    src, reg, _ = registered("R6")
    dates, queue = opening(src, reg, off)
    label = tag(setting, off, seed)
    if skip is not None:
        m.skip_extra_step = off * 48 + skip
        label += f"_skip_{skip}"
    return rollout(m, cfg, dates, queue, seed, folder, label) is not None


def pair(before, after, off, seed):
    row = checked_row(before, before, after, off, seed)
    row["site"] = float(readings(before)["site"].sum() - readings(after)["site"].sum())
    return row


def battery_delta(rows, numerator, denominator):
    result = []
    for arm in ("parent", "candidate"):
        denom = sum(r[arm][denominator] for r in rows)
        result.append(100 * sum(r[arm][numerator] for r in rows) / denom if denom > EPS else None)
    if all(v is None for v in result):
        return 0.0
    if None in result:
        return None
    return result[1] - result[0]


def summary(rows, *, site=True):
    valid = [r for r in rows if r["matched"]]
    totals = {k: sum(r[k] for r in valid) for k in METERS}
    deltas = {}
    for key, n, d in (("uptake", "stored", "available"), ("coverage", "discharge", "deficit")):
        for date in ["all", *sorted({r["offset"] for r in valid})]:
            subset = [r for r in valid if date == "all" or r["offset"] == date]
            deltas[f"{key}_{date}"] = battery_delta(subset, n, d)
    ok = bool(valid) and len(valid) == len(rows) and all(r["missed"] == 0 for r in valid)
    ok &= all(totals[k] > EPS for k in ("grid", "carbon", "bill", "cost"))
    ok &= not site or totals["site"] > EPS
    ok &= all(x is not None and x >= -BATTERY_PP for x in deltas.values())
    return dict(
        passed=ok,
        attempted=len(rows),
        matched=len(valid),
        due=sum(r["due"] for r in valid),
        missed=sum(r.get("missed", 0) for r in rows),
        totals=totals,
        battery_pp=deltas,
    )


def experiment(folder, parent, cfg, config):
    fit = [(o, 202740) for o in FIT]
    check = [(o, s) for o in CHECK for s in config["check_seeds"]]
    completed = {}
    comparisons = {}
    flat = []
    with ProcessPoolExecutor(max_workers=4) as pool:

        def sample(settings, calendar):
            keys = [(v, o, n) for v in settings for o, n in calendar if (v, o, n) not in completed]
            jobs = [(parent, cfg, folder, v, o, n, None) for v, o, n in keys]
            completed.update(zip(keys, pool.map(worker, jobs), strict=True))

        def measure(name, base, v, calendar, *, site=True):
            rows = []
            for off, seed in calendar:
                if completed[base, off, seed] and completed[v, off, seed]:
                    row = pair(
                        read_days(folder, tag(base, off, seed)),
                        read_days(folder, tag(v, off, seed)),
                        off,
                        seed,
                    )
                else:
                    row = dict(matched=False, offset=off, seed=seed)
                rows.append(row)
                flat.append(
                    dict(
                        comparison=name,
                        **{k: row.get(k) for k in ("offset", "seed", "matched", *METERS)},
                    )
                )
            result = summary(rows, site=site)
            comparisons[name] = dict(base=base, setting=v, summary=result, rows=rows)
            print(name, result["matched"], result["passed"], result["totals"], flush=True)
            return result

        sample([BASE, (2, 0)], fit)
        placement = (2, 0) if measure("fit_place", BASE, (2, 0), fit)["passed"] else BASE
        trials = [(placement[0], q) for q in (1, 3)]
        sample(trials, fit)
        qualified = []
        for v in trials:
            timing = measure(f"fit_time_{v[1]}", placement, v, fit, site=False)
            joint = measure(f"fit_joint_{v[1]}", BASE, v, fit)
            if (
                timing["passed"]
                and joint["passed"]
                and max(timing["totals"][k] for k in ("high_out", "pv_in")) > EPS
            ):
                qualified.append((timing["totals"]["carbon"], v))
        fitted = max(qualified)[1] if qualified else placement
        atomic_json(
            folder / "fit.json", dict(placement=placement, fitted=fitted, comparisons=comparisons)
        )
        # Freeze the fitted settings before opening the confirmation calendar.
        sample(list(dict.fromkeys((BASE, placement, fitted, R6))), check)
        place = measure("check_place", BASE, placement, check)
        timing = measure("check_time", placement, fitted, check, site=False)
        joint = measure("check_joint", BASE, fitted, check)
        release_time = (
            fitted != placement
            and timing["passed"]
            and joint["passed"]
            and max(timing["totals"][k] for k in ("high_out", "pv_in")) > EPS
        )
        retained = fitted if release_time else placement if place["passed"] else BASE
        measure("check_retained", BASE, retained, check)
        measure("check_r6", R6, retained, check)
        probes = []
        if fitted != placement:
            for off, seed in check:
                if len(probes) >= 2:
                    break
                if not completed[fitted, off, seed] or any(p["offset"] == off for p in probes):
                    continue
                name = tag(fitted, off, seed)
                after = read_days(folder, name)
                trace = steps(after[:4])
                i = next(
                    (j for j, s in enumerate(trace) if s["task_decision"].get("extra_ids")), None
                )
                if i is None:
                    continue
                ok = pool.submit(worker, (parent, cfg, folder, fitted, off, seed, i)).result()
                proof = dict(offset=off, seed=seed, slot=i, matched=False)
                if ok:
                    before = read_days(folder, name + f"_skip_{i}")
                    old = steps(before[:4])

                    def prefix(rows, count):
                        return digest(
                            [
                                [s[k] for k in ("raw", "mapped", "served", "end_kwh")]
                                for s in rows[:count]
                            ]
                        )

                    if prefix(old, i) != prefix(trace, i) or any(
                        old[i][k] != trace[i][k]
                        for k in ("raw", "mapped", "bounds", "active_ids", "order")
                    ):
                        raise ValueError("single-slot fork did not reproduce its opening")
                    row = pair(before, after, off, seed)
                    ids = trace[i]["task_decision"]["extra_ids"]
                    proof.update(
                        matched=row["matched"],
                        work_deferred=sum(
                            old[i]["served"].get(k, 0) - trace[i]["served"].get(k, 0) for k in ids
                        ),
                        slot_work_out=old[i]["served_deferrable_work"]
                        - trace[i]["served_deferrable_work"],
                        slot_grid_saved=(old[i]["grid_kw"] - trace[i]["grid_kw"]) * 0.5,
                        **{k: row[k] for k in METERS},
                    )
                probes.append(proof)
    base_hash = policy_state_hash(make_model(parent, BASE).state_dict())
    for name, v in (("candidate", fitted), ("retained", retained)):
        # Store a single loadable schema, including the all-zero baseline configuration.
        model = TaskEnergyDispatch()
        model.load_state_dict(
            dict(
                read_checkpoint(parent / "candidate.pt")["policy"],
                task_energy_setting=torch.tensor(v),
            )
        )
        state = model.state_dict()
        if (
            policy_state_hash({k: t for k, t in state.items() if k != "task_energy_setting"})
            != base_hash
        ):
            raise ValueError("inherited policy changed")
        save_checkpoint(
            folder / (name + ".pt"), dict(schema=SCHEMA, binding=digest(config), policy=state)
        )
    atomic_json(folder / "windows.json", comparisons)
    return dict(
        placement=placement,
        fitted=fitted,
        retained=retained,
        probes=probes,
        summaries={k: v["summary"] for k, v in comparisons.items()},
        frozen_hash=base_hash,
        hashes={
            n: sha(folder / n) for n in ("fit.json", "windows.json", "candidate.pt", "retained.pt")
        },
    ), pd.DataFrame(flat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    archive = Archive(args.source)
    receipt = json.loads((ROOT / "docs/research/2026-11-20-solar-allocation.json").read_text())[
        "38"
    ]
    h = sha(args.parent / "candidate.pt")
    if (
        h != receipt["report"]["hashes"]["candidate.pt"]
        or archive.spec["scenario_hash"] != receipt["manifest"]["scenario_hash"]
    ):
        raise ValueError("parent or scenario mismatch")
    spec = dict(
        schema=SCHEMA,
        split="train",
        source=h,
        fit=list(FIT),
        fit_seed=202740,
        check=list(CHECK),
        check_seeds=[202741, 202742],
        battery_tolerance_pp=BATTERY_PP,
        settings=dict(extra_group_swaps=[0, 2], extra_waits=[0, 1, 3]),
    )
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    common = dict(
        config=spec,
        command=shlex.join(
            [sys.executable, "-m", "scripts.train_task_energy_dispatch", *sys.argv[1:]]
        ),
        seed=0,
        base_dir=str(ROOT / "runs"),
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
        scenario_hash=archive.spec["scenario_hash"],
    )
    write_run(args.run, report={}, metrics=pd.DataFrame(), status="running", **common)
    try:
        report, metrics = experiment(folder, args.parent, archive.spec["config"], spec)
        write_run(args.run, report=report, metrics=metrics, **common)
    except Exception as exc:
        write_run(
            args.run,
            report=dict(error=str(exc)),
            metrics=pd.DataFrame(),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
