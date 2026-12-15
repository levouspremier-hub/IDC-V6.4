"""Replay the post-service battery correction on the registered Phase 40 train calendar."""

import argparse
import json
import shlex
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from safe_rl_v2.task_energy_dispatch import METERED_SCHEMA, MeteredTaskEnergyDispatch
from scripts.audit_grid_pv_training import sha
from scripts.audit_task_energy_dispatch import load_retained
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_compute_only_dispatch import Archive
from scripts.train_task_energy_dispatch import METERS, R6, pair, summary, tag
from scripts.train_task_opportunity_head import steps
from scripts.train_task_timing_value import rollout
from scripts.v6_task_value import opening, registered


def worker(job):
    parent, folder, cfg, off, seed = job
    torch.set_num_threads(1)
    source, reg, _ = registered("R6")
    dates, queue = opening(source, reg, off)
    model = MeteredTaskEnergyDispatch()
    model.load_state_dict(load_retained(parent).state_dict())
    return (
        rollout(model.eval(), cfg, dates, queue, seed, folder, f"metered_{off}_{seed}") is not None
    )


def slot_audit(days, corrected):
    counts = Counter()
    for s in steps(days[:4]):
        b = s["bounds"]
        start = b["start_kwh"]
        lower, upper = b["energy_interval_kwh"]
        site = s["idc_kwh"]
        pv = (b["supply_kw"] - 18.0) * 0.5
        charge, dis = s["charge_kwh"], s["discharge_kwh"]
        displacement = max(0.0, min(pv, site) - min(pv, max(0.0, site - dis)))
        mandatory = max(0.0, start - upper) * 0.95
        avoidable = max(0.0, dis - max(mandatory, site - pv))
        possible = min(max(0.0, pv - site), 10.0, max(0.0, (upper - start) / 0.95))
        unused = max(0.0, possible - charge)
        counts.update(slots=1, displacement=displacement, avoidable=avoidable, unused=unused)
        if (
            corrected
            and max(
                avoidable,
                unused,
                lower - s["end_kwh"],
                s["end_kwh"] - upper,
                min(charge, dis),
                s["grid_kw"] - 18.0,
                abs(start + 0.95 * charge - dis / 0.95 - s["end_kwh"]),
            )
            > 1e-5
        ):
            raise ValueError(f"incorrect solar settlement at {s['task_step']}")
    return counts


def signature(days):
    return digest(
        [
            [
                s[k]
                for k in (
                    "raw",
                    "mapped",
                    "served",
                    "end_kwh",
                    "grid_kw",
                    "charge_kwh",
                    "discharge_kwh",
                )
            ]
            for s in steps(days)
        ]
    )


def experiment(parent, folder, archive, spec):
    cfg = archive.spec["config"]
    windows = json.loads((parent / "windows.json").read_text())
    initial_r6 = {(r["offset"], r["seed"]): r for r in windows["check_r6"]["rows"]}
    model = load_retained(parent)
    setting = tuple(model.task_energy_setting.tolist())
    records = {k: [] for k in ("phase40", "r6", "r6_original_nine")}
    totals = {"before": Counter(), "after": Counter()}
    examples = []
    denom = {k: Counter() for k in records}
    jobs = [(parent, folder, cfg, o, n) for o, n in initial_r6]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (*_, off, n), ok in zip(jobs, pool.map(worker, jobs), strict=True):
            old = read_days(parent, tag(setting, off, n))
            ref = read_days(parent, tag(R6, off, n))
            after = read_days(folder, f"metered_{off}_{n}") if ok else None
            # Bind archived comparisons to the Phase 40 report before reusing either arm.
            if pair(ref, old, off, n) != initial_r6[off, n]:
                raise ValueError("archived reference changed")
            for name, base in (("phase40", old), ("r6", ref), ("r6_original_nine", ref)):
                if name == "r6_original_nine" and not initial_r6[off, n]["matched"]:
                    continue
                row = pair(base, after, off, n) if ok else dict(offset=off, seed=n, matched=False)
                records[name].append(row)
                if row["matched"]:
                    m = readings(base)
                    denom[name].update(
                        site=float(m["site"].sum()),
                        grid=float(m["grid"].sum()),
                        carbon=row["parent"]["carbon"],
                        bill=row["parent"]["bill"],
                        spill=float(m["spill"].sum()),
                        cost=row["parent"]["wear_bill"],
                    )
            totals["before"].update(slot_audit(old, False))
            if ok:
                totals["after"].update(slot_audit(after, True))
                if (off, n) == (6, 202742):
                    # Fixed original problem slot, trajectories may already have diverged.
                    for name, ds in (("before", old), ("after", after)):
                        s = steps(ds)[81]
                        pv = (s["bounds"]["supply_kw"] - 18.0) * 0.5
                        examples.append(
                            dict(
                                arm=name,
                                pv=pv,
                                site=s["idc_kwh"],
                                charge=s["charge_kwh"],
                                discharge=s["discharge_kwh"],
                                start=s["bounds"]["start_kwh"],
                                spill=max(
                                    0.0, pv + s["discharge_kwh"] - s["idc_kwh"] - s["charge_kwh"]
                                ),
                            )
                        )
    reports = {}
    for name, rows in records.items():
        sums = summary(rows, site=False)
        sums["percent"] = {k: 100 * sums["totals"][k] / v for k, v in denom[name].items() if v}
        reports[name] = sums
    atomic_json(folder / "windows.json", records)
    weights = model.state_dict()
    save_checkpoint(
        folder / "candidate.pt", dict(schema=METERED_SCHEMA, binding=digest(spec), policy=weights)
    )
    main = reports["phase40"]
    accepted = main["passed"] and main["totals"]["spill"] > 1e-6
    # Publish an execution checkpoint only after a complete, economic and physical comparison.
    if accepted:
        save_checkpoint(
            folder / "retained.pt",
            dict(schema=METERED_SCHEMA, binding=digest(spec), policy=weights),
        )
    metric_rows = [
        dict(comparison=k, **{f: r.get(f) for f in ("offset", "seed", "matched", *METERS)})
        for k, v in records.items()
        for r in v
    ]
    return dict(
        summaries=reports,
        slot_audit=totals,
        example=examples,
        accepted=accepted,
        retained=list(setting) if accepted else None,
        frozen_hash=policy_state_hash(
            {k: v for k, v in weights.items() if k != "task_energy_setting"}
        ),
        hashes={
            f: sha(folder / f)
            for f in ("windows.json", "candidate.pt", "retained.pt")
            if (folder / f).is_file()
        },
    ), pd.DataFrame(metric_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--source", required=True, type=Path)
    a = p.parse_args()
    archive = Archive(a.source)
    parent = json.loads((a.parent / "report.json").read_text())
    receipt = json.loads((ROOT / "docs/research/2026-11-21-task-energy-dispatch.json").read_text())
    if (
        sha(a.parent / "report.json") != receipt["audit"]["report_sha"]
        or sha(a.parent / "windows.json") != parent["hashes"]["windows.json"]
        or archive.spec["scenario_hash"] != receipt["manifest"]["scenario_hash"]
    ):
        raise ValueError("unexpected phase 40 archive")
    old = yaml.safe_load((a.parent / "config.yaml").read_text())
    spec = dict(
        schema=METERED_SCHEMA,
        split="train",
        phase40=sha(a.parent / "retained.pt"),
        check=old["check"],
        check_seeds=old["check_seeds"],
        settlement="same fixed two days",
        weight_updates=0,
    )
    folder = run_path(a.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    common = dict(
        config=spec,
        command=shlex.join(
            [sys.executable, "-m", "scripts.check_metered_task_solar", *sys.argv[1:]]
        ),
        seed=0,
        base_dir=str(ROOT / "runs"),
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
        scenario_hash=archive.spec["scenario_hash"],
    )
    write_run(a.run, report={}, metrics=pd.DataFrame(), status="running", **common)
    try:
        report, metrics = experiment(a.parent, folder, archive, spec)
        write_run(a.run, report=report, metrics=metrics, **common)
    except Exception as exc:
        write_run(
            a.run,
            report=dict(error=str(exc)),
            metrics=pd.DataFrame(),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
