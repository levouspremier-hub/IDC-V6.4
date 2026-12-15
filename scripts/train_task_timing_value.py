"""Fit task service to six-day economic outcomes and verify timing on unused train dates."""

import argparse
import json
import shlex
import shutil
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from safe_rl_v2.task_timing_value import EPS, SCHEMA, SOLAR_SCHEMA, TaskTimingPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_compute_only_dispatch import Archive, load_fixed_compute_policy
from scripts.train_task_opportunity_head import opening_key, outcome, steps, trajectory
from scripts.v6_task_value import opening, registered

FIT = (0, 24, 60, 72, 108, 138, 150, 204)
CHECK = (6, 30, 54, 84, 126, 170)
NOISE = (202611, 202612)
SETTINGS = tuple(product((1, 3), (0.01, 0.04)))
SOLAR_CHECK = (18, 42, 66, 100, 132, 156)
SOLAR_NOISE = (202621, 202622)
SOLAR_SETTINGS = tuple((1, 0.01, q) for q in (0, 1, 3))
INCOMPLETE = ("incomplete R4 trajectory", "R4 periodic physical SOC closure failed")


def shift(before, after):
    a, b = readings(before), readings(after)
    high = (a["price"] >= PRICE_REFERENCE) & (a["grid"] > EPS)
    sun = a["spill"] > EPS
    if np.any(high & sun):
        raise ValueError("observed import and spill in the same reference slot")
    work = b["work"] - a["work"]
    return dict(
        high_out=float(-work[high].sum()),
        pv_in=float(work[sun].sum()),
        high_slots=int(high.sum()),
        pv_slots=int(sun.sum()),
        high_parent=float(a["work"][high].sum()),
        pv_parent=float(a["work"][sun].sum()),
    )


def window(before, after):
    a, b = outcome(before), outcome(after)
    return dict(
        matched=compare(before, after)["matched"],
        due=b["due"],
        missed=b["missed"],
        end=b["end"],
        parent=a,
        candidate=b,
        **shift(before, after),
        policy_days=shift(before[:4], after[:4]),
        bill=a["bill"] - b["bill"],
        cost=a["wear_bill"] - b["wear_bill"],
        carbon=a["carbon"] - b["carbon"],
        spill=a["spill_kwh"] - b["spill_kwh"],
        grid=float(readings(before)["grid"].sum() - readings(after)["grid"].sum()),
    )


def rollout(model, cfg, dates, queue, seed, folder, tag):
    try:
        return trajectory(model, cfg, dates, queue, seed, folder, tag)
    except ValueError as exc:
        if str(exc) not in INCOMPLETE:
            raise
        return None


def fork_result(chosen, other, index, decision):
    c, b = steps(chosen), steps(other)

    def prefix(rows):
        return digest(
            [[s["raw"], s["mapped"], s["order"], s["served"], s["end_kwh"]] for s in rows[:index]]
        )

    if prefix(c) != prefix(b) or digest(opening_key(c[index])) != digest(opening_key(b[index])):
        raise ValueError("fork changed its opening")
    targets = decision["ids"]
    if b[index]["task_decision"]["ids"] != targets:
        raise ValueError("fork changed the target tasks")
    sign = 1 if decision["action"] == "advance" else -1
    m, n = readings(chosen), readings(other)
    target_work = sum(
        c[index]["served"].get(k, 0.0) - b[index]["served"].get(k, 0.0) for k in targets
    )
    slot_work = float(m["work"][index] - n["work"][index])
    result = window(other, chosen)
    result.update(
        chosen_minus_other_slot_work=slot_work,
        chosen_minus_other_target_work=target_work,
        slot_grid_saved=float(n["grid"][index] - m["grid"][index]),
        slot_spill_saved=float(n["spill"][index] - m["spill"][index]),
        later_grid_saved=float((n["grid"][index + 1 :] - m["grid"][index + 1 :]).sum()),
    )
    del result["parent"], result["candidate"]
    moved = min(sign * target_work, sign * slot_work) > EPS
    economic = min(result["bill"], result["cost"]) > EPS
    physical = (
        result["slot_grid_saved"] > EPS
        if sign < 0
        else min(result["slot_spill_saved"], result["spill"], result["later_grid_saved"]) > EPS
    )
    result.update(
        changed=moved, attributable=bool(result["matched"] and moved and economic and physical)
    )
    return result


def probe(model, cfg, dates, q, seed, folder, chosen):
    rows = []
    for kind in ("price", "surplus"):
        found = next(
            (
                (i, s["task_decision"])
                for i, s in enumerate(steps(chosen[:4]))
                if s["raw"][0] > 0
                and s["task_decision"]["kind"] == kind
                and s["task_decision"]["action"] != "normal"
            ),
            None,
        )
        if found is None:
            rows.append(dict(kind=kind, status="no selection"))
            continue
        i, decision = found
        row = dict(kind=kind, slot=i, **{k: decision[k] for k in ("action", "ids", "room_kwh")})
        with TemporaryDirectory(dir=folder) as tmp:
            opposite = "advance" if decision["action"] == "wait" else "wait"
            for name, action in (("opposite", opposite), ("parent_action", "normal")):
                model.fork = (q["day_index"] * 48 + i, decision["ids"], action)
                try:
                    days = rollout(model, cfg, dates, q, seed, Path(tmp), name)
                finally:
                    model.fork = None
                row[name] = (
                    fork_result(chosen, days, i, decision)
                    if days
                    else dict(matched=False, attributable=False, error="incomplete")
                )
        rows.append(row)
    return rows


def selection(rows):
    valid = [r for r in rows if r["matched"]]
    totals = {k: sum(r[k] for r in valid) for k in ("cost", "high_out", "pv_in")}
    return len(valid), min(totals["high_out"], totals["pv_in"]) > EPS, totals["cost"]


def fit_rank(rows, schema):
    if schema == SCHEMA:
        return selection(rows)
    if schema != SOLAR_SCHEMA:
        raise ValueError("unknown task timing fit")
    valid = [r for r in rows if r["matched"]]
    profitable = all(sum(r[k] for r in valid) > EPS for k in ("bill", "cost", "high_out"))
    return len(valid), profitable, sum(r["pv_in"] for r in valid)


def fit_policy(model, cfg, folder, spec):
    settings = spec["search"]
    src, reg, _ = registered("R6")
    fit = {i: [] for i in range(len(settings))}
    for off in FIT:
        dates, q = opening(src, reg, off)
        with TemporaryDirectory(dir=folder) as tmp:
            model.timing_setting.zero_()
            args = (cfg, dates, q, 202610, Path(tmp))
            before = trajectory(model, *args, "base")
            for i, setting in enumerate(settings):
                model.timing_setting.copy_(torch.tensor(setting, dtype=torch.float64))
                after = rollout(model, *args, f"fit{i}")
                r = window(before, after) if after else dict(matched=False)
                fit[i].append(dict(offset=off, **r))
        atomic_json(folder / "fit.json", fit)
        print(f"fit {off}", flush=True)
    idx = max(fit, key=lambda i: fit_rank(fit[i], spec["schema"]))
    setting = torch.tensor(settings[idx], dtype=torch.float64)
    model.timing_setting.copy_(setting)
    checkpoint = folder / "candidate.pt"
    save_checkpoint(
        checkpoint,
        dict(
            schema=spec["schema"],
            binding=digest(spec),
            policy=model.state_dict(),
            search=settings,
            index=idx,
            fit_sha256=sha(folder / "fit.json"),
        ),
    )


def fit_and_check(model, cfg, folder, spec, fitted_run=None):
    src, reg, _ = registered("R6")
    settings = spec["search"]
    if fitted_run is None:
        fit_policy(model, cfg, folder, spec)
    else:
        for name in ("fit.json", "candidate.pt"):
            shutil.copyfile(fitted_run / name, folder / name)
    ck = read_checkpoint(folder / "candidate.pt")
    fit = json.loads((folder / "fit.json").read_text())
    if any([r["offset"] for r in fit[str(i)]] != list(FIT) for i in range(len(settings))):
        raise ValueError("incomplete fit calendar")
    idx = max(range(len(settings)), key=lambda i: fit_rank(fit[str(i)], spec["schema"]))
    setting = torch.tensor(settings[idx], dtype=torch.float64)
    if (
        ck["schema"] != spec["schema"]
        or ck["binding"] != digest(spec)
        or ck["index"] != idx
        or ck["fit_sha256"] != sha(folder / "fit.json")
        or not torch.equal(ck["policy"]["timing_setting"], setting)
    ):
        raise ValueError("fitted checkpoint or registration changed")
    model = TaskTimingPolicy(solar_backlog=spec["schema"] == SOLAR_SCHEMA)
    model.load_state_dict(ck["policy"], strict=True)
    if (
        policy_state_hash({k: v for k, v in model.state_dict().items() if k != "timing_setting"})
        != spec["parent"]
    ):
        raise ValueError("compute or storage parameters changed")
    rows, forks = [], []
    for off in spec["check"]:
        dates, q = opening(src, reg, off)
        for seed in spec["noise"]:
            args = (cfg, dates, q, seed, folder)
            model.timing_setting.zero_()
            before = trajectory(model, *args, f"base_{off}_{seed}")
            model.timing_setting.copy_(setting)
            tag = f"candidate_{off}_{seed}"
            after = rollout(model, *args, tag)
            row = window(before, after) if after else dict(matched=False)
            rows.append(dict(offset=off, seed=seed, **row))
            if seed == spec["noise"][0] and row["matched"]:
                # Read back the persisted chosen trajectory before generating its two alternatives.
                saved = read_days(folder, tag)
                if digest(steps(saved)) != digest(steps(after)):
                    raise ValueError("saved trajectory differs")
                forks.extend(
                    dict(offset=off, seed=seed, **r)
                    for r in probe(model, cfg, dates, q, seed, folder, saved)
                )
        atomic_json(folder / "windows.json", rows)
        atomic_json(folder / "forks.json", forks)
        print(f"checked {off}", flush=True)
    return idx, rows, forks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fitted-run", type=Path)
    ap.add_argument("--solar-backlog", action="store_true")
    args = ap.parse_args()
    check, noise, settings, schema = (
        (SOLAR_CHECK, SOLAR_NOISE, SOLAR_SETTINGS, SOLAR_SCHEMA)
        if args.solar_backlog
        else (CHECK, NOISE, SETTINGS, SCHEMA)
    )
    torch.set_num_threads(1)
    archive = Archive(args.source)
    parent = load_fixed_compute_policy(args.gate)
    parent_hash = policy_state_hash(parent.state_dict())
    proof = json.loads((ROOT / "docs/research/2026-11-20-compute-only-fit.json").read_text())
    if parent_hash != proof["frozen_reload"]["policy_sha256"]:
        raise ValueError("unexpected frozen parent")
    if {o + i for o in FIT for i in range(6)} & {o + i for o in check for i in range(6)}:
        raise ValueError("overlapping calendars")
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    spec = dict(
        schema=schema,
        parent=parent_hash,
        fit=FIT,
        check=check,
        fit_seed=202610,
        noise=noise,
        search=settings,
        split="train",
        mask="reference actual six-day grid and spill",
    )
    common = dict(
        config=spec,
        seed=0,
        base_dir=str(ROOT / "runs"),
        data_hash=MODEL_SHA,
        scenario_hash=archive.spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        command=shlex.join(["python", "-m", "scripts.train_task_timing_value", *sys.argv[1:]]),
    )
    write_run(args.run, metrics=pd.DataFrame(), report={}, status="running", **common)
    try:
        model = TaskTimingPolicy(solar_backlog=args.solar_backlog)
        model.load_state_dict(dict(parent.state_dict(), timing_setting=model.timing_setting))
        idx, rows, forks = fit_and_check(
            model, archive.spec["config"], folder, spec, args.fitted_run
        )
        valid = [r for r in rows if r["matched"]]
        dates = [
            {
                k: float(np.mean([r[k] for r in valid if r["offset"] == o]))
                for k in ("cost", "bill", "high_out", "pv_in", "carbon", "spill", "grid")
            }
            for o in check
            if sum(r["offset"] == o for r in valid) == len(noise)
        ]
        lower = (
            {
                k: float(
                    np.quantile(
                        np.random.default_rng(916)
                        .choice([d[k] for d in dates], (20000, len(dates)))
                        .mean(1),
                        0.05,
                    )
                )
                for k in dates[0]
            }
            if dates
            else {}
        )
        demonstrations = {
            k: sum(
                r["kind"] == k
                and all(
                    r.get(a, {}).get("attributable", False) for a in ("opposite", "parent_action")
                )
                for r in forks
            )
            for k in ("price", "surplus")
        }

        def battery(arm):
            def total(k):
                return sum(r[arm][k] for r in valid)

            return (
                dict(
                    uptake=total("stored") / total("available"),
                    coverage=total("discharge") / total("deficit"),
                    voluntary=total("voluntary"),
                )
                if valid
                else {}
            )

        a, b = battery("parent"), battery("candidate")
        battery_ok = bool(
            valid
            and b["uptake"] + 0.01 >= a["uptake"]
            and b["coverage"] + 0.01 >= a["coverage"]
            and b["voluntary"] <= a["voluntary"] + 1e-7
        )
        report = dict(
            setting=settings[idx],
            matched=len(valid),
            groups=len(rows),
            date_means=dates,
            lower95=lower,
            battery_parent=a,
            battery_candidate=b,
            battery_ok=battery_ok,
            demonstrations=demonstrations,
            adopt=bool(
                len(valid) == len(rows)
                and battery_ok
                and all(demonstrations.values())
                and all(lower[k] > 0 for k in ("cost", "bill", "high_out", "pv_in", "carbon"))
            ),
            sha256={
                n: sha(folder / n)
                for n in ("candidate.pt", "windows.json", "forks.json", "fit.json")
            },
        )
        write_run(
            args.run,
            metrics=pd.DataFrame(
                [
                    {
                        k: r[k]
                        for k in ("offset", "seed", "high_out", "pv_in", "bill", "cost", "carbon")
                    }
                    for r in valid
                ]
            ),
            report=report,
            **common,
        )
    except BaseException as exc:
        write_run(
            args.run,
            metrics=pd.DataFrame(),
            report=dict(error=str(exc)),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
