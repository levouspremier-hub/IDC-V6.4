"""Audit final workload against metered supply; compare frozen policies at equal forecast length."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from envs.ranked_env import RankedEnv
from evaluation.joint_rolling_milp import RollingMILP
from safe_rl_v2.ranked_policy import completion_slack
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import controlled_rollout
from scripts.evaluate_v64_section34 import calendar, verify_meter, window_openings
from scripts.report_v64_three_seed import PANELS
from scripts.ranked_experiment import Episode, atomic_json, digest, replay_calendar
from scripts.test_frozen_v64_calendar import ROOT, SPEC, model, pair
from scripts.train_task_opportunity_head import trajectory
from scripts.v64_inputs import load

ARMS = (
    ["joint_rule", "milp"]
    + [f"{arm}{s}" for arm in ("joint", "battery", "zero", "short") for s in range(3)]
    + ["rule12"]
)
TOL = 1e-7


@lru_cache(maxsize=2)
def inputs(year, rebuilt):
    torch.set_num_threads(1)
    if year != 2024 or rebuilt is None:
        return calendar(year)
    spec = json.loads(SPEC.read_text())
    spec.update(json.loads(SPEC.with_name("v64-three-seed-test.json").read_text()))
    dates = [i * 48 for s in spec["start_days"] for i in range(s, s + 6)]

    @lru_cache(maxsize=len(dates))
    def read(origin):
        from scenario.env_injection import _provenance_hash

        inp = pickle.loads((rebuilt / f"{origin}.pkl").read_bytes())
        if (
            inp.split != "test"
            or inp.local_origin != origin
            or _provenance_hash(inp) != inp.provenance_hash
        ):
            raise ValueError("Invalid test input")
        return inp

    return spec, dates, read


def audit(start, year, queue, rebuilt, dst):
    spec, dates, loader = inputs(year, rebuilt)
    slot_dates = [i * 48 for i in range(start, start + 6)]
    archive = ROOT / "runs" / f"v64_three_seed_{year}_20261205"
    old = json.loads((archive / f"window_{start:02}.json").read_text())
    early = json.loads((ROOT / "runs" / PANELS[year] / f"window_{start:02}.json").read_text())
    anchor = {r["arm"]: r for r in early["records"] + old["records"]}
    old_m = ROOT / "runs" / f"v64_joint_milp_{year}_dec05a" / f"window_{start:02}.json"
    anchor["milp"] = next(r for r in json.loads(old_m.read_text())["records"] if r["arm"] == "milp")
    if digest(queue) != anchor["joint0"]["queue_sha"]:
        raise ValueError(f"Opening queue mismatch on {year}/{start}")
    cfg = load("train")["scenario"]
    original = RankedEnv.step
    results, paired, limited_runs = [], [], {}
    date = anchor["joint0"]["date"]
    condition = {}
    with (
        TemporaryDirectory() as tmp,
        replay_calendar(spec["split"], dates, loader),
        torch.no_grad(),
    ):
        for arm in ARMS:
            short = arm.startswith("short")
            limited = short or arm == "rule12"
            base = "joint" + arm[-1] if short else ("joint_rule" if arm == "rule12" else arm)
            ctrl = RollingMILP() if arm == "milp" else model(base, spec)
            choose = Episode.choose

            def visible(env, obs):
                if limited and env.policy is ctrl:
                    env.forecast_cutoff = min(12, env.forecast_cutoff)
                return choose(env, obs)

            slot = []

            def metered(env, *args, **kwargs):
                t = env.current_step
                if not slot and not condition:
                    # Both quantities are available at the first decision before dispatch.
                    condition["forecast_spare_kwh"] = float(
                        0.5 * np.maximum(np.asarray(env.pv_forecast_t[:48]) - 24.51, 0.0).sum()
                    )
                    condition["flexible_work"] = float(
                        sum(
                            j.remaining_work
                            for j in env.candidates()
                            if j.response_mode == "deferrable"
                            and completion_slack(j, env.task_step) >= 1 - 1e-9
                        )
                    )
                result = original(env, *args, **kwargs)
                info = result[-1]
                m = env.model
                useful = np.asarray(env.useful_by_group)
                occupied = useful + env.restore_by_group
                loads = env.base_load + occupied / (m.C_server * env.delta_t_hours)
                if np.min(loads) < -1e-8 or np.max(loads) > 1 + 1e-8:
                    raise ValueError("Group load outside physical interval")
                it = (
                    m.P_idle + (m.P_max - m.P_idle) * (2 * loads - loads**m.k)
                ).sum() + m.delta_P_loss
                cop = max(
                    0.1, m.alpha * (m.T_target - env.T_amb[t]) + m.beta * loads.mean() + m.gamma
                )
                required = (it + it / cop + m.P_others) / 1000
                gap = required - info["P_IDC_served_kW"]
                work_gap = abs(useful.sum() - sum(info["served_task_work"].values()))
                if limited and len(slot) < 192:
                    seen = env.reference_diagnostic["forecast_end"] - t
                    if seen != min(12, 48 - t):
                        raise ValueError("Forecast window mismatch")
                slot.append(
                    (
                        gap,
                        work_gap,
                        info["bess_charge_power_kW"] * 0.5,
                        info["bess_discharge_power_kW"] * 0.5,
                    )
                )
                return result

            run = trajectory if base == "joint_rule" else controlled_rollout
            with patch.object(RankedEnv, "step", metered), patch.object(Episode, "choose", visible):
                ds = run(ctrl, cfg, slot_dates, queue, spec["execution_seed"], Path(tmp), arm)
            raw = dict(start=start, date=date, arm=base, queue_sha=digest(queue), **totals(ds))
            prior = anchor.get(arm)
            matches = None
            if prior:
                if arm != "milp":
                    verify_meter(raw, prior)
                    matches = True
                else:
                    if any(
                        raw[k] != prior[k] for k in ("start", "date", "queue_sha", "due", "missed")
                    ):
                        raise ValueError(f"Rolling MILP service or opening differs: {date}")
                    matches = all(
                        abs(raw[k] - prior[k]) <= 1e-8
                        for k in (
                            "bill",
                            "wear_bill",
                            "site",
                            "grid",
                            "spill",
                            "work",
                            "direct",
                            "carbon",
                            "high",
                            "low",
                            "middle",
                            "high_grid",
                            "low_grid",
                            "middle_grid",
                            "high_bill",
                            "low_bill",
                            "middle_bill",
                            "solar_charge",
                            "pv",
                        )
                    )
            raw.update(
                archived_bill=None if prior is None else prior["bill"], matched_archive=matches
            )
            endpoints = [ds[i]["inventory"]["final_energy_kwh"] for i in (3, 5)]
            if len(slot) != 288 or max(abs(v - 50) for v in endpoints) > 1e-6:
                raise ValueError("Incomplete settlement")
            gaps, work_err, charge, discharge = np.array(slot).T
            raw.update(
                arm=arm,
                year=year,
                slots=len(slot),
                gap_kw=float(gaps.max()),
                residual_kw=float(abs(gaps).max()),
                unserved_kwh=float(np.maximum(0, gaps).sum() * 0.5),
                group_work_error=float(work_err.max()),
                charge_kwh=float(charge.sum()),
                discharge_kwh=float(discharge.sum()),
                end_kwh=endpoints,
            )
            raw["passed_supply"] = raw["residual_kw"] <= TOL and raw["group_work_error"] <= TOL
            results.append(raw)
            print(date, arm, round(raw["bill"], 4), flush=True)
            if short:
                limited_runs[arm] = ds
            if arm == "rule12":
                paired.extend(
                    dict(year=year, date=date, arm=k, **pair(ds, v))
                    for k, v in limited_runs.items()
                )
    out = dict(
        year=year, start=start, date=date, condition=condition, results=results, pairs=paired
    )
    atomic_json(dst / f"{year}-{start:02}.json", out)
    return date


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--year", type=int, choices=(2024, 2025), required=True)
    ap.add_argument("--rebuilt-2024", type=Path)
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    spec, dates, reader = inputs(args.year, args.rebuilt_2024)
    old_reg = json.loads(
        (ROOT / "runs" / f"v64_three_seed_{args.year}_20261205" / "registration.json").read_text()
    )
    hashes = {str(o): reader(o).provenance_hash for o in dates}
    if not args.rebuilt_2024 and hashes != old_reg["input_provenance"]:
        raise ValueError("Different input provenance")
    binding = dict(
        year=args.year,
        code=__import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoints=spec["checkpoint_sha256"],
        input_provenance=hashes,
        original_hashes=old_reg["input_provenance"],
        original_scenario=old_reg["scenario_hash"],
        same_input_hashes=hashes == old_reg["input_provenance"],
        tolerance=TOL,
        arms=ARMS,
        starts=spec["start_days"],
    )
    manifest = out / f"registration-{args.year}.json"
    if manifest.exists() and json.loads(manifest.read_text()) != binding:
        raise ValueError("Existing run has different registration")
    atomic_json(manifest, binding)
    with TemporaryDirectory() as tmp:
        openings = window_openings(
            spec, dates, reader, load("train")["scenario"], Path(tmp), spec["start_days"]
        )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(audit, s, args.year, q, args.rebuilt_2024, out)
            for s, q in openings.items()
            if not (out / f"{args.year}-{s:02}.json").exists()
        ]
        for job in as_completed(jobs):
            if job.exception():
                print(repr(job.exception()), flush=True)
                for future in jobs:
                    future.cancel()
            print("Verified", job.result(), flush=True)


if __name__ == "__main__":
    main()
