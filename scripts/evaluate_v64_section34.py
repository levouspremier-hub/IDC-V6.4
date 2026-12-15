"""Six-day ablation and forecast stress replays on the two registered test calendars."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.joint_rolling_milp import RollingMILP
from evaluation.research_dispatch import ResearchReference
from evaluation.v64_forecast_stress import (
    CommittedPolicy,
    UnsettledRule,
    perturb,
    settle_at_real_price,
)
from runs.writer import write_run
from safe_rl_v2.v64_joint import JointActor, JointController
from scenario.research_grid_pv import transform_input
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import controlled_rollout
from scripts.ranked_experiment import atomic_json, digest, replay_calendar
from scripts.recover_v64_section34_seed0 import RECOVERY, result_run_name
from scripts.test_frozen_v64_calendar import (
    ROOT,
    SPEC,
    blind_loader,
    historical_loader,
    model,
    pair,
)
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import trajectory
from scripts.train_v64_ablation import DESIGN
from scripts.v64_inputs import load

DES = json.loads(DESIGN.read_text())


def calendar(year):
    path = SPEC if year == 2024 else SPEC.with_name("v64-blind-2025.json")
    spec = json.loads(path.read_text())
    if year == 2025:
        spec["start_days"] = [
            (pd.Timestamp(d) - pd.Timestamp(spec["history_start"])).days
            for d in spec["start_dates"]
        ]
    spec.update(json.loads(SPEC.with_name("v64-three-seed-test.json").read_text()))
    dates = [i * 48 for s in spec["start_days"] for i in range(s, s + 6)]
    raw = historical_loader(spec, dates) if year == 2024 else blind_loader(ROOT, path, spec, dates)
    return spec, dates, lru_cache(maxsize=len(dates))(raw)


def ablated(seed, spec):
    run = ROOT / "runs" / result_run_name(seed)
    reg = json.loads((run / "registration.json").read_text())
    final = json.loads((run / "complete.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if (
        reg["seed"] != seed
        or reg["run"] != run.name
        or (
            seed == 0
            and (
                reg.get("recovery") != RECOVERY
                or reg["early_executor_windows"] != RECOVERY["revised_executor_from_window"]
            )
        )
        or reg["spill_cost_sgd_kwh"] != 0
        or reg["design_sha"] != sha(DESIGN)
        or final["steps"] != spec["complete_steps"]
        or manifest["status"] != "success"
        or final["checkpoint_sha"] != sha(run / "boundary.pt")
    ):
        raise ValueError("Incomplete or changed ablation")
    ck = read_checkpoint(run / "boundary.pt")
    if (
        ck["binding"] != digest(reg)
        or ck["cursor"] * 192 != final["steps"]
        or ck["initial_sha"] != reg["initial_sha"]
    ):
        raise ValueError("Ablation checkpoint differs from registration")
    actor = JointActor()
    actor.load_state_dict(ck["actor"])
    return JointController(actor.eval(), spec["execution_seed"], nameplate=60)


def errors(day):
    d = transform_input(day, "pv60_surplus", split=day.split)
    f = d.causal_forecasts
    pv = np.asarray(d.local_pv_kw)
    pred = np.asarray(f["pv_forecast"])
    solar = np.abs(pv - pred)
    tariff = np.abs(np.asarray(d.price_sgd_per_kwh) - f["price_forecast"])
    light = pv > 0.05  # scoring only, never used to generate forecasts
    return dict(
        pv_abs_kw=float(solar.sum()),
        price_abs=float(tariff.sum()),
        daylight_abs_kw=float(solar[light].sum()),
        light_slots=int(light.sum()),
        slots=len(pv),
    )


def controller(arm, level, spec):
    if arm.startswith("abl"):
        return ablated(int(arm[-1]), spec)
    if arm == "joint_rule" and level == "unsettled":
        return UnsettledRule("joint_rule")
    c = RollingMILP() if arm == "milp" else model(arm, spec)
    return CommittedPolicy(c) if level == "unsettled" else c


def verify_meter(row, reference):
    for key, value in row.items():
        target = reference[key]
        same = abs(value - target) <= 1e-8 if isinstance(value, float) else value == target
        if not same:
            raise ValueError(
                f"Published meter drift: {row['date']} {row['arm']} {key}: {value} vs {target}"
            )


def run_window(cfg, spec, year, start, level, rep, dates, queue, loader, archive, work, arms):
    window = list(range(start * 48, (start + 6) * 48, 48))
    exposures = {}
    adjusted = {}
    for pos, origin in enumerate(window[:4]):
        day = loader(origin)
        if level not in ("base", "ablation", "unsettled"):
            day, receipt = perturb(day, origin, DES["levels"][level], (year, start, rep, pos), DES)
            exposures[str(origin)] = receipt
        adjusted[origin] = day

    def inputs(origin):
        if origin not in window:
            raise ValueError("Input outside the registered six-day window")
        return adjusted[origin] if origin in adjusted else loader(origin)

    stats = pd.DataFrame([errors(d) for d in adjusted.values()]).sum().to_dict()
    old = json.loads((archive / f"window_{start:02}.json").read_text())
    anchors = {r["arm"]: r for r in old["records"]}
    if anchors["joint0"]["queue_sha"] != digest(queue):
        raise ValueError("Incorrect shared opening queue")
    rows = []
    comparisons = []
    outcomes = {}
    solver_status_counts = {}
    with (
        # Task IDs use the queue's position in the complete registered calendar.
        replay_calendar(spec["split"], dates, inputs),
        torch.no_grad(),
        settle_at_real_price() if level == "unsettled" else nullcontext(),
    ):
        for arm in arms:
            ctrl = controller(arm, level, spec)
            run = trajectory if arm == "joint_rule" else controlled_rollout
            ds = run(ctrl, cfg, window, queue, spec["execution_seed"], work, arm)
            if arm == "milp":
                solver_status_counts = dict(Counter(ctrl.statuses))
                if sum(solver_status_counts.values()) != 192:
                    raise ValueError("Incomplete rolling solver status history")
            row = dict(
                start=start,
                date=loader(window[0]).start[:10],
                arm=arm,
                queue_sha=digest(queue),
                **totals(ds),
            )
            if level in ("base", "ablation") and arm in anchors:
                verify_meter(row, anchors[arm])
            if level == "base" and arm == "milp":
                prior = ROOT / "runs" / f"v64_joint_milp_{year}_dec05a" / f"window_{start:02}.json"
                m = next(r for r in json.loads(prior.read_text())["records"] if r["arm"] == "milp")
                verify_meter(row, m)
            row["terminal_kwh"] = [ds[i]["inventory"]["final_energy_kwh"] for i in (3, 5)]
            if not np.allclose(row["terminal_kwh"], 50, atol=1e-6, rtol=0):
                raise ValueError("Unmatched physical inventory")
            rows.append(row)
            outcomes[arm] = ds
        for seed in DES["seeds"]:
            cand = f"joint{seed}"
            refs = [f"abl{seed}"] if level == "ablation" else ["joint_rule", "milp"]
            for ref in refs:
                if ref in outcomes and cand in outcomes:
                    comparisons.append(
                        dict(seed=seed, reference=ref, **pair(outcomes[ref], outcomes[cand]))
                    )
    return dict(
        year=year,
        start=start,
        level=level,
        repeat=rep,
        forecast_errors=stats,
        solver_status_counts=solver_status_counts,
        receipts=exposures,
        records=rows,
        pairs=comparisons,
    )


def scenarios(phase):
    if phase == "ablation":
        return [("ablation", 0)]
    return [
        (key, repeat)
        for key in DES["levels"]
        for repeat in ([0] if key in ("base", "unsettled") else DES["replicates"])
    ]


def window_openings(spec, dates, loader, cfg, work, starts):
    queue = mixed_queue(dates[0])
    openings = {}
    with replay_calendar(spec["split"], dates, loader):
        for start in starts:
            openings[start] = queue
            if start != starts[-1]:
                window = list(range(start * 48, (start + 6) * 48, 48))
                _, _, _, queue = sequence(
                    ResearchReference("fixed"),
                    cfg,
                    None,
                    window,
                    work,
                    "opening",
                    queue=queue,
                    persist=False,
                )
    return openings


@lru_cache(maxsize=1)
def worker_inputs(year):
    torch.set_num_threads(1)
    return load("train")["scenario"], *calendar(year)


def replay_packet(year, start, level, rep, queue, arms):
    cfg, spec, dates, loader = worker_inputs(year)
    archive = ROOT / "runs" / f"v64_three_seed_{year}_20261205"
    with TemporaryDirectory() as tmp:
        return run_window(
            cfg, spec, year, start, level, rep, dates, queue, loader, archive, Path(tmp), arms
        )


def fill_packets(root, year, conditions, openings, arms, workers):
    # Submit every date's original forecasts first, so archived meters are checked early.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = {}
        for level, rep in conditions:
            for start, queue in openings.items():
                target = root / f"{start:02}_{level}_{rep}.json"
                if not target.exists():
                    job = pool.submit(replay_packet, year, start, level, rep, queue, arms)
                    jobs[job] = target
        try:
            for job in as_completed(jobs):
                target = jobs[job]
                packet = job.result()
                atomic_json(target, packet)
                print(year, target.name, len(packet["records"]), flush=True)
        except BaseException:
            for pending in jobs:
                pending.cancel()
            raise


def run_year(year, phase, smoke=False, workers=1):
    torch.set_num_threads(1)
    spec, dates, loader = calendar(year)
    cfg = load("train")["scenario"]
    archive = ROOT / "runs" / f"v64_three_seed_{year}_20261205"
    previous = json.loads((archive / "registration.json").read_text())
    inputs = {str(d): loader(d).provenance_hash for d in dates}
    if inputs != previous["input_provenance"] or digest(cfg) != previous["scenario_hash"]:
        raise ValueError("Registered physical inputs changed")
    arms = ["joint0", "joint1", "joint2"] + (
        ["abl0", "abl1", "abl2"] if phase == "ablation" else ["joint_rule", "milp"]
    )
    root = ROOT / "runs" / f"v64_section34_{phase}_{year}"
    design = dict(
        year=year,
        phase=phase,
        design=DES,
        design_sha=sha(DESIGN),
        arms=arms,
        reports=previous["checkpoint_sha256"],
        input_provenance=inputs,
        scenario_hash=digest(cfg),
        source={
            name: sha(ROOT / name)
            for name in ("scripts/evaluate_v64_section34.py", "evaluation/v64_forecast_stress.py")
        },
    )
    if phase == "ablation":
        design["seed0_recovery"] = RECOVERY
        design["ablation_checksums"] = {
            s: sha(ROOT / "runs" / result_run_name(s) / "boundary.pt") for s in DES["seeds"]
        }
    if not smoke:
        root.mkdir(exist_ok=True)
        reg = root / "registration.json"
        if reg.exists() and digest(json.loads(reg.read_text())) != digest(design):
            raise ValueError("Resume registration changed")
        if not reg.exists():
            atomic_json(reg, design)
        if (root / "manifest.json").exists() and json.loads((root / "manifest.json").read_text())[
            "status"
        ] == "success":
            return
    stats = []
    pairs = []
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        starts = spec["start_days"][:1] if smoke else spec["start_days"]
        conditions = (
            [("base", 0), ("unsettled", 0), ("joint_high", 0)] if smoke else scenarios(phase)
        )
        openings = window_openings(spec, dates, loader, cfg, work, starts)
        if workers > 1 and not smoke:
            fill_packets(root, year, conditions, openings, arms, workers)
        for start, queue in openings.items():
            for level, rep in conditions:
                path = root / f"{start:02}_{level}_{rep}.json"
                if not smoke and path.exists():
                    packet = json.loads(path.read_text())
                else:
                    packet = run_window(
                        cfg,
                        spec,
                        year,
                        start,
                        level,
                        rep,
                        dates,
                        queue,
                        loader,
                        archive,
                        work,
                        arms,
                    )
                    if not smoke:
                        atomic_json(path, packet)
                if (
                    [r["arm"] for r in packet["records"]] != arms
                    or packet["year"] != year
                    or any(r["queue_sha"] != digest(queue) for r in packet["records"])
                    or packet["start"] != start
                    or packet["level"] != level
                    or packet["repeat"] != rep
                ):
                    raise ValueError("Incomplete window receipt")
                stats.extend(
                    dict(year=year, level=level, repeat=rep, **r) for r in packet["records"]
                )
                pairs.extend(
                    dict(start=start, level=level, repeat=rep, **r) for r in packet["pairs"]
                )
                print(year, start, level, rep, len(packet["records"]), flush=True)
            if smoke:
                return
    write_run(
        root.name,
        config=design,
        metrics=pd.DataFrame(stats),
        report=dict(completed=len(stats), pairs=pairs),
        data_hash=digest(inputs),
        scenario_hash=digest(cfg),
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        seed=spec["execution_seed"],
        command=f"python -m scripts.evaluate_v64_section34 --phase {phase} --year {year} --workers {workers}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("forecast", "ablation"), required=True)
    parser.add_argument("--year", type=int, choices=(2024, 2025), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run_year(args.year, args.phase, args.smoke, args.workers)
