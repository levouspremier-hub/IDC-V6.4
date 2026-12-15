"""Run the frozen, same-information rolling-MILP comparison on the registered calendar."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import pandas as pd
import scipy
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.joint_rolling_milp import SOLVER, RollingMILP
from evaluation.research_dispatch import ResearchReference
from runs.writer import write_run
from scripts.audit_grid_pv_training import sha
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import controlled_rollout
from scripts.ranked_experiment import atomic_json, digest, replay_calendar
from scripts.ranked_train_inputs import ROOT
from scripts.test_frozen_v64_calendar import SPEC, blind_loader, historical_loader, model, pair
from scripts.train_grid_pv_control import sequence
from scripts.v64_inputs import load


@contextmanager
def controller_clock(policy, ms):
    """Time forecast/action and all policy-owned service and placement calls, per active slot."""
    original = {}
    for name in ("act_env", "schedule_task", "placement", "place_purchased_work"):
        original[name] = getattr(policy, name)
    depth = 0

    def measured(fn, *args):
        nonlocal depth
        outer = depth == 0
        depth += 1
        tic = perf_counter_ns()
        try:
            return fn(*args)
        finally:
            if outer:
                ms[-1] += (perf_counter_ns() - tic) / 1e6
            depth -= 1

    def act(env, state):
        ms.append(0.0)
        return measured(original["act_env"], env, state)

    def schedule(env, *args):
        result = measured(original["schedule_task"], env, *args)
        choose = env.choose_metered_service
        env.choose_metered_service = lambda *a: measured(choose, *a)
        return result

    policy.act_env, policy.schedule_task = act, schedule
    for name in ("placement", "place_purchased_work"):
        setattr(policy, name, lambda *args, fn=original[name]: measured(fn, *args))
    try:
        yield
    finally:
        for name in original:
            delattr(policy, name)


def run_year(year, tag):
    spec_file = SPEC if year == 2024 else SPEC.with_name("v64-blind-2025.json")
    spec = json.loads(spec_file.read_text())
    if year == 2025:
        spec["start_days"] = [
            (pd.Timestamp(d) - pd.Timestamp(spec["history_start"])).days
            for d in spec["start_dates"]
        ]
    spec.update(json.loads(SPEC.with_name("v64-three-seed-test.json").read_text()))
    seeds = spec["seeds"]
    arms = ["milp"] + [f"joint{s}" for s in seeds]
    spec.update(
        run=f"v64_joint_milp_{year}_{tag}",
        arms=arms,
        solver=SOLVER,
        scipy=scipy.__version__,
        solver_source=sha(ROOT / "evaluation/joint_rolling_milp.py"),
        runner_source=sha(Path(__file__)),
        literature_doi="10.1016/j.suscom.2026.101429",
        time_metric="Per active half hour: policy forecast, decisions, service callback and policy placement; exclude common simulator, settlement and initialization. CPU wall ms.",
    )
    folder = ROOT / "runs" / spec["run"]
    folder.mkdir(exist_ok=False)
    starts = spec["start_days"]
    dates = [day * 48 for start in starts for day in range(start, start + 6)]
    loader = (
        historical_loader(spec, dates)
        if year == 2024
        else blind_loader(ROOT, spec_file, spec, dates)
    )
    cfg = load("train")["scenario"]
    spec.update(
        input_provenance={str(d): loader(d).provenance_hash for d in dates},
        scenario_hash=digest(cfg),
    )
    archive = ROOT / "runs" / f"v64_three_seed_{year}_20261205"
    old_spec = json.loads((archive / "registration.json").read_text())
    if any(
        old_spec[key] != spec[key]
        for key in ("input_provenance", "scenario_hash", "execution_seed", "checkpoint_sha256")
    ):
        raise ValueError("Changed reference calendar, plant or policy")
    atomic_json(folder / "registration.json", spec)
    controllers = {arm: RollingMILP() if arm == "milp" else model(arm, spec) for arm in arms}
    q = mixed_queue(dates[0])
    records, pairs, failures = [], [], []
    with replay_calendar(spec["split"], dates, loader), torch.no_grad():
        for start in starts:
            window = list(range(48 * start, 48 * (start + 6), 48))
            opening = digest(q)
            anchors = {
                r["arm"]: r
                for r in json.loads((archive / f"window_{start:02}.json").read_text())["records"]
            }
            if anchors["joint0"]["queue_sha"] != opening:
                raise ValueError("Opening queue differs from archived replay")
            day = loader(window[0]).start[:10]
            paths, rows, timings, comparisons = {}, [], {}, []
            for arm, ctrl in controllers.items():
                if arm == "milp":
                    ctrl.statuses.clear()
                timings[arm] = []
                try:
                    with (
                        TemporaryDirectory(dir=folder) as tmp,
                        controller_clock(ctrl, timings[arm]),
                    ):
                        ds = controlled_rollout(
                            ctrl, cfg, window, q, spec["execution_seed"], Path(tmp), arm
                        )
                    row = dict(start=start, date=day, arm=arm, queue_sha=opening, **totals(ds))
                except (RuntimeError, ValueError, AssertionError) as exc:
                    failures.append(dict(start=start, date=day, arm=arm, error=repr(exc)))
                    continue
                if arm != "milp" and anchors[arm] != row:
                    raise ValueError(f"Frozen policy replay drift: {arm}, {day}")
                if len(timings[arm]) != 192:
                    raise ValueError("Incomplete decision timing")
                paths[arm] = ds
                row["terminal_kwh"] = [ds[i]["inventory"]["final_energy_kwh"] for i in (3, 5)]
                rows.append(row)
            for seed in seeds:
                if "milp" in paths and f"joint{seed}" in paths:
                    comparisons.append(
                        dict(date=day, seed=seed, **pair(paths["milp"], paths[f"joint{seed}"]))
                    )
            records.extend(rows)
            pairs.extend(comparisons)
            statuses = Counter(controllers["milp"].statuses)
            atomic_json(
                folder / f"window_{start:02}.json",
                dict(
                    date=day,
                    records=rows,
                    pairs=comparisons,
                    decision_ms=timings,
                    status=sorted(statuses.items()),
                    failures=[r for r in failures if r["start"] == start],
                ),
            )
            print(
                f"{day}: trajectories {len(rows)}/4, paired {len(comparisons)}/3, solver {dict(statuses)}",
                flush=True,
            )
            if start != starts[-1]:
                _, _, _, q = sequence(
                    ResearchReference("fixed"),
                    cfg,
                    None,
                    window,
                    folder,
                    f"opening_{start}",
                    queue=q,
                    persist=False,
                )
    write_run(
        folder.name,
        config=spec,
        metrics=pd.DataFrame(records),
        report=dict(
            expected=4 * len(starts), completed=len(records), comparisons=pairs, failures=failures
        ),
        status="failed" if failures else "success",
        failure_classification="trajectory_failure" if failures else None,
        data_hash=digest(spec["input_provenance"]),
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        seed=spec["execution_seed"],
        command=f"python -m scripts.evaluate_v64_joint_milp --year {year} --tag {tag}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2024, 2025), required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if not args.tag.isalnum():
        parser.error("tag must be alphanumeric")
    torch.set_num_threads(1)
    run_year(args.year, args.tag)
