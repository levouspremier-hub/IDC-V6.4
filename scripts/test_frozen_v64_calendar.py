"""Frozen V6.4 policies and paired causal controls on the registered test dates."""

import argparse
import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.v64_joint import JointActor, JointController
from scenario.env_injection import _provenance_hash
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import controlled_rollout
from scripts.r6_task_windows import heldout_input, policy
from scripts.ranked_experiment import atomic_json, digest, replay_calendar
from scripts.ranked_train_inputs import ROOT
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import trajectory
from scripts.v64_inputs import bands, load, same_jobs, signature

SPEC = ROOT / "configs/experiments/v64-independent-test.json"
ARCHIVES = (
    "r6-task-autumn16/runs/task_autumn16",
    "r6-restore-exact16/runs/restore_fresh",
)


class FixedTaskBattery(JointController):
    """Keep battery inference and physical executor, serve eligible tasks greedily in EDF order."""

    def draw(self, name, x, ids, step, key):
        if name == "battery":
            return super().draw(name, x, ids, step, key)
        if name not in ("gate", "task"):
            raise ValueError(name)
        return dict(
            head=name,
            key=key,
            step=step,
            indices=ids,
            a_raw=len(ids) - 1,
            source="deterministic_full_service",
        )


def model(arm, spec):
    if arm == "joint_rule":
        return ResearchReference("joint_rule")
    if arm == "R6":
        ctrl = policy("R6")
        ctrl.precise_terminal_meter = True
        return ctrl
    seed = int(arm[-1])
    run = ROOT / "runs" / f"v64_fresh_joint_s{seed}_1m"
    zero = arm.startswith("zero")
    steps = 0 if zero else spec["complete_steps"]
    expected_sha = spec["zero_sha256" if zero else "checkpoint_sha256"][str(seed)]
    path = run / f"stage_{steps}.pt"
    reg = json.loads((run / "registration.json").read_text())
    ck = read_checkpoint(path)
    if (
        sha(path) != expected_sha
        or reg["seed"] != seed
        or digest(reg) != ck["binding"]
        or ck["cursor"] * 192 != steps
    ):
        raise ValueError("test checkpoint does not match registration")
    actor = JointActor()
    actor.load_state_dict(ck["actor"])
    cls = FixedTaskBattery if arm.startswith("battery") else JointController
    return cls(actor.eval(), spec["execution_seed"], nameplate=60)


def pair(reference, candidate):
    base, cur = readings(reference), readings(candidate)
    high_grid, spill = map(np.asarray, bands(reference))
    low_grid = base["low"] & (base["grid"] > 1e-7)
    direct = cur["direct"] - base["direct"]
    work = cur["work"] - base["work"]
    ref = signature(reference)
    matched = same_jobs(ref, candidate)
    mismatch = {}
    if not matched:
        cur_jobs = signature(candidate)
        job_delta = [
            abs(ref["work"].get(k, 0.0) - cur_jobs["work"].get(k, 0.0))
            for k in ref["work"].keys() | cur_jobs["work"].keys()
        ]
        mismatch = dict(
            pending_equal=ref["pending"] == cur_jobs["pending"],
            different_jobs=sum(d > 1e-7 for d in job_delta),
            maximum_job_difference=max(job_delta, default=0.0),
            reference_due=ref["due"],
            reference_on_time=ref["on_time"],
            candidate_due=cur_jobs["due"],
            candidate_on_time=cur_jobs["on_time"],
        )
    return dict(
        matched=matched,
        mismatch=mismatch,
        work_in_ref_spill_delta=float(work[spill].sum()),
        direct_pv_in_ref_spill_delta=float(direct[spill].sum()),
        work_in_ref_high_grid_delta=float(work[high_grid].sum()),
        work_in_ref_low_grid_delta=float(work[low_grid].sum()),
    )


def historical_loader(spec, dates):
    sources = {}
    for name, expected in zip(ARCHIVES, spec["input_index_sha256"], strict=True):
        archive = ROOT.parent / name
        index = archive / "verified_inputs/inputs.json"
        if sha(index) != expected:
            raise ValueError("heldout input index changed")
        for origin in json.loads(index.read_text()):
            if int(origin) in sources:
                raise ValueError("duplicate input")
            sources[int(origin)] = archive
    if sorted(sources) != dates:
        raise ValueError("test dates differ from signed archives")

    def input_for(origin):
        return heldout_input(origin, sources[origin], spec["split"])

    return input_for


def blind_loader(root, spec_path, spec, dates):
    dataset = root / "runs/v64_blind_inputs25"
    receipt = json.loads((root / "docs/research/2026-12-04-v64-blind-data.json").read_text())
    if sha(spec_path) != receipt["spec"] or sha(dataset / "inputs.json") != receipt["sha_inputs"]:
        raise ValueError("blind dataset or registration changed")
    entries = json.loads((dataset / "inputs.json").read_text())
    if sorted(map(int, entries)) != dates:
        raise ValueError("registered dates differ from the blind index")
    epoch = pd.Timestamp("2024-01-01", tz=spec["timezone"])
    history = pd.Timestamp(spec["history_start"], tz=spec["timezone"])

    @lru_cache(maxsize=12)
    def input_for(origin):
        start = history + pd.Timedelta(minutes=30 * origin)
        entry = entries[str(origin)]
        blob = (dataset / f"{origin}.pkl").read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError("blind daily input changed")
        inj = pickle.loads(blob)
        if (
            inj.split != spec["split"]
            or inj.local_origin != origin
            or inj.global_origin != (start - epoch) // pd.Timedelta(minutes=30)
            or start.year != spec["year"]
            or not inj.start
            == start.isoformat()
            == entry["start"]
            == entry["issued_at"]
            == entry["history_end_exclusive"]
            or entry["history_start"] != (start - pd.Timedelta(days=1)).isoformat()
            or entry["visible_until_exclusive"] != (start + pd.Timedelta(days=1)).isoformat()
            or dict(inj.sources) != receipt["sources"]
            or not _provenance_hash(inj) == inj.provenance_hash == entry["provenance"]
        ):
            raise ValueError("blind chronology or provenance mismatch")
        return inj

    return input_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind-2025", action="store_true")
    parser.add_argument("--three-seed", action="store_true")
    args = parser.parse_args()
    spec_path = SPEC.with_name("v64-blind-2025.json") if args.blind_2025 else SPEC
    spec = json.loads(spec_path.read_text())
    if args.blind_2025:
        history = pd.Timestamp(spec["history_start"])
        spec["start_days"] = [(pd.Timestamp(d) - history).days for d in spec["start_dates"]]
    if args.three_seed:
        spec.update(json.loads(SPEC.with_name("v64-three-seed-test.json").read_text()))
        year = 2025 if args.blind_2025 else 2024
        spec["run"] = f"v64_three_seed_{year}_20261205"
    folder = ROOT / "runs" / spec["run"]
    folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    cfg = load("train")["scenario"]
    if cfg["research_scenario"] != spec["scenario"]:
        raise ValueError("unexpected evaluation plant")
    models = {arm: model(arm, spec) for arm in spec["arms"]}
    dates = [day * 48 for start in spec["start_days"] for day in range(start, start + 6)]
    input_for = (
        blind_loader(ROOT, spec_path, spec, dates)
        if args.blind_2025
        else historical_loader(spec, dates)
    )

    spec.update(
        scenario_hash=digest(cfg), input_provenance={d: input_for(d).provenance_hash for d in dates}
    )
    atomic_json(folder / "registration.json", spec)
    q = mixed_queue(dates[0])
    records, pairs, failures = [], [], []
    with replay_calendar(spec["split"], dates, input_for), torch.no_grad():
        for start in spec["start_days"]:
            window = list(range(start * 48, (start + 6) * 48, 48))
            opening = digest(q)
            runs = {}
            for arm, ctrl in models.items():
                # Native rule and R6 use their registered action entry points.
                runner = trajectory if arm in ("joint_rule", "R6") else controlled_rollout
                try:
                    with TemporaryDirectory(dir=folder) as temp:
                        days = runner(ctrl, cfg, window, q, spec["execution_seed"], Path(temp), arm)
                    meters = totals(days)
                    for day in days:
                        measured = readings([day])
                        pv = day["record"]["pv"]
                        if not np.allclose(
                            [
                                measured["spill"].sum(),
                                (measured["direct"] + measured["solar_charge"]).sum(),
                            ],
                            [pv["curtail_kwh"], pv["used_kwh"]],
                            rtol=0,
                            atol=1e-6,
                        ):
                            raise ValueError("daily PV allocation disagrees with the site meter")
                except (ValueError, RuntimeError, AssertionError) as exc:
                    failures.append(
                        dict(start=start, arm=arm, error=f"{type(exc).__name__}: {exc}")
                    )
                    continue
                runs[arm] = days
                records.append(
                    dict(
                        start=start,
                        date=input_for(window[0]).start[:10],
                        arm=arm,
                        queue_sha=opening,
                        **meters,
                    )
                )
            for seed in spec.get("seeds", (0, 1)):
                candidate = f"joint{seed}"
                references = ["joint_rule", "R6", f"battery{seed}"]
                if args.three_seed:
                    references.append(f"zero{seed}")
                for ref in references:
                    if candidate in runs and ref in runs:
                        pairs.append(
                            dict(
                                start=start,
                                seed=seed,
                                reference=ref,
                                **pair(runs[ref], runs[candidate]),
                            )
                        )
            atomic_json(
                folder / f"window_{start:02}.json",
                dict(
                    records=[r for r in records if r["start"] == start],
                    pairs=[r for r in pairs if r["start"] == start],
                    failures=[r for r in failures if r["start"] == start],
                ),
            )
            print(f"start={start}: {len(runs)}/{len(models)} complete", flush=True)
            if start != spec["start_days"][-1]:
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
            pairs=pairs,
            failures=failures,
            expected=len(models) * len(spec["start_days"]),
            completed=len(records),
        ),
        status="failed" if failures else "success",
        failure_classification="trajectory_failure" if failures else None,
        seed=spec["execution_seed"],
        data_hash=digest(spec["input_provenance"]),
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        command="python -m scripts.test_frozen_v64_calendar"
        + (" --blind-2025" if args.blind_2025 else "")
        + (" --three-seed" if args.three_seed else ""),
    )


if __name__ == "__main__":
    main()
