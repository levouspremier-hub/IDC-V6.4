"""Frozen train-window counterfactuals for R6.2 seed 2, including the PPO-only contrast."""

import argparse
import itertools
import json
import math
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import pandas as pd
import torch

from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from safe_rl_v2.booked_task_dispatch import BookedTaskDispatch
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy
from safe_rl_v2.v6_joint_ppo import JointPPOPolicy
from scripts.audit_booked_dispatch import load_candidate
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.check_metered_task_solar import signature, slot_audit
from scripts.compute_shift_meters import record_jobs
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.fit_booked_task_dispatch import R6, policy
from scripts.r6_task_windows import energy, read_days
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_economic_repair import summarize
from scripts.train_task_timing_value import rollout, shift
from scripts.v6_task_value import opening, registered

STEPS = (250176, 500160, 750144, 1000128)
LAST = "actor_step_1000128"
RELEASE = ROOT / "configs/experiments/R6.2.json"


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row["offset"], row["execution_seed"]


def panel(folder, label):
    rows = read(folder / "stages" / (label + ".json"))["cases"]
    return {key(r): r for r in rows}


def mix(task, battery):
    """Keep the task model's executor and sample the donor battery conditional on its compute."""
    task, battery = deepcopy(task), deepcopy(battery)
    if not all(
        torch.equal(getattr(task, k), getattr(battery, k))
        for k in ("compute_support", "battery_support")
    ):
        raise ValueError("incompatible action supports")
    if isinstance(battery, ServiceStorageWaitPolicy):
        # Its native exponential-race sampler uses the compute/rank hook before storage transfers.
        def task_outputs(state, compute, ranks):
            logits, _, scores = task.parameters_for(state)
            return logits[:3], scores

        battery.adjust_task_dispatch = task_outputs
    else:
        donor_outputs = battery.parameters_for

        def combined(state):
            task_logits, values, scores = task.parameters_for(state)
            storage, _, _ = donor_outputs(state)
            return torch.cat((task_logits[:3], storage[3:])), values, scores

        battery.parameters_for = combined
    task.act = battery.act
    return task


def base_model(folder, label):
    path = folder / (label + ".pt")
    if sha(path) != read(folder / "report.json")["sha256"][path.name]:
        raise ValueError("unbound PPO checkpoint")
    ck = read_checkpoint(path)
    if ck["binding"] != digest(read(folder / "registration.json")):
        raise ValueError("PPO registration mismatch")
    model = JointPPOPolicy()
    model.load_state_dict(ck["policy"])
    return model.eval()


def final_models(final):
    release = read(RELEASE)
    ck = read_checkpoint(final / "final.pt")
    hashes = read(final / "report.json")["hashes"]
    if any(sha(final / n) != hashes[n] for n in ("fit.json", "final.pt", "windows.json")) or ck[
        "binding"
    ] != digest([release, hashes["fit.json"]]):
        raise ValueError("unbound final model")
    new = BookedTaskDispatch()
    new.load_state_dict(ck["policy"])
    old = policy(R6)
    old.precise_terminal_meter = new.precise_terminal_meter = release["precise_terminal_meter"]
    return old, new.eval()


def measures(days):
    a = energy(days)
    m = readings(days)
    a.update(
        site=float(m["site"].sum()),
        spill=float(m["spill"].sum()),
        grid=float(m["grid"].sum()),
        **summarize(days)["bands"],
    )
    return a


def valid_pair(a, b):
    return compare(a, b)["matched"] and all(
        max(t.get("reservation_shortfall", {}).values(), default=0) <= 1e-6
        for days in (a, b)
        for d in days[:4]
        for t in d["action_trace"]
    )


def cross_window(item, *, mode, base, out, probe):
    off, noise = item
    src, reg, _ = registered("R6")
    dates, q = opening(src, reg, off)
    registration = read(base / "registration.json")
    cfg = registration["config"]
    assert registration["training_split"] == "train"
    prefix = f"{off}_{noise}_"
    if mode == "ppo":
        before = base_model(Path(registration["lineage"]["path"]), "fitted")
        after = base_model(base, LAST)
        archived = [read_days(base / "stages", prefix + k) for k in ("fitted", LAST)]

        def replay(model, tag):
            with record_jobs():
                return run_trajectory(model, cfg, dates, q, noise, out, tag)
    else:
        final = ROOT / "runs" / read(RELEASE)["final_run"]
        before, after = final_models(final)
        tag = f"check_{off}_{noise}"
        archived = [read_days(final, tag + suffix) for suffix in ("_r6", "")]

        def replay(model, tag):
            return rollout(model, cfg, dates, q, noise, out, tag)

    row = dict(offset=off, execution_seed=noise, queue_sha256=digest(q))
    if item == probe:
        for i, parent in enumerate((before, after)):
            diagonal = replay(mix(parent, parent), prefix + "diagonal" + str(i))
            if not diagonal or signature(diagonal) != signature(archived[i]):
                raise ValueError(f"{mode} crossed sampler did not reproduce endpoint {i}")
        row["verified_diagonals"] = True
    left, right = archived
    arms = {"00": left, "11": right}
    for name, model in (("10", mix(after, before)), ("01", mix(before, after))):
        arms[name] = replay(model, prefix + name)
    row["strict_four_cell"] = all(arms.values()) and all(
        valid_pair(a, b) for a, b in itertools.combinations(arms.values(), 2)
    )
    row["matched_delivery"] = all(arms.values()) and all(
        compare(a, b)["matched"] for a, b in itertools.combinations(arms.values(), 2)
    )
    row["cells"] = {k: measures(v) for k, v in arms.items() if v}
    if mode == "release":
        refdir = ROOT / "runs" / read(RELEASE)["reference_run"]
        tag = f"dispatch_7_0_{off}_{noise}"
        zero = (
            read_days(refdir, tag)
            if (refdir / (tag + "_tail.json.gz")).exists()
            else replay(load_candidate(refdir), prefix + "seed0")
        )
        if not zero or not valid_pair(zero, right) or not valid_pair(zero, left):
            raise ValueError("seed 0 endpoint delivery mismatch")
        for days in [*filter(None, arms.values()), zero]:
            slot_audit(days, True)
        row["seed0"] = measures(zero)
        row["shift_s2_vs_R6"] = shift(left, right)
        row["shift_s2_vs_s0"] = shift(zero, right)
        row["shift_s0_vs_R6"] = shift(left, zero)
        reference = next(
            r
            for r in read(ROOT / read(RELEASE)["calendar_receipt"])["per_window"]
            if (r["offset"], r["seed"]) == item
        )
        for k in ("bill", "carbon"):
            if abs(row["cells"]["00"][k] - row["seed0"][k] - reference[k]) > 1e-7:
                raise ValueError("seed 0 archive endpoint meter mismatch")
    return row


def placement_window(item, *, base, release_run, out):
    """Insert the new task policy with R6 placement between the published task endpoints."""
    off, noise = item
    prefix = f"{off}_{noise}_"
    src, reg, _ = registered("R6")
    dates, queue = opening(src, reg, off)
    cfg = read(base / "registration.json")["config"]
    final = ROOT / "runs" / read(RELEASE)["final_run"]
    old, new = final_models(final)
    task = deepcopy(new)
    task.task_energy_setting[0] = 0
    task.booked_setting[0] = 0
    tag = f"check_{off}_{noise}"
    arms = {
        "00": read_days(final, tag + "_r6"),
        "11": read_days(final, tag),
        "01": read_days(release_run, prefix + "01"),
        "10": read_days(release_run, prefix + "10"),
    }
    for name, model in (("partial0", mix(task, old)), ("partial1", mix(task, new))):
        arms[name] = rollout(model, cfg, dates, queue, noise, out, prefix + name)
    for days in filter(None, arms.values()):
        slot_audit(days, True)
    matched = all(arms.values()) and all(
        valid_pair(a, b) for a, b in itertools.combinations(arms.values(), 2)
    )
    return dict(
        offset=off,
        execution_seed=noise,
        strict_six_cell=matched,
        cells={k: measures(v) for k, v in arms.items() if v},
    )


def placement_effects(rows):
    keep = [r for r in rows if r["strict_six_cell"]]
    result = {}
    for k in ("bill", "wear_bill", "carbon"):

        def total(label, metric=k):
            return sum(r["cells"][label][metric] for r in keep)

        a, b, c, d = (total(t) for t in ("00", "10", "01", "11"))
        p, q = total("partial0"), total("partial1")
        result[k] = dict(
            joint=a - d,
            other_task=((a - p) + (c - q)) / 2,
            placement=((p - b) + (q - d)) / 2,
            other_at_old_battery=a - p,
            other_at_new_battery=c - q,
            placement_at_old_battery=p - b,
            placement_at_new_battery=q - d,
        )
    return dict(common=len(keep), attempted=len(rows), effects=result)


def effects(rows, matching="strict_four_cell"):
    valid = [r for r in rows if r[matching]]
    result = {}
    for k in ("bill", "wear_bill", "carbon"):
        a, b, c, d = [sum(r["cells"][i][k] for r in valid) for i in ("00", "10", "01", "11")]
        task = ((a - b) + (c - d)) / 2
        battery = ((a - c) + (b - d)) / 2
        assert math.isclose(task + battery, a - d, abs_tol=1e-8)
        result[k] = dict(
            joint=a - d,
            task=task,
            battery=battery,
            task_at_old_battery=a - b,
            task_at_new_battery=c - d,
            task_pct=100 * task / (a - d) if abs(a - d) > 1e-8 else None,
        )
    return dict(common=len(valid), attempted=len(rows), effects=result)


def stage_row(item, *, base, seed0):
    off, noise = item
    tag = f"{off}_{noise}_"
    folder = base / "stages"
    arms = {k: read_days(folder, tag + k) for k in ("fitted", "R6")}
    early = Path(read(base / "registration.json")["lineage"]["path"]) / "stages"
    arms["actor_step_100032"] = read_days(early, tag + "actor_step_100032")
    row = {"offset": off, "execution_seed": noise, "stages": {}}
    for step in STEPS:
        label = f"actor_step_{step}"
        p2, p0 = panel(base, label)[item], panel(seed0, label)[item]
        if p2["queue_sha256"] != p0["queue_sha256"]:
            raise ValueError("different opening queues")
        arms[label] = read_days(folder, tag + label)
        zero = read_days(seed0 / "stages", tag + label)
        ref = measures(zero)
        own = measures(arms[label])
        row["stages"][label] = dict(
            meters=own,
            seed0=ref,
            matches_seed0=compare(arms[label], zero)["matched"],
            matches_r6=p2["comparisons"]["R6"]["matched"],
            matches_fitted=p2["comparisons"]["fitted"]["matched"],
        )
    row["r6"], row["fitted"], row["100032"] = [
        measures(arms[k]) for k in ("R6", "fitted", "actor_step_100032")
    ]
    stages = [arms[f"actor_step_{k}"] for k in STEPS]

    def common(traces):
        return all(compare(a, b)["matched"] for a, b in itertools.combinations(traces, 2))

    row["matched_25_to_100"] = common([stages[0], stages[-1]])
    row["common_four"] = common(stages)
    row["common_r6"] = common([arms["R6"], *stages])
    row["common_fitted"] = common([arms["fitted"], *stages])
    row["common_fitted_100k"] = row["common_fitted"] and common(
        [arms["actor_step_100032"], arms["fitted"], *stages]
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("stages", "ppo", "release", "placement"))
    p.add_argument("base", type=Path)
    p.add_argument("run")
    p.add_argument("--seed0", type=Path)
    p.add_argument("--release-run", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    base = args.base.resolve(strict=True)
    torch.set_num_threads(1)
    spec = read(base / "registration.json")
    assert spec["seed"] == 2 and spec["training_split"] == "train"
    if args.mode == "placement":
        args.release_run = args.release_run.resolve(strict=True)
        parent = read(args.release_run / "report.json")
        if (
            sha(args.release_run / "windows.json") != parent["windows_sha256"]
            or parent["common"] != parent["attempted"]
            or parent["common"] != 42
        ):
            raise ValueError("incomplete reference cross")
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    config = dict(
        mode=args.mode,
        base=str(base),
        script_hash=sha(Path(__file__)),
        seed0=str(args.seed0) if args.seed0 else None,
        release_run=str(args.release_run) if args.release_run else None,
    )
    common = dict(
        config=config,
        base_dir=str(folder.parent),
        seed=2,
        data_hash=MODEL_SHA,
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        command=shlex.join(sys.argv),
    )
    write_run(args.run, metrics=pd.DataFrame(), report={}, status="running", **common)
    try:
        if args.mode in ("release", "placement"):
            jobs = [
                (r["offset"], r["seed"])
                for r in read(ROOT / read(RELEASE)["calendar_receipt"])["per_window"]
            ]
        else:
            jobs = sorted(panel(base, LAST))
        if args.mode == "stages":
            worker = partial(stage_row, base=base, seed0=args.seed0.resolve(strict=True))
        elif args.mode == "placement":
            worker = partial(placement_window, base=base, release_run=args.release_run, out=folder)
        else:
            worker = partial(cross_window, mode=args.mode, base=base, out=folder, probe=jobs[0])
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(worker, jobs))
        atomic_json(folder / "windows.json", rows)
        result = {}
        if args.mode == "placement":
            result = placement_effects(rows)
        elif args.mode != "stages":
            result = effects(rows)
        if args.mode == "ppo":
            result["original_stage_delivery_gate"] = effects(rows, "matched_delivery")
        result["windows_sha256"] = sha(folder / "windows.json")
        write_run(args.run, metrics=pd.json_normalize(rows), report=result, **common)
    except Exception as exc:
        write_run(
            args.run,
            metrics=pd.DataFrame(),
            report=dict(error=repr(exc)),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
