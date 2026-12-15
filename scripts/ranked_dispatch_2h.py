"""Time-limited, train-only dispatch learning and deterministic comparisons."""

import argparse
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import pandas as pd
import torch

from envs import mixed_cloud
from envs.overnight_tasks import PROTOCOL as TASK_PROTOCOL
from evaluation.service_standard import MIXED_SERVICE_STANDARD
from runs.writer import write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.formal_train_loop import build_lagrangian, build_optimizer
from safe_rl_v2.ranked_checkpoint import load_boundary
from safe_rl_v2.ranked_learning import update
from safe_rl_v2.ranked_policy import RankedPolicy
from safe_rl_v2.ranked_v3_learning import day_targets, update_day_multiplier
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.calibrate_training_config import start_for_origin
from scripts.ranked_experiment import atomic_json, digest, episode
from scripts.ranked_study_report import compare, load_stage
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, load_input, registered
from scripts.ranked_v3_short import REFERENCE, daily_metrics, evaluate_dates, registration, sha

PARENT = ROOT / "runs/ranked_dispatch_short_D1_s0"
FOLDER = ROOT / "runs/ranked_dispatch_2h_D1_s0"
PARENT_REPORT = "a2654248b2d4beea601b9f3cbc4fb4ea6c4d6d70833fd9a77e92e464fab97e2b"
COMMAND = "python -m scripts.ranked_dispatch_2h"
PRICE_FOLDER = ROOT / "runs/ranked_price_dispatch_2h_D1_s0"
PEAK_REPORT = "60df22474ea0592fa8fda5d8048c961064b1ce70fcfa37c06a75802b669284be"
CARRY_FOLDER = ROOT / "runs/ranked_price_dispatch_v5_2_2h_D1_s0"
SECONDS = 7200


def load_json(path):
    return json.loads(path.read_text())


def batch_path(folder, cursor):
    return folder / f"batch_{cursor:05d}.json.gz"


def extend_chain(previous, path):
    return hashlib.sha256(bytes.fromhex(previous) + bytes.fromhex(sha(path))).hexdigest()


def save_checkpoint(path, state):
    payload = io.BytesIO()
    torch.save(state, payload)
    raw = payload.getvalue()
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save({"sha256": hashlib.sha256(raw).hexdigest(), "payload": raw}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        previous = path.with_suffix(".previous.pt")
        # A hard link retains the old durable inode without a second serialization.
        previous.unlink(missing_ok=True)
        os.link(path, previous)
    temp.replace(path)
    sync_directory(path.parent)


def policy_state_hash(state):
    """Stable tensor-content digest, independent of torch archive bookkeeping."""
    checksum = hashlib.sha256()
    for key, value in sorted(state.items()):
        checksum.update(key.encode())
        checksum.update(str((str(value.dtype), tuple(value.shape))).encode())
        checksum.update(value.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def restore_checkpoint(path, binding):
    envelope = torch.load(path, weights_only=True, map_location="cpu")
    raw = envelope["payload"]
    if hashlib.sha256(raw).hexdigest() != envelope["sha256"]:
        raise ValueError("continuation checkpoint digest mismatch")
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    cursor = state["cursor"]
    if (
        state["binding"] != binding
        or type(cursor) is not int
        or cursor <= binding.get("start_cursor", 8)
    ):
        raise ValueError("incompatible continuation boundary")
    chain = binding["parent_boundary"]
    for index in range(binding.get("start_cursor", 8) + 1, cursor + 1):
        chain = extend_chain(chain, batch_path(path.parent, index))
    if chain != state["journal"]:
        raise ValueError("continuation journal mismatch")
    if binding.get("battery_protocol") == "continuous-10-90-v1":
        energy = state.get("next_start_kwh")
        with gzip.open(batch_path(path.parent, cursor), "rt") as stream:
            last_day = json.load(stream)["days"][-1]
        last_energy = last_day["inventory"]["final_energy_kwh"]
        if "sequence_target_kwh" in binding:
            closed = state.get("sequence_closed")
            if (
                type(closed) is not bool
                or closed != last_day["inventory"].get("sequence_endpoint_met", False)
                or (
                    closed
                    and (
                        state["elapsed"] < binding["active_seconds"]
                        or abs(last_energy - binding["sequence_target_kwh"])
                        > binding["sequence_tolerance_kwh"]
                    )
                )
            ):
                raise ValueError("inconsistent sequence closing inventory")
        if binding.get("task_protocol"):
            queue = state.get("next_task_queue")
            if (
                not isinstance(queue, dict)
                or queue != last_day.get("next_task_queue")
                or queue.get("protocol") != TASK_PROTOCOL
                or queue.get("workload_protocol") != binding.get("workload_protocol")
                or queue.get("day_index") != 4 * cursor
                or queue.get("next_origin") != binding["train"][4 * cursor % len(binding["train"])]
            ):
                raise ValueError("missing or inconsistent checkpoint task queue")
        if (
            not isinstance(energy, (int, float))
            or not 10.0 <= energy <= 90.0
            or energy != last_energy
        ):
            raise ValueError("missing or inconsistent checkpoint battery inventory")
    if not math.isfinite(state["elapsed"]) or state["elapsed"] <= 0:
        raise ValueError("invalid training clock")
    updates = max(int(v["step"]) for v in state["optimizer"]["state"].values())
    if updates != 16 * cursor or not all(torch.isfinite(v).all() for v in state["policy"].values()):
        raise ValueError("incomplete optimizer or policy")
    return state


def matched_price_shift(before, after, prices):
    """Compare the realized price of equal work on the same arrived task on this date."""

    def work_by_id(trace):
        result = {}
        for i, step in enumerate(trace):
            for key, work in step["served"].items():
                result.setdefault(key, {})[i] = work
        return result

    left, right = work_by_id(before), work_by_id(after)
    counts = dict(
        matched_tasks=0, shifted_tasks=0, cheaper_tasks=0, dearer_tasks=0, shifted_work=0.0
    )
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        amount = sum(a.values())
        if not math.isclose(amount, sum(b.values()), rel_tol=0.0, abs_tol=1e-8):
            continue
        counts["matched_tasks"] += 1
        changes = {i: b.get(i, 0.0) - a.get(i, 0.0) for i in a.keys() | b.keys()}
        if max(map(abs, changes.values())) <= 1e-8:
            continue
        counts["shifted_tasks"] += 1
        counts["shifted_work"] += sum(max(0.0, x) for x in changes.values())
        delta = (
            sum(prices[i] * x for i, x in b.items()) / sum(b.values())
            - sum(prices[i] * x for i, x in a.items()) / amount
        )
        counts["cheaper_tasks"] += int(delta < -1e-8)
        counts["dearer_tasks"] += int(delta > 1e-8)
    return counts


def training_totals(folder, binding, cursor):
    with gzip.open(folder / "training_summary.jsonl.gz.tmp", "wt") as out:
        totals = dict(days=0, steps=0, failures=0, rejections=0)
        for n in range(binding.get("start_cursor", 8) + 1, cursor + 1):
            with gzip.open(batch_path(folder, n), "rt") as stream:
                stats = json.load(stream)["stats"]
            out.write(json.dumps(stats) + "\n")
            for k in totals:
                totals[k] += stats[k]
    (folder / "training_summary.jsonl.gz.tmp").replace(folder / "training_summary.jsonl.gz")
    return totals


def finish(binding, proof, cursor, elapsed, chain, folder=FOLDER):
    dates = binding["evaluation"]
    reference = load_stage(REFERENCE, "reference", dates, proof)
    price = binding.get("profile") == "price-dispatch-short"
    prior_label = "peak_two_hours" if price else "short"
    prior_folder = FOLDER if price else PARENT
    before = load_stage(prior_folder, "final", dates, proof)
    after = load_stage(folder, "final", dates, proof)
    report = dict(
        batches_added=cursor - binding.get("start_cursor", 8),
        active_seconds=elapsed,
        final_cursor=cursor,
        journal=chain,
        checkpoint_sha256=sha(folder / "boundary.pt"),
        final_hashes={str(o): sha(folder / f"final_{o:05}.json") for o in dates},
    )
    totals = training_totals(folder, binding, cursor)
    report["training"] = totals
    rows = []
    groups = [("rules", reference), (prior_label, before)]
    if price:
        groups.append(("initial", load_stage(folder, "initial", dates, proof)))
    for stage, group in [*groups, ("two_hours", after)]:
        daily = []
        for o in dates:
            r = group[o]
            daily.append(
                dict(
                    stage=stage,
                    origin=o,
                    date=start_for_origin(o)[:10],
                    scenario_hash=r["scenario_hash"],
                    **daily_metrics(r),
                    peak_kw=r["record"]["grid_peak_kw"],
                    completed_work=r["record"]["completed_work"],
                )
            )
            if price and stage != "rules" and daily[-1]["complete"]:
                source = prior_folder if group is before else folder
                phase = "initial" if stage == "initial" else "final"
                trace = load_json(source / f"{phase}_{o:05}.json")["action_trace"]
                actual_prices = load_input(o).price_sgd_per_kwh
                if group is after:
                    for label, path in (
                        ("initial", folder / f"initial_{o:05}.json"),
                        ("peak", prior_folder / f"final_{o:05}.json"),
                    ):
                        prior = load_json(path)
                        if prior["inventory"]["episode_complete"]:
                            shift = matched_price_shift(prior["action_trace"], trace, actual_prices)
                            daily[-1].update({label + "_" + k: v for k, v in shift.items()})
                slots = sorted(range(len(trace)), key=lambda i: actual_prices[i])
                for band, indices in (("low", slots[:12]), ("high", slots[-12:]), ("day", slots)):
                    daily[-1][band + "_work"] = sum(
                        sum(trace[i]["served"].values()) for i in indices
                    )
                    daily[-1][band + "_grid_kwh"] = sum(trace[i]["grid_kw"] * 0.5 for i in indices)
                    if group is not before:
                        daily[-1][band + "_idc_kwh"] = sum(trace[i]["idc_kwh"] for i in indices)
        for key, left in (("vs_rules", reference), ("vs_" + prior_label, before)):
            if group is left or stage == "rules":
                continue
            summary, pairs = compare(left, group, dates)
            diffs = []
            for d, p in zip(daily, pairs, strict=True):
                o = d["origin"]
                delta = d["peak_kw"] - left[o]["record"]["grid_peak_kw"]
                d.update({f"{key}_{k}": v for k, v in p.items() if k != "origin"})
                d[f"{key}_peak_kw"] = delta if p["eligible"] else None
                if p["eligible"]:
                    diffs.append(delta)
            summary["mean_peak_delta_kw"] = sum(diffs) / len(diffs) if diffs else None
            report[f"{stage}_{key}"] = summary
        report[stage] = {
            k: sum(d[k] for d in daily)
            for k in ("complete", "service", "battery", "joint", "exact_target")
        }
        rows.extend(daily)
    write_run(
        folder.name,
        base_dir=folder.parent,
        config=binding,
        metrics=pd.DataFrame(rows),
        report=report,
        command=binding.get("command", COMMAND),
        seed=0,
        data_hash=MODEL_SHA,
        scenario_hash=binding["scenarios"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


def run(
    price_dispatch=False,
    folder=FOLDER,
    *,
    continuous=False,
    safe_wait=False,
    seconds=SECONDS,
    equal_endpoints=False,
    recover_from=None,
    battery_learning=None,
    economic_scheduling=False,
    v54=False,
):
    if v54:
        if recover_from is not None:
            raise ValueError("v5.4 starts fresh; old checkpoint recovery is forbidden")
        price_dispatch = continuous = safe_wait = equal_endpoints = economic_scheduling = True
        battery_learning = "energy"
    if economic_scheduling and (
        not (continuous and safe_wait and equal_endpoints) or recover_from is not None
    ):
        raise ValueError("economic scheduling requires a new v5.3 equal-endpoints run")
    if battery_learning is not None and (
        not (continuous and safe_wait and equal_endpoints) or recover_from is not None
    ):
        raise ValueError("battery learning requires a new v5.3 equal-endpoints run")
    original, proof, cfg = registration(dispatch=True, price_dispatch=price_dispatch)
    origins = registered()[0]
    binding = dict(
        original,
        train=origins,
        batches="time-limited",
        active_seconds=seconds,
        continuation_source=sha(ROOT / "scripts/ranked_dispatch_2h.py"),
    )
    parent = None
    if continuous:
        from scripts.ranked_continuous_battery import (
            INITIAL_KWH,
            PROTOCOL,
            bootstrap_day,
            evaluate_sequence,
            publish_sequence,
        )

        if any(b - a != 48 for a, b in zip(origins[:-1], origins[1:], strict=True)):
            raise ValueError("nonconsecutive training origins")
        binding.update(
            schema="solver-free-price-dispatch-v5.2",
            version="v5.2",
            profile="price-dispatch-v5.2",
            initialization="fresh-seed-0",
            action="deadline-continuity-physical-soc-only",
            battery_protocol=PROTOCOL,
            initial_kwh=INITIAL_KWH,
            min_kwh=10.0,
            max_kwh=90.0,
            start_cursor=0,
            parent_boundary="00" * 32,
            command=COMMAND + " --v5-2",
            accounting_source=sha(ROOT / "scripts/ranked_continuous_battery.py"),
        )
        if safe_wait:
            from envs.ranked_service_energy import SCORE_PROTOCOL

            binding.update(
                safe_wait=True,
                version="v5.3",
                workload_protocol=mixed_cloud.PROTOCOL,
                workload_percent=mixed_cloud.MIX,
                restore_fraction=mixed_cloud.RESTORE_FRACTION,
                service_standard=MIXED_SERVICE_STANDARD.standard_id,
                task_protocol=TASK_PROTOCOL,
                schema="ranked-price-mixed-cloud-v1",
                profile="price-dispatch-safe-wait",
                action="joint-future-work-reservation",
                feedback="positive-due-completion-and-calibrated-energy",
                score_protocol=SCORE_PROTOCOL,
                score_source=sha(ROOT / "envs/ranked_service_energy.py"),
                response_contract="explicit-mode-or-original-deadline-vs-duration",
                observation="live-energy-and-arrival-service-mode",
                task_source=sha(ROOT / "idc_model/task.py"),
                task_injection_source=sha(ROOT / "scenario/env_injection.py"),
                wait_source=sha(ROOT / "envs/ranked_safe_wait.py"),
                command=COMMAND + f" --v5-3 --minutes {seconds // 60}",
            )
            workload_hashes = {
                str(o): mixed_cloud.workload_hash(mixed_cloud.tasks_for_day(load_input(o)))
                for o in origins
            }
            binding.update(
                source_scenarios=original["scenarios"],
                workload_hashes=workload_hashes,
                scenarios=digest(
                    {
                        str(o): [proof[str(o)], mixed_cloud.PROTOCOL, workload_hashes[str(o)]]
                        for o in origins
                    }
                ),
            )
            for source in (
                "envs/overnight_tasks.py",
                "envs/mixed_cloud.py",
                "evaluation/service_standard.py",
                "evaluation/adapter.py",
                "evaluation/metrics.py",
                "evaluation/cohort_metrics.py",
            ):
                binding["source"][source] = sha(ROOT / source)
    elif price_dispatch:
        if sha(FOLDER / "report.json") != PEAK_REPORT:
            raise ValueError("unverified peak-objective reference")
        for o, h in load_json(FOLDER / "report.json")["final_hashes"].items():
            if sha(FOLDER / f"final_{int(o):05}.json") != h:
                raise ValueError("previous final trace changed")
        binding.update(
            schema="solver-free-ranked-price-dispatch-2h-v1",
            start_cursor=0,
            initialization="fresh-seed-0",
            parent_boundary="00" * 32,
            comparison_report=PEAK_REPORT,
            command=COMMAND + " --price-dispatch",
        )
    else:
        if (
            load_json(PARENT / "registration.json") != original
            or sha(PARENT / "report.json") != PARENT_REPORT
            or load_json(PARENT / "manifest.json")["status"] != "success"
        ):
            raise ValueError("unverified short training input")
        for name, checksum in load_json(PARENT / "report.json")["sha256"].items():
            if sha(PARENT / name) != checksum:
                raise ValueError(f"short evidence changed: {name}")
        parent = load_boundary(PARENT / "boundary.pt", original)
        if parent["cursor"] != 8:
            raise ValueError("expected eighth batch")
        binding.update(
            schema="solver-free-ranked-dispatch-continuation-v1",
            parent_report=PARENT_REPORT,
            parent_boundary=sha(PARENT / "boundary.pt"),
        )
    if equal_endpoints:
        if not (continuous and safe_wait):
            raise ValueError("equal sequence endpoints require v5.3")
        binding.update(
            sequence_target_kwh=INITIAL_KWH,
            sequence_tolerance_kwh=1e-6,
            battery_endpoint_protocol="actual-metered-final-day-v1",
            command=binding["command"] + " --equal-endpoints",
        )
    if recover_from is not None:
        if not (safe_wait and continuous and equal_endpoints):
            raise ValueError("recovery requires v5.3 and equal endpoints")
        from scripts.ranked_checkpoint_recovery import prepare_recovery

        parent = prepare_recovery(Path(recover_from), folder, binding)
        binding["recovery_source"] = sha(ROOT / "scripts/ranked_checkpoint_recovery.py")
    if battery_learning is not None:
        from safe_rl_v2.battery_learning import configure

        cfg = configure(cfg, battery_learning)
        binding.update(
            schema="ranked-price-battery-learning-v2",
            version="v5.3-battery-learning-v2",
            battery_learning=cfg["training"]["battery_learning"],
            probability=cfg["training"]["policy"]["policy_probability"],
            config=digest(cfg),
            command=binding["command"] + f" --battery-learning {battery_learning}",
        )
        for source in ("safe_rl_v2/battery_learning.py", "safe_rl_v2/models.py"):
            binding["source"][source] = sha(ROOT / source)
    if economic_scheduling:
        from envs.ranked_scheduling_reward import PROTOCOL as SCHEDULE_PROTOCOL, configure

        cfg = configure(cfg)
        binding.update(
            schema=binding["schema"] + "+economic-scheduling-v1",
            version=binding["version"] + "+economic-scheduling-v1",
            scheduling_reward=SCHEDULE_PROTOCOL,
            config=digest(cfg),
            command=binding["command"] + " --economic-scheduling",
        )
    if v54:
        binding.update(
            schema="ranked-price-v5.4-v1", version="v5.4",
            command=COMMAND + f" --v5-4 --minutes {seconds // 60}",
            initialization="fresh-seed-0", pretrained_policy=None,
        )
    plan = folder / "registration.json"
    if plan.exists() and load_json(plan) != binding:
        raise ValueError("continuation registration changed")
    atomic_json(plan, binding)
    checkpoint = folder / "boundary.pt"
    state = restore_checkpoint(checkpoint, binding) if checkpoint.exists() else parent
    torch.set_num_threads(1)
    torch.manual_seed(0)
    policy = RankedPolicy(v3=True, dispatch=True, service_mode=safe_wait,
                          energy_value=battery_learning == "energy",
                          battery_exploration=None if battery_learning is None else
                          cfg["training"]["battery_learning"]["reference_mixture"])
    opt = build_optimizer(cfg, policy)
    lag = build_lagrangian(cfg)
    rng, shuffle = _generators(0)
    chain, offset, cursor, multiplier = binding["parent_boundary"], 0.0, 0, 0.0
    energy = INITIAL_KWH if continuous else None
    queue = mixed_cloud.mixed_queue(origins[0]) if safe_wait else None
    if v54 and state is None:
        initial = folder / "initialization.pt"
        if initial.exists():
            raise FileExistsError("initialization proof exists without a committed training boundary")
        save_checkpoint(initial, dict(
            schema="ranked-v5.4-initialization-v1", binding=binding, cursor=0,
            policy=policy.state_dict(), optimizer=opt.state_dict(),
            multipliers={"step": lag.state_dict(), "daily": 0.},
            rng=rng.get_state(), shuffle=shuffle.get_state(),
            next_start_kwh=energy, next_task_queue=queue,
        ))
        atomic_json(folder / "initialization.json", dict(
            schema="ranked-v5.4-initialization-proof-v1", seed=0, cursor=0,
            pretrained_policy=None, optimizer_state_entries=len(opt.state),
            initial_kwh=energy, task_day_index=queue["day_index"],
            policy_state_sha256=policy_state_hash(policy.state_dict()),
            checkpoint_sha256=sha(initial),
        ))
    if state is None and continuous:
        for stage in ("neutral", "initial"):
            evaluate_sequence(stage, policy, rng, cfg, binding, folder)
    elif state is None:
        evaluate_dates("initial", policy, rng, cfg, binding, folder)
    else:
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["optimizer"])
        lag.load_state_dict(state["multipliers"]["step"])
        multiplier = state["multipliers"]["daily"]
        rng.set_state(state["rng"])
        shuffle.set_state(state["shuffle"])
        cursor = state["cursor"]
        if checkpoint.exists() or recover_from is not None:
            chain, offset = state["journal"], state["elapsed"]
            if continuous:
                energy = state["next_start_kwh"]
                if safe_wait:
                    queue = state["next_task_queue"]
    started = time.monotonic()
    elapsed = offset
    closed = bool(state and state.get("sequence_closed", False))
    while elapsed < seconds or (equal_endpoints and not closed):
        closing_batch = equal_endpoints and elapsed >= seconds
        rows, samples, values = [], [], []
        for i in range(4):
            origin = origins[(4 * cursor + i) % len(origins)]
            row, day = episode(
                origin,
                "D1",
                policy,
                rng,
                cfg,
                True,
                folder.name,
                v3=True,
                dispatch=True,
                price_dispatch=price_dispatch,
                start_kwh=energy,
                safe_wait=safe_wait,
                task_queue=queue,
                closing_kwh=INITIAL_KWH if closing_batch and i == 3 else None,
            )
            if safe_wait:
                if row["workload_hash"] != binding["workload_hashes"][str(origin)]:
                    raise ValueError("training workload differs from registration")
                queue = row["next_task_queue"]
            if continuous:
                energy = row["inventory"]["final_energy_kwh"]
                # The daily binary service target ends here. Energy-return GAE continues.
                day[-1].terminal = closing_batch and i == 3
            rows.append(row)
            samples.extend(day)
            values.append([float(t.values[3]) for t in day])
        if continuous and not closing_batch:
            samples[-1].bootstrap_on_truncation = bootstrap_day(
                policy, origins[(4 * (cursor + 1)) % len(origins)], energy, queue
            )
        adv, targets, failures = day_targets(values, [r["daily_failure"] for r in rows])
        update(
            samples,
            policy,
            opt,
            lag,
            shuffle,
            cfg,
            1.0,
            daily=(torch.tensor(adv), torch.tensor(targets), multiplier, 4),
        )
        previous = multiplier
        multiplier = update_day_multiplier(
            previous, failures, binding["daily_lr"], binding["daily_cap"]
        )
        cursor += 1
        stats = dict(
            batch=cursor,
            days=4,
            steps=sum(r["record"]["steps"] for r in rows),
            failures=int(sum(failures)),
            rejections=sum(bool(r["failure_detail"]) for r in rows),
            multiplier_before=previous,
            multiplier_after=multiplier,
        )
        path = batch_path(folder, cursor)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", compresslevel=1) as stream:
            json.dump(dict(stats=stats, days=rows), stream, allow_nan=False)
        # Commit the journal contents and rename before committing model state.
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        tmp.replace(path)
        sync_directory(folder)
        chain = extend_chain(chain, path)
        elapsed = offset + time.monotonic() - started
        closed = closing_batch
        save_checkpoint(
            checkpoint,
            dict(
                binding=binding,
                cursor=cursor,
                **({"sequence_closed": closed} if equal_endpoints else {}),
                **({"next_start_kwh": energy} if continuous else {}),
                **({"next_task_queue": queue} if safe_wait else {}),
                journal=chain,
                elapsed=elapsed,
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                multipliers={"step": lag.state_dict(), "daily": multiplier},
                rng=rng.get_state(),
                shuffle=shuffle.get_state(),
            ),
        )
        atomic_json(
            folder / "progress.json",
            dict(batch=cursor, active_seconds=elapsed, **{"last_batch": stats}),
        )
    restore_checkpoint(checkpoint, binding)
    if equal_endpoints and (not closed or abs(energy - INITIAL_KWH) > 1e-6):
        raise ValueError("training trajectory did not close at its opening energy")
    if continuous:
        evaluate_sequence("final", policy, rng, cfg, binding, folder)
        totals = training_totals(folder, binding, cursor)
        if recover_from is not None:
            totals.update(scope="recovery_segment_only", recovery=binding["recovery"])
        if equal_endpoints:
            if recover_from is not None:
                opening = binding["initial_kwh"]
            else:
                with gzip.open(batch_path(folder, 1), "rt") as stream:
                    opening = json.load(stream)["days"][0]["inventory"]["initial_energy_kwh"]
            if abs(opening - energy) > binding["sequence_tolerance_kwh"]:
                raise ValueError("actual training start and end energies differ")
            totals.update(
                opening_kwh=opening,
                closing_kwh=energy,
                sequence_end_gap_kwh=energy - opening,
                sequence_endpoint_met=True,
            )
        publish_sequence(binding, cursor, elapsed, chain, folder, totals)
        return
    evaluate_dates("final", policy, rng, cfg, binding, folder)
    finish(binding, proof, cursor, elapsed, chain, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--price-dispatch",
        action="store_true",
        help="train from seed 0 without the daily peak penalty",
    )
    parser.add_argument(
        "--v5-2", action="store_true", help="price dispatch with continuous battery inventory"
    )
    parser.add_argument(
        "--v5-3",
        "--safe-wait",
        dest="safe_wait",
        action="store_true",
        help="four workload classes with continuous battery, task carry and safe waiting",
    )
    parser.add_argument(
        "--minutes", type=int, help="active training minutes for v5.3 (default 120)"
    )
    parser.add_argument("--v5-4", action="store_true",
                        help="fresh v5.4: battery learning, economic scheduling, equal endpoints")
    parser.add_argument(
        "--equal-endpoints",
        action="store_true",
        help="restore the initial energy on the final day only",
    )
    parser.add_argument(
        "--recover-from",
        type=Path,
        help="explicitly salvage a complete checkpoint into a new segment",
    )
    parser.add_argument("--battery-learning", choices=("exploration", "energy"),
                        help="opt-in battery repair in a distinct registered run")
    parser.add_argument("--economic-scheduling", action="store_true",
                        help="refund safe deferrable switching penalties; keep real restore cost")
    args = parser.parse_args()
    if args.v5_4:
        if args.recover_from is not None or args.v5_2 or args.battery_learning == "exploration":
            parser.error("--v5-4 is the combined fresh version; no old recovery or partial preset")
        args.safe_wait = args.equal_endpoints = args.economic_scheduling = True
        args.battery_learning = "energy"
    if args.equal_endpoints and not args.safe_wait:
        parser.error("--equal-endpoints requires --v5-3")
    if args.recover_from is not None and not (args.safe_wait and args.equal_endpoints):
        parser.error("--recover-from requires --v5-3 --equal-endpoints")
    if args.minutes is not None and (not args.safe_wait or args.minutes <= 0):
        parser.error("--minutes requires --v5-3 and a positive integer")
    if args.battery_learning and (
        not (args.safe_wait and args.equal_endpoints) or args.recover_from is not None
    ):
        parser.error("--battery-learning needs new --v5-3 --equal-endpoints; no --recover-from")
    if args.economic_scheduling and (
        not (args.safe_wait and args.equal_endpoints) or args.recover_from is not None
    ):
        parser.error("--economic-scheduling needs new --v5-3 --equal-endpoints; no --recover-from")
    seconds = (args.minutes or 120) * 60
    continuous = args.safe_wait or args.v5_2
    price = continuous or args.price_dispatch
    folder = FOLDER
    mode = ""
    if args.v5_4:
        folder = ROOT / "runs" / f"ranked_v5_4_{seconds // 60}min_D1_s0"
        mode = f" --v5-4 --minutes {seconds // 60}"
    elif args.safe_wait:
        folder = ROOT / "runs" / f"ranked_v5_3_{seconds // 60}min_D1_s0"
        mode = f" --v5-3 --minutes {seconds // 60}"
        if args.equal_endpoints:
            folder = folder.with_name(folder.name + "_equal_endpoints")
            mode += " --equal-endpoints"
        if args.recover_from is not None:
            folder = folder.with_name(folder.name + "_recovered")
            mode += f" --recover-from {args.recover_from}"
        if args.battery_learning:
            folder = folder.with_name(folder.name + "_battery_" + args.battery_learning)
            mode += f" --battery-learning {args.battery_learning}"
        if args.economic_scheduling:
            folder = folder.with_name(folder.name + "_economic_scheduling")
            mode += " --economic-scheduling"
    elif args.v5_2:
        folder, mode = CARRY_FOLDER, " --v5-2"
    elif price:
        folder, mode = PRICE_FOLDER, " --price-dispatch"
    folder.mkdir(exist_ok=True)
    with (folder / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "manifest.json").exists() and load_json(folder / "manifest.json")[
            "status"
        ] == "success":
            raise FileExistsError(folder)
        try:
            with forbid_online_optimization():
                run(
                    price,
                    folder,
                    continuous=continuous,
                    safe_wait=args.safe_wait,
                    seconds=seconds,
                    equal_endpoints=args.equal_endpoints,
                    recover_from=args.recover_from,
                    battery_learning=args.battery_learning,
                    economic_scheduling=args.economic_scheduling,
                    v54=args.v5_4,
                )
        except Exception as exc:
            plan = folder / "registration.json"
            write_run(
                folder.name,
                base_dir=folder.parent,
                config=load_json(plan) if plan.exists() else {},
                metrics=pd.DataFrame(),
                report={"error": str(exc)},
                command=COMMAND + mode,
                status="failed",
                failure_classification=type(exc).__name__,
                seed=0,
                data_hash=MODEL_SHA,
                scenario_hash=load_json(plan)["scenarios"] if plan.exists() else None,
                dependency_lock_hash=sha(ROOT / "uv.lock"),
            )
            raise
