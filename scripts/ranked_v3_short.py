"""Registered eight-batch, one-candidate train-only experiment."""

import fcntl
import hashlib
import json
import time

import pandas as pd
import torch

from runs.writer import write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.formal_train_loop import build_lagrangian, build_optimizer
from safe_rl_v2.ranked_checkpoint import load_boundary, write_boundary
from safe_rl_v2.ranked_learning import update
from safe_rl_v2.ranked_policy import RankedPolicy
from safe_rl_v2.ranked_v3_learning import day_targets, update_day_multiplier
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.calibrate_training_config import start_for_origin
from scripts.ranked_experiment import atomic_json, digest, episode
from scripts.ranked_study_report import compare, load_stage
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, load_input, registered

RUN = "ranked_ppo_v3_short_D1_s0"
FOLDER = ROOT / "runs" / RUN
REFERENCE = ROOT / "runs/ranked_old_rule_reference"
CMD = "python -m scripts.ranked_experiment D1 --seed 0 --profile v3-short"
SOURCES = (
    "envs/ranked_v3_action.py",
    "envs/ranked_env.py",
    "envs/ranked_scheduling_reward.py",
    "envs/idc_price_env.py",
    "idc_model/allocation.py",
    "idc_model/power_model.py",
    "safe_rl_v2/policy.py",
    "safe_rl_v2/ranked_learning.py",
    "safe_rl_v2/ranked_v3_learning.py",
    "safe_rl_v2/ranked_policy.py",
    "safe_rl_v2/ranked_checkpoint.py",
    "safe_rl_v2/policy_probability.py",
    "safe_rl_v2/solver_free_guard.py",
    "scripts/ranked_v3_short.py",
    "scripts/ranked_experiment.py",
    "scripts/ranked_study_report.py",
    "scripts/ranked_train_inputs.py",
    "evaluation/inventory.py",
    "evaluation/service_standard.py",
    "evaluation/adapter.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registration(*, dispatch=False, price_dispatch=False):
    origins, proof, cfg = registered()
    if len(set(origins)) != 212 or len(origins) != 212:
        raise ValueError("unexpected training registry")
    dates = [sorted(origins)[i * 211 // 23] for i in range(24)]
    checksums = {str(o): sha(REFERENCE / f"reference_{o:05}.json") for o in origins}
    if (
        digest(checksums)
        != json.loads((REFERENCE / "report.json").read_text())["source_records_sha256"]
    ):
        raise ValueError("archived reference checksum mismatch")
    for o in origins:
        load_input(o)
    b = cfg["training"]["multipliers"]["business"]
    binding = dict(
        schema="solver-free-ranked-ppo-v3-short",
        seed=0,
        arm="D1",
        kappa=1.0,
        train=origins[:32],
        evaluation=dates,
        batches=8,
        days_per_batch=4,
        scenarios=digest(proof),
        registry=digest(origins),
        config=digest(cfg),
        source={s: sha(ROOT / s) for s in SOURCES},
        reference=digest(checksums),
        probability=cfg["training"]["policy"]["policy_probability"],
        observation="visible-task-completion-slack-v3",
        ordering="plackett-luce-v1",
        action="continuity-reserve-terminal-energy-v3",
        daily_budget=0.05,
        daily_lr=b["learning_rate"],
        daily_cap=b["max_multiplier"],
        daily_initial=0.0,
        feedback="terminal-day-monte-carlo-and-urgent-service-v3",
        reject_advantage=-1.0,
    )
    if dispatch:
        binding.update(
            profile="dispatch-short",
            schema="solver-free-ranked-ppo-dispatch-v1",
            observation="live-renewable-and-running-grid-peak",
            action="deadline-and-continuity-reserve",
            feedback="original-due-job-and-incremental-grid-peak",
            execution_order="must-serve-deadline-then-sampled-order",
        )
        for source in ("envs/ranked_dispatch.py", "envs/ranked_group_power.py"):
            binding["source"][source] = sha(ROOT / source)
    if price_dispatch:
        binding.update(
            profile="price-dispatch-short",
            schema="solver-free-ranked-ppo-price-dispatch-v1",
            feedback="original-due-job-real-purchase-cost-and-grid-carbon",
            demand_peak_weight=0.0,
        )
    load_stage(REFERENCE, "reference", dates, proof)
    return binding, proof, cfg


def evaluate_dates(stage, model, rng, cfg, binding, folder=FOLDER):
    for o in binding["evaluation"]:
        row, _ = episode(
            o,
            "D1",
            model,
            rng,
            cfg,
            False,
            folder.name,
            v3=True,
            dispatch=binding.get("profile") in ("dispatch-short", "price-dispatch-short"),
            price_dispatch=binding.get("profile") == "price-dispatch-short",
        )
        atomic_json(folder / f"{stage}_{o:05}.json", row)


def daily_metrics(row):
    rec, inv = row["record"], row["inventory"]
    complete = inv["episode_complete"]
    service = bool(complete and rec["service_qualified"] is True)
    battery = bool(complete and inv["final_soc_within_env_tolerance"])
    return dict(
        complete=complete,
        service=service,
        battery=battery,
        joint=service and battery,
        exact_target=bool(
            complete and abs(inv["final_energy_kwh"] - inv["target_energy_kwh"]) <= 1e-6
        ),
        steps=rec["steps"],
        final_kwh=inv["final_energy_kwh"],
        soc=inv["final_soc"],
        grid_kwh=rec["grid_energy_kwh"],
        cost_sgd=rec["purchase_cost_sgd"],
        carbon_kg=rec["carbon_kg_co2e"],
        degradation_sgd=rec["bess_degradation_cost_sgd"],
        overdue_task_steps=row.get("overdue_task_steps"),
        failure=rec["failure_classification"],
        task_rate=rec["service"]["on_time_task_rate"],
        work_rate=rec["service"]["on_time_work_rate"],
        leftover_fraction=rec["service"]["end_leftover_work_fraction"],
        elapsed_s=row["elapsed_s"],
    )


def publish(binding, proof, batches, folder=FOLDER):
    dates = binding["evaluation"]
    baseline = load_stage(REFERENCE, "reference", dates, proof)
    metrics, report = [], {}
    for stage in ("reference", "initial", "final"):
        rows = baseline if stage == "reference" else load_stage(folder, stage, dates, proof)
        pairs = [{} for _ in dates]
        if stage != "reference":
            comparison, pairs = compare(baseline, rows, dates)
            report[stage + "_comparison"] = comparison
        daily = []
        for origin, pair in zip(dates, pairs, strict=True):
            daily.append(
                dict(
                    stage=stage,
                    origin=origin,
                    date=start_for_origin(origin)[:10],
                    scenario_hash=proof[str(origin)],
                    **daily_metrics(rows[origin]),
                    **{k: v for k, v in pair.items() if k != "origin"},
                )
            )
        metrics.extend(daily)
        report[stage] = {
            k: sum(row[k] for row in daily)
            for k in ("complete", "service", "battery", "joint", "exact_target", "steps")
        }
        report[stage].update(
            service_failure_dates=[r["date"] for r in daily if not r["service"]],
            inventory_failure_dates=[r["date"] for r in daily if not r["battery"]],
            execution_failure_dates=[r["date"] for r in daily if not r["complete"]],
        )
    report.update(
        candidate="D1",
        seed=0,
        scheduled=24,
        service_threshold=max(23, report["reference"]["service"]),
        training=batches,
        training_steps=sum(b["steps"] for b in batches),
        training_failures=sum(b["failures"] for b in batches),
        training_rejections=sum(b["rejections"] for b in batches),
    )
    files = [
        *folder.glob("batch_*.json"),
        *folder.glob("initial_*.json"),
        *folder.glob("final_*.json"),
        folder / "registration.json",
        folder / "boundary.pt",
    ]
    report["sha256"] = {p.name: sha(p) for p in sorted(files)}
    return write_run(
        folder.name,
        base_dir=folder.parent,
        config=binding,
        metrics=pd.DataFrame(metrics),
        report=report,
        command=CMD.replace("v3-short", binding.get("profile", "v3-short")),
        seed=0,
        scenario_hash=binding["scenarios"],
        data_hash=MODEL_SHA,
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


def train(binding, proof, cfg, folder=FOLDER):
    price_dispatch = binding.get("profile") == "price-dispatch-short"
    dispatch = price_dispatch or binding.get("profile") == "dispatch-short"
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng, shuffle = _generators(0)
    policy = RankedPolicy(v3=True, dispatch=dispatch)
    opt = build_optimizer(cfg, policy)
    lag = build_lagrangian(cfg)
    checkpoint = folder / "boundary.pt"
    cursor, multiplier = 0, 0.0

    def save():
        write_boundary(
            checkpoint,
            dict(
                binding=binding,
                cursor=cursor,
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                multipliers={"daily": multiplier, "step": lag.state_dict()},
                rng=rng.get_state(),
                shuffle=shuffle.get_state(),
            ),
        )

    def restore():
        state = load_boundary(checkpoint, binding)
        if not 0 <= state["cursor"] <= 8:
            raise ValueError("invalid short cursor")
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["optimizer"])
        lag.load_state_dict(state["multipliers"]["step"])
        rng.set_state(state["rng"])
        shuffle.set_state(state["shuffle"])
        return state["cursor"], state["multipliers"]["daily"]

    if checkpoint.exists():
        cursor, multiplier = restore()
    else:
        save()
    if cursor == 0:
        evaluate_dates("initial", policy, rng, cfg, binding, folder)
    for batch in range(cursor, 8):
        started = time.perf_counter()
        rows, samples, daily_values = [], [], []
        for o in binding["train"][4 * batch : 4 * batch + 4]:
            row, day = episode(
                o,
                "D1",
                policy,
                rng,
                cfg,
                True,
                folder.name,
                v3=True,
                dispatch=dispatch,
                price_dispatch=price_dispatch,
            )
            rows.append(row)
            samples.extend(day)
            daily_values.append([float(s.values[3]) for s in day])
        adv, target, failures = day_targets(daily_values, [r["daily_failure"] for r in rows])
        update(
            samples,
            policy,
            opt,
            lag,
            shuffle,
            cfg,
            1.0,
            daily=(torch.tensor(adv), torch.tensor(target), multiplier, len(rows)),
        )
        previous = multiplier
        multiplier = update_day_multiplier(
            previous, failures, binding["daily_lr"], binding["daily_cap"]
        )
        cursor = batch + 1
        stats = dict(
            batch=cursor,
            attempted_days=len(rows),
            failures=int(sum(failures)),
            steps=sum(r["record"]["steps"] for r in rows),
            rejections=sum(bool(r["failure_detail"]) for r in rows),
            multiplier_before=previous,
            multiplier_after=multiplier,
            elapsed_s=time.perf_counter() - started,
        )
        atomic_json(folder / f"batch_{cursor:02}.json", dict(stats=stats, days=rows))
        save()
        if cursor == 1:
            # Continue the actual candidate from its serialized first batch boundary.
            policy = RankedPolicy(v3=True, dispatch=dispatch)
            opt = build_optimizer(cfg, policy)
            lag = build_lagrangian(cfg)
            rng, shuffle = _generators(0)
            cursor, multiplier = restore()
        print(json.dumps(stats), flush=True)
    evaluate_dates("final", policy, rng, cfg, binding, folder)
    stats = [json.loads((folder / f"batch_{i:02}.json").read_text())["stats"] for i in range(1, 9)]
    publish(binding, proof, stats, folder)


def run_short(*, dispatch=False, profile=None):
    # Preserve programmatic callers of the earlier dispatch=True entry point.
    profile = profile or ("dispatch-short" if dispatch else "v3-short")
    run_ids = {
        "v3-short": RUN,
        "dispatch-short": "ranked_dispatch_short_D1_s0",
        "price-dispatch-short": "ranked_price_dispatch_short_D1_s0",
    }
    folder = ROOT / "runs" / run_ids[profile]
    folder.mkdir(exist_ok=True)
    with (folder / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "manifest.json").exists() and json.loads(
            (folder / "manifest.json").read_text()
        )["status"] == "success":
            raise FileExistsError(folder.name)
        binding, proof, cfg = registration(
            dispatch=profile != "v3-short", price_dispatch=profile == "price-dispatch-short"
        )
        plan = folder / "registration.json"
        if plan.exists() and json.loads(plan.read_text()) != binding:
            raise ValueError("registration changed")
        atomic_json(plan, binding)
        try:
            with forbid_online_optimization():
                train(binding, proof, cfg, folder)
        except Exception as exc:
            write_run(
                folder.name,
                base_dir=folder.parent,
                config=binding,
                metrics=pd.DataFrame(),
                report={"error": str(exc)},
                command=CMD.replace("v3-short", binding.get("profile", "v3-short")),
                status="failed",
                failure_classification=type(exc).__name__,
                data_hash=MODEL_SHA,
                scenario_hash=binding["scenarios"],
                dependency_lock_hash=sha(ROOT / "uv.lock"),
            )
            raise
