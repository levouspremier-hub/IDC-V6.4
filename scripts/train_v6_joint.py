"""Train a PV60 joint policy, continue its audited parent, or recover a committed batch."""

import argparse
import json
import shlex
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from envs.pv_surplus_control import configure as configure_solar
from runs.writer import run_path, write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.grid_pv_control import configure
from safe_rl_v2.grid_pv_learning import fit_critic, learning_signals
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.v6_joint_ppo import PROTOCOL, SETTINGS, JointPPOPolicy, optimizers, update_actor
from scenario.research_grid_pv import CURRENT_SCENARIO, scenario_binding
from scripts.audit_grid_pv_training import sha
from scripts.joint_sampling import collect_batch, sampling_pool
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, registered
from scripts.train_grid_pv_control import sequence
from scripts.v6_action_credit import measure_action_credit
from scripts.v6_joint_stages import evaluate_stage, stage_progress
from scripts.v6_task_value import registered as archive
from scripts.v6_weak_calibration import fit_once

STAGES = (768, 10176, 50112, 100032)
CONTINUATION_STAGES = (250176, 500160, 750144, 1000128)
BATCH_STEPS = 192


class InconclusiveShortStudy(RuntimeError):
    """The seed has completed its short physical probe without evidence for extension."""


def load_decision(run):
    from scripts.v6_task_value_decision import verify_training_decision

    return verify_training_decision(run)


def opening_signal(rows):
    return np.mean(
        [
            [
                t["ppo_reward"] - t["due_background"] - t["energy_reward"],
                0.0,
                t["carbon_kg"] - t["economic_baseline"]["carbon_kg"],
                0.0,
                t["energy_reward"] - t["economic_baseline"]["energy_points"],
            ]
            for day in rows
            for t in day["action_trace"]
        ],
        axis=0,
    )


def registered_sources(*, continuation=False):
    # Include the verified physical and historical-policy dependency closure as well as this study.
    _, reg, _ = archive("V6.1")
    paths = set(reg["source_hashes"]) | {
        "safe_rl_v2/v6_joint_ppo.py",
        "scripts/v6_action_credit.py",
        "scripts/v6_weak_calibration.py",
        "scripts/v6_recovery_probe.py",
        "scripts/train_v6_joint.py",
        "scripts/v6_joint_stages.py",
        "scripts/v6_task_value.py",
        "scripts/v6_task_value_decision.py",
        "scripts/audit_v6_joint.py",
        "scripts/run_v6_joint.sh",
        "scripts/report_v60_seed_pairs.py",
        "scripts/report_storage_wait_million.py",
        "evaluation/research_dispatch.py",
        "evaluation/solar_accounting.py",
        "configs/experiments/v6.0-R6.json",
    }
    if continuation:
        paths.update(
            {
                "scripts/v62_resume_state.py",
                "scripts/v62_boot_resume.py",
                "scripts/v62_power_service.py",
                "scripts/audit_v62_continuation.py",
                "scripts/run_v62_million.sh",
                "configs/experiments/V6.2-million-continuation.json",
                "configs/experiments/V6.2.json",
            }
        )
    return {name: sha(ROOT / name) for name in sorted(paths)}


@torch.no_grad()
def local_credit_scores(model, batch, credit):
    """Compare action preferences on fixed physical fork returns before and after an update."""
    estimates = {}
    for index, item in credit.items():
        logits = model.parameters_for(batch[index].state)[0].double()
        c = item["sampled_compute"]
        laws = {"compute": logits[:3].softmax(0), "battery": logits[3:].reshape(3, 6)[c].softmax(0)}
        for factor, law in laws.items():
            q = item[factor + "_q"]
            if (
                q is not None
                and max(q) - min(q) > 1e-8
                and (factor == "compute" or batch[index].battery_controllable)
            ):
                estimates[f"{index}_{factor}"] = float(law @ law.new_tensor(q))
    return estimates


def fresh_registration(seed, value_run, evidence, model):
    origins, proof, base = registered()
    cfg = configure(base)
    cfg["research_scenario"] = CURRENT_SCENARIO
    cfg["training"].update(
        pv_following_action=True,
        deadline_reservation="restore-aware-exact-v2",
        joint_factor_ppo=SETTINGS.copy(),
    )
    configure_solar(cfg)
    cfg["training"]["policy"]["policy_probability"] = model.raw_probability_contract.copy()
    cfg["training"]["control_learning"].update(
        battery_support=model.battery_support.tolist(),
        initial_battery_probability=model.storage_logits[0].detach().double().softmax(0).tolist(),
    )
    cfg["training"]["economic_learning"]["actor"] = PROTOCOL
    scenario = scenario_binding(CURRENT_SCENARIO)
    value_receipt = run_path(value_run, ROOT / "runs") / "report.json"
    return dict(
        protocol=PROTOCOL,
        seed=seed,
        initialization="fresh",
        stages=list(STAGES),
        training_split="train",
        sampling_workers=3,
        batches=STAGES[-1] // BATCH_STEPS,
        source_hashes=registered_sources(),
        train_origins=origins,
        config=cfg,
        scenario=scenario,
        scenario_hash=digest([proof, scenario]),
        opportunity_run=value_run,
        opportunity_report_sha256=sha(value_receipt),
        opportunity_disposition=evidence["disposition"],
        fresh_policy_sha256=policy_state_hash(model.state_dict()),
        economic_reference="v6.0/R6",
        calibration_fraction=0.2,
        post_start_calibration=False,
        credit_schedule=dict(
            first_batches=4,
            subsequent_batch_indices_mod_8=0,
            regimes=["cheap", "expensive_with_cheaper_slot", "surplus"],
        ),
        evaluation="six train windows, three execution seeds, shared R6 opening queues",
    )


def train(folder, seed, value_run=None, *, parent=None, interrupted=None, restart=False):
    if sum(x is not None for x in (value_run, parent, interrupted)) + restart != 1:
        raise ValueError(
            "select one fresh opportunity decision, audited parent, or interrupted run"
        )
    if not restart and any(folder.iterdir()):
        raise FileExistsError(f"training output is not empty: {folder}")
    fresh = value_run is not None
    recovery = None
    if fresh:
        evidence = load_decision(value_run)
        torch.manual_seed(seed)
        model = JointPPOPolicy()
        spec = fresh_registration(seed, value_run, evidence, model)
        source_args = ["--value-run", str(value_run)]
        first_update_name = "first_update"
    elif parent is not None:
        from scripts.v62_resume_state import prepare_parent, prepare_stage_cache

        parent = Path(parent).resolve()
        parent_spec, parent_report, ck, lineage = prepare_parent(parent, seed)
        spec = dict(parent_spec)
        spec.update(
            initialization="continuation",
            lineage=lineage,
            resume_cursor=ck["cursor"],
            stages=list(CONTINUATION_STAGES),
            batches=CONTINUATION_STAGES[-1] // BATCH_STEPS,
            source_hashes=registered_sources(continuation=True),
        )
        source_args = ["--parent", str(parent)]
        first_update_name = "resumed_first_update"
        records = list(parent_report["value_diagnostics"])
        stage_reports = dict(parent_report["stages"])
    elif restart:
        from scripts.v62_boot_resume import restored

        spec, parent_report, ck, records, stage_reports, recovery = restored(folder, seed)
        source_args = ["--restart"]
        first_update_name = (
            "resumed_first_update"
            if ck["cursor"] == spec["resume_cursor"]
            else f"restart_{ck['cursor'] + 1}"
        )
    else:
        from scripts.v62_interrupted_state import prepare_interrupted

        interrupted = Path(interrupted).resolve(strict=True)
        spec, parent_report, ck, records, stage_reports, recovery = prepare_interrupted(
            interrupted, folder, seed
        )
        source_args = ["--interrupted", str(interrupted)]
        first_update_name = "recovered_first_update"
    if not fresh:
        model = JointPPOPolicy()
        model.load_state_dict(ck["policy"], strict=True)
    origins = spec["train_origins"]
    cfg = spec["config"]
    actor, critic = optimizers(model, cfg)
    rng, shuffle = _generators(seed)
    if not restart and interrupted is None:
        atomic_json(folder / "registration.json", spec)
    elif interrupted is not None:
        # Keep the original registration bytes as well as its checkpoint binding.
        registration = (interrupted / "registration.json").read_bytes()
        if json.loads(registration) != spec:
            raise ValueError("interrupted registration changed during recovery")
        (folder / "registration.json").write_bytes(registration)
        atomic_json(folder / "recovery.json", recovery)
    common = dict(
        base_dir=str(folder.parent),
        config=spec,
        seed=seed,
        command=shlex.join(
            [
                "python",
                "-m",
                "scripts.train_v6_joint",
                "--run",
                folder.name,
                "--seed",
                str(seed),
                *source_args,
            ]
        ),
        data_hash=MODEL_SHA,
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )
    start_report = {"phase": "initialization"}
    if not fresh:
        start_report = {
            "phase": "continuation",
            "resume_cursor": ck["cursor"],
            "lineage": spec["lineage"],
        }
    if interrupted is not None:
        start_report.update(phase="recovery", recovery=recovery)
    if restart:
        start_report["phase"] = "boot_resume"
    write_run(folder.name, metrics=pd.DataFrame(), report=start_report, status="running", **common)
    credit_dir = folder / "credit"
    if not restart and interrupted is None:
        credit_dir.mkdir()
    if fresh:
        cursor = 0
        energy = 50.0
        queue = mixed_queue(origins[0])
        average = np.zeros(5)
        elapsed = 0.0
        journal = digest(spec)
        records = []
        stage_reports = {}
    else:
        if parent is not None:
            prepare_stage_cache(parent, folder, parent_report)
        actor.load_state_dict(ck["actor_optimizer"])
        critic.load_state_dict(ck["critic_optimizer"])
        rng.set_state(ck["rng"])
        shuffle.set_state(ck["shuffle"])
        cursor = ck["cursor"]
        energy = ck["next_start_kwh"]
        queue = ck["next_task_queue"]
        average = np.asarray(ck["average_signal"], dtype=float)
        elapsed = ck["active_seconds"]
        journal = ck["journal"]
        calibration = parent_report["calibration"]
        torch.set_rng_state(ck["torch_rng"])
    start_cursor = cursor
    misses_total = sum(r["strict_misses"] for r in records)

    def save(name):
        save_checkpoint(
            folder / (name + ".pt"),
            dict(
                schema=PROTOCOL,
                binding=digest(spec),
                policy=model.state_dict(),
                actor_optimizer=actor.state_dict(),
                critic_optimizer=critic.state_dict(),
                rng=rng.get_state(),
                shuffle=shuffle.get_state(),
                torch_rng=torch.get_rng_state(),
                cursor=cursor,
                next_start_kwh=energy,
                next_task_queue=queue,
                active_seconds=elapsed,
                journal=journal,
                average_signal=average.tolist(),
            ),
        )

    def report():
        return dict(
            training=dict(
                batches=cursor,
                actor_steps=cursor * 192,
                critic_auxiliary_steps=cursor * 384,
                strict_misses=sum(r["strict_misses"] for r in records),
                intervention_steps=sum(r["intervention_steps"] for r in records),
                seconds=elapsed,
                end_kwh=energy,
                journal=journal,
            ),
            stages=stage_reports,
            calibration=calibration,
            value_diagnostics=records,
        )

    if fresh:
        save("initialization")
        initial_rows, *_ = sequence(
            model, cfg, torch.Generator().manual_seed(200000), origins[:4], folder, "initial"
        )
        average = opening_signal(initial_rows)
        fit_start = time.monotonic()
        calibration = fit_once(model, cfg, origins, folder / "weak_calibration", seed)
        calibration["seconds"] = time.monotonic() - fit_start
        save("fitted")
    else:
        if parent is not None:
            save("resumed")
        atomic_json(folder / "progress.json", records[-1])
    with sampling_pool(3) as pool, forbid_online_optimization():
        if fresh:
            stage_reports["fitted"] = evaluate_stage(folder, "fitted", pool)
        if restart:
            # Recover a shutdown between committing the batch and publishing its stage.
            if (
                cursor == spec["resume_cursor"] + 1
                and not (folder / "resumed_first_update.pt").exists()
            ):
                save("resumed_first_update")
            stage = f"actor_step_{cursor * BATCH_STEPS}"
            if cursor * BATCH_STEPS in spec["stages"] and stage not in stage_reports:
                if not (folder / (stage + ".pt")).exists():
                    save(stage)
                stage_reports[stage] = evaluate_stage(folder, stage, pool)
        for ix in range(start_cursor, spec["batches"]):
            started = time.monotonic()
            dates = [origins[(4 * ix + i) % len(origins)] for i in range(6)]
            before_rng = rng.get_state()
            rows, batch, next_energy, next_queue, adv, states, targets, pair = collect_batch(
                pool, model, cfg, rng, dates[:4], folder, ix, energy, queue, average
            )
            credit = {}
            receipt_hash = None
            fork_steps = 0
            if ix < 4 or ix % 8 == 0:
                tag = f"batch_{ix + 1:03}"
                credit = measure_action_credit(
                    model,
                    cfg,
                    dates,
                    queue,
                    before_rng,
                    credit_dir,
                    energy=energy,
                    expected_batch=batch,
                    tag=tag,
                )
                receipt = credit_dir / (tag + ".json")
                receipt_hash = sha(receipt)
                fork_steps = json.loads(receipt.read_text())["simulated_steps"]
            scores = local_credit_scores(model, batch, credit)
            raw_lps = torch.stack([t.old_logp for t in batch]).clone()
            value = fit_critic(
                model,
                critic,
                states,
                targets,
                pairs=[pair],
                steps=cfg["training"]["economic_repair"]["critic_steps"],
            )
            with torch.no_grad():
                current = torch.stack([model.evaluate(t.state, t.raw, t.order)[0] for t in batch])
                if not torch.equal(current, raw_lps):
                    raise ValueError("critic changed recorded raw likelihoods")
            stats = update_actor(batch, model, actor, shuffle, cfg, adv, credit=credit)
            after = local_credit_scores(model, batch, credit)
            expected_gain = {k: after[k] - v for k, v in scores.items()}
            rate = cfg["training"]["economic_repair"]["average_rate"]
            before = average.copy()
            average = (1 - rate) * average + rate * learning_signals(batch).mean(0)
            cursor = ix + 1
            energy, queue = next_energy, next_queue
            elapsed += time.monotonic() - started
            missed = sum(
                d["record"]["service"]["due_in_episode_tasks"]
                - d["record"]["service"]["on_time_due_tasks"]
                for d in rows
            )
            misses_total += missed
            row = dict(
                batch=cursor,
                actor_steps=cursor * 192,
                critic_auxiliary_steps=cursor * 384,
                seconds=elapsed,
                end_kwh=energy,
                strict_misses=missed,
                strict_misses_cumulative=misses_total,
                average_signal_before=before.tolist(),
                average_signal_after=average.tolist(),
                raw_likelihood_error=0.0,
                intervention_steps=fork_steps,
                credit_sha256=receipt_hash,
                credit_expected_gain=expected_gain,
                **stats,
                **value,
            )
            prefix = f"batch_{cursor:03}"
            atomic_json(folder / (prefix + "_stats.json"), row)
            journal = digest(
                [
                    journal,
                    *[
                        sha(folder / name)
                        for name in (
                            prefix + ".json.gz",
                            f"critic_{cursor:03}_soc10.json.gz",
                            f"critic_{cursor:03}_soc90.json.gz",
                            prefix + "_stats.json",
                        )
                    ],
                ]
            )
            records.append(row)
            save("boundary")
            atomic_json(folder / "progress.json", row)
            if cursor == start_cursor + 1:
                if restart:
                    import os

                    os.link(folder / "boundary.pt", folder / (first_update_name + ".pt"))
                else:
                    save(first_update_name)
            if cursor * 192 in spec["stages"]:
                stage = f"actor_step_{cursor * 192}"
                save(stage)
                stage_reports[stage] = evaluate_stage(folder, stage, pool)
                if cursor == 4:
                    # A genuinely measured increase in at least one economic action preference,
                    # plus actual full-window settlement effects. Keep negative outcomes visible.
                    deltas = [(k, v) for r in records for k, v in r["credit_expected_gain"].items()]
                    results = {
                        f: [v for k, v in deltas if k.endswith("_" + f)]
                        for f in ("compute", "battery")
                    }
                    directional = {
                        f: dict(
                            n=len(x),
                            improved=sum(v > 1e-9 for v in x),
                            mean_gain=float(np.mean(x)) if x else None,
                        )
                        for f, x in results.items()
                    }
                    atomic_json(folder / "short_direction.json", directional)
                    # A separate one-update fault-injection test under the same host lock.
                    # Isolate its parameters, optimizer, global Torch RNG, run directory and cost.
                    from scripts.v6_recovery_probe import probe

                    shadow_name = folder.name + "_recovery"
                    shadow = run_path(shadow_name, ROOT / "runs")
                    shadow.mkdir(exist_ok=False)
                    args = argparse.Namespace(
                        source=folder, run=shadow_name, checkpoint="fitted", seed=200041, offset=48
                    )
                    with torch.random.fork_rng(devices=[]):
                        probe(shadow, args)
                    shadow_report = json.loads((shadow / "report.json").read_text())
                    atomic_json(
                        folder / "recovery_result.json",
                        dict(
                            run=shadow_name,
                            report_sha256=sha(shadow / "report.json"),
                            measured_opportunities=shadow_report["measured_opportunities"],
                            recovery_demonstrated=shadow_report["recovery_demonstrated"],
                        ),
                    )

                    if not all(x["improved"] for x in directional.values()):
                        raise InconclusiveShortStudy(
                            f"768-step diagnostic lacks a verified favorable update: {directional}"
                        )
                print(
                    json.dumps(
                        dict(
                            stage=stage,
                            service=stage_reports[stage]["strict_service_pass"],
                            economic=stage_reports[stage]["r6_economic_pass"],
                        )
                    ),
                    flush=True,
                )
    result = report()
    if not fresh:
        result["lineage"] = spec["lineage"]
    if recovery is not None:
        result["recovery"] = recovery
    result["ppo_progress"] = stage_progress(folder, list(stage_reports))
    result["sha256"] = {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and p.name not in ("manifest.json", "metrics.parquet", "report.json", "config.yaml")
    }
    # Arrow receives scalar stats. Structured diagnostics remain in the report and batch receipts.
    metric_rows = [
        {k: v for k, v in r.items() if isinstance(v, (int, float, bool))} for r in records
    ]
    write_run(folder.name, metrics=pd.DataFrame(metric_rows), report=result, **common)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--value-run")
    source.add_argument("--parent", type=Path)
    source.add_argument("--interrupted", type=Path)
    source.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    import fcntl

    if ROOT.parent != Path("/srv/idc/training"):
        raise RuntimeError("joint training must run on the campus training host")
    folder = run_path(args.run, ROOT / "runs")
    with (ROOT.parent / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.restart:
            if (
                not folder.is_dir()
                or json.loads((folder / "manifest.json").read_bytes())["status"] != "running"
            ):
                raise ValueError("restart requires an interrupted running directory")
        else:
            folder.mkdir(exist_ok=False)
        torch.set_num_threads(1)
        try:
            with forbid_online_optimization():
                train(
                    folder,
                    args.seed,
                    args.value_run,
                    parent=args.parent,
                    interrupted=args.interrupted,
                    restart=args.restart,
                )
        except BaseException as exc:
            registration = folder / "registration.json"
            config = (
                json.loads(registration.read_text())
                if registration.exists()
                else {"seed": args.seed}
            )
            progress = folder / "progress.json"
            last = json.loads(progress.read_text()) if progress.exists() else {}
            write_run(
                folder.name,
                base_dir=str(folder.parent),
                config=config,
                metrics=pd.DataFrame(),
                seed=args.seed,
                report={
                    "error": repr(exc),
                    "last_complete_batch": last.get("batch", 0),
                    "progress": last,
                    "stage_receipts": sorted(
                        p.name
                        for p in (folder / "stages").glob("*.json")
                        if p.stem == "fitted" or p.stem.startswith("actor_step_")
                    ),
                },
                status="failed",
                failure_classification=type(exc).__name__,
                command="python -m scripts.train_v6_joint",
                data_hash=MODEL_SHA,
                scenario_hash=config.get("scenario_hash"),
                dependency_lock_hash=sha(ROOT / "uv.lock"),
            )
            if isinstance(exc, InconclusiveShortStudy):
                raise SystemExit(3) from exc
            raise
