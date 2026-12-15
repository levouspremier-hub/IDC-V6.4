"""Verify a V6.2 million-step continuation from its audited 100,032-step parent."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from runs.writer import run_path, write_run
from safe_rl_v2.grid_pv_learning import fit_critic
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.v6_joint_ppo import PROTOCOL, JointPPOPolicy, optimizers, update_actor
from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_v6_joint import (
    check_credit,
    check_rows,
    check_stage,
    checkpoint,
    require,
    require_close,
)
from scripts.joint_sampling import collect_batch
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.report_storage_wait_million import read
from scripts.v6_action_credit import measure_action_credit
from scripts.v6_joint_stages import stage_progress

RESUME_CURSOR = 521
STAGES = (250176, 500160, 750144, 1000128)
TOTAL_BATCHES = 5209
BATCH_STEPS = 192
WRITER_FILES = {"manifest.json", "metrics.parquet", "report.json", "config.yaml"}
INTERRUPTED_CURSOR = 2808
ORIGINAL_REVISION = "f8560b447ac16c98f6ac67726ae148e51b1dabca"
ORIGINAL_CONTINUATION_FILES = {
    "scripts/v62_resume_state.py",
    "scripts/audit_v62_continuation.py",
    "scripts/run_v62_million.sh",
    "configs/experiments/V6.2-million-continuation.json",
    "configs/experiments/V6.2.json",
}


def same_state(a, b):
    """Include tensor dtype, all optimizer slots, scalar fields and every RNG byte."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same_state(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, (tuple, list)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same_state(x, y) for x, y in zip(a, b, strict=True))
        )
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    return type(a) is type(b) and a == b


def check_handoff(parent, resumed, parent_spec, child_spec):
    require(
        parent["binding"] == digest(parent_spec),
        "parent checkpoint is not bound to its registration",
    )
    require(
        resumed["binding"] == digest(child_spec) != parent["binding"],
        "invalid child registration binding",
    )
    require(parent["cursor"] == RESUME_CURSOR, "unexpected handoff cursor")
    require(
        same_state(dict(parent, binding=resumed["binding"]), resumed),
        "resumed state differs from parent",
    )


def batch_files(cursor):
    return (
        f"batch_{cursor:03}.json.gz",
        f"critic_{cursor:03}_soc10.json.gz",
        f"critic_{cursor:03}_soc90.json.gz",
        f"batch_{cursor:03}_stats.json",
    )


def verify_artifacts(source, hashes, inherited):
    files = {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()} - WRITER_FILES
    require(files == set(hashes), "continuation artifact inventory differs")
    for name in files:
        require(sha(source / name) == hashes[name], "changed continuation artifact: " + name)
        if name.startswith("stages/") and name in inherited:
            require(hashes[name] == inherited[name], "historical stage evidence changed: " + name)
    require(
        not any(name in files for name in ("initialization.pt", "fitted.pt", "first_update.pt")),
        "unexpected fresh training state",
    )
    return len(files)


def check_economic_ledger(days):
    """Reconstruct signed bills, wear and emissions from the PV60 half-hour grid ledger."""
    for row in days:
        totals = np.zeros(4)
        for s in row["action_trace"]:
            grid = s["grid_kw"] * 0.5
            bill = s["price_sgd_per_kwh"] * grid
            wear = 0.02 * (s["charge_kwh"] + s["discharge_kwh"])
            carbon = 0.402 * grid
            for value, name in ((bill, "purchase_sgd"), (wear, "wear_sgd"), (carbon, "carbon_kg")):
                require_close(value, s[name], "incorrect slot " + name)
            totals += (grid, bill, wear, carbon)
        for n, k in zip(
            totals,
            ("grid_energy_kwh", "purchase_cost_sgd", "bess_degradation_cost_sgd", "carbon_kg_co2e"),
            strict=True,
        ):
            require_close(n, row["record"][k], "incorrect daily " + k)


def updated_average(main, previous, rate):
    from scripts.train_v6_joint import opening_signal

    signals = opening_signal(main)
    signals[1] = sum(d["overdue_task_steps"] for d in main) / BATCH_STEPS
    return (1 - rate) * previous + rate * signals


def recovery_receipt(source, report, spec):
    """Accept the registered seed-0 incident only when all recovery evidence is present."""
    names = ("recovery.json", "recovery_boundary.pt", "recovered_first_update.pt")
    markers = [(source / name).is_file() for name in names]
    if "recovery" not in report and not any(markers):
        return None
    require(
        all(markers) and "recovery" in report and spec["seed"] == 0,
        "unexpected or incomplete recovery evidence",
    )
    receipt = read(source / names[0])
    require(
        isinstance(receipt, dict)
        and receipt == report["recovery"]
        and receipt["cursor"] == INTERRUPTED_CURSOR
        and receipt["actor_steps"] == INTERRUPTED_CURSOR * BATCH_STEPS
        and receipt["original_revision"] == ORIGINAL_REVISION,
        "unregistered recovery boundary",
    )
    from scripts.v62_interrupted_state import verify_recovery_receipt

    if (source / "restart_3136.pt").exists():
        from scripts.v62_boot_resume import LEGACY_REVISION, ORIGINAL, ORIGINAL_SHA

        require(
            sha(source / "restart_3136.pt") == ORIGINAL_SHA
            and receipt == read(ORIGINAL / "recovery.json")
            and receipt["runtime_revision"] == LEGACY_REVISION,
            "invalid inherited recovery",
        )
        verify_recovery_receipt(source, spec, receipt, execution_tree=ORIGINAL.parent.parent)
    else:
        verify_recovery_receipt(source, spec, receipt)
    return receipt


def original_source_hashes(parent_spec):
    """Pin both the original file set and every Git blob before accepting interrupted history."""
    names = set(parent_spec["source_hashes"]) | ORIGINAL_CONTINUATION_FILES
    return {
        name: hashlib.sha256(
            subprocess.check_output(
                ["git", "cat-file", "blob", f"{ORIGINAL_REVISION}:{name}"],
                cwd=ROOT,
            )
        ).hexdigest()
        for name in sorted(names)
    }


def replay_credit(folder, source, spec, before, dates, model, batch, stats):
    ix = before["cursor"]
    name = f"batch_{ix + 1:03}"
    saved = source / "credit" / (name + ".json")
    if ix % 8:
        require(stats["credit_sha256"] is None and not saved.exists(), "off-schedule replay credit")
        return {}
    require(sha(saved) == stats["credit_sha256"], "unbound original replay credit")
    tag = "credit_replay_" + name
    credit = measure_action_credit(
        model,
        spec["config"],
        dates,
        before["next_task_queue"],
        before["rng"],
        folder,
        expected_batch=batch,
        energy=before["next_start_kwh"],
        tag=tag,
    )
    require(
        read(folder / (tag + ".json")) == read(saved),
        "replayed actions, opportunities or six-day economic credit differ: " + name,
    )
    return credit


def replay_first(folder, source, spec, before, after, stats):
    """Reconstruct the first new main batch and both critic branches without reading its samples."""
    model = JointPPOPolicy()
    model.load_state_dict(before["policy"], strict=True)
    cfg = spec["config"]
    actor, critic = optimizers(model, cfg)
    actor.load_state_dict(before["actor_optimizer"])
    critic.load_state_dict(before["critic_optimizer"])
    rng, shuffle = torch.Generator(), torch.Generator()
    rng.set_state(before["rng"])
    shuffle.set_state(before["shuffle"])
    torch.set_rng_state(before["torch_rng"])
    ix = before["cursor"]
    origins = spec["train_origins"]
    dates = [origins[(4 * ix + i) % len(origins)] for i in range(6)]
    _, batch, energy, queue, adv, states, targets, pair = collect_batch(
        None,
        model,
        cfg,
        rng,
        dates[:4],
        folder,
        ix,
        before["next_start_kwh"],
        before["next_task_queue"],
        np.array(before["average_signal"]),
    )
    # Realized actions, raw compute/battery, task permutation, raw log-probability,
    # service and physical ledgers must coincide even when represented by separate workers.
    for name in batch_files(ix + 1)[:3]:
        original, repeated = traces(source / name), traces(folder / name)
        for a, b in zip(original, repeated, strict=True):
            require(
                digest(a["action_trace"]) == digest(b["action_trace"])
                and a["next_task_queue"] == b["next_task_queue"],
                "first resumed trajectory failed replay: " + name,
            )
    require(
        queue == after["next_task_queue"] and energy == after["next_start_kwh"],
        "first resumed closing state differs",
    )
    from scripts.train_v6_joint import local_credit_scores

    credit = replay_credit(folder, source, spec, before, dates, model, batch, stats)
    prior_scores = local_credit_scores(model, batch, credit)
    value = fit_critic(
        model,
        critic,
        states,
        targets,
        pairs=[pair],
        steps=cfg["training"]["economic_repair"]["critic_steps"],
    )
    with torch.no_grad():
        for t in batch:
            require(
                torch.equal(model.evaluate(t.state, t.raw, t.order)[0], t.old_logp)
                and torch.equal(model.battery_logprob(t.state, t.raw), t.old_battery_logp),
                "first resumed raw likelihood failed replay",
            )
    actor_stats = update_actor(batch, model, actor, shuffle, cfg, adv, credit=credit)
    scores = local_credit_scores(model, batch, credit)
    require(
        {k: scores[k] - v for k, v in prior_scores.items()} == stats["credit_expected_gain"],
        "first resumed preference changes differ from replay",
    )
    for k, v in {**value, **actor_stats}.items():
        require(v == stats[k], "first resumed optimizer statistic differs: " + k)
    for k, obj in (
        ("policy", model.state_dict()),
        ("actor_optimizer", actor.state_dict()),
        ("critic_optimizer", critic.state_dict()),
        ("rng", rng.get_state()),
        ("shuffle", shuffle.get_state()),
        ("torch_rng", torch.get_rng_state()),
    ):
        require(same_state(obj, after[k]), "first resumed optimizer replay differs: " + k)


def check_remaining_batches(source, spec, report, parent_total, initial, recovery):
    cfg, origins = spec["config"], spec["train_origins"]
    average = np.array(initial["average_signal"])
    energy, opening = initial["next_start_kwh"], initial["next_task_queue"]
    elapsed, journal = initial["active_seconds"], initial["journal"]
    missed, fork_steps = parent_total["strict_misses"], parent_total["intervention_steps"]
    records, hashes = report["value_diagnostics"], report["sha256"]
    milestones = {}
    final_stage = None
    for i in range(RESUME_CURSOR, TOTAL_BATCHES):
        cursor = i + 1
        names = batch_files(cursor)
        stats = read(source / names[-1])
        require(
            stats == records[i]
            and stats["batch"] == cursor
            and stats["actor_steps"] == cursor * BATCH_STEPS
            and stats["critic_auxiliary_steps"] == cursor * 2 * BATCH_STEPS
            and stats["raw_likelihood_error"] == 0.0,
            "invalid batch identity, budget or raw probabilities",
        )
        require(
            stats["seconds"] > elapsed and np.array_equal(average, stats["average_signal_before"]),
            "discontinuous training state",
        )
        for filename, soc in zip(names[1:3], (10.0, 90.0), strict=True):
            branch = traces(source / filename)
            check_rows(branch, origins, cursor, opening, soc)
            check_economic_ledger(branch)
            del branch
        main = traces(source / names[0])
        check_economic_ledger(main)
        key = f"credit/batch_{cursor:03}.json"
        if i % 8 == 0:
            credit = read(source / key)
            require(
                hashes[key] == stats["credit_sha256"]
                and credit["queue_sha256"] == digest(opening)
                and credit["dates"] == [origins[(4 * i + j) % len(origins)] for j in range(6)]
                and credit["energy"] == energy
                and stats["intervention_steps"] == credit["simulated_steps"],
                "continuation action credit is unbound",
            )
            check_credit(credit, main)
        else:
            require(
                key not in hashes
                and stats["credit_sha256"] is None
                and stats["intervention_steps"] == 0
                and stats["credit_expected_gain"] == {},
                "off-schedule continuation credit",
            )
        opening, energy, misses = check_rows(main, origins, cursor, opening, energy)
        missed += misses
        fork_steps += stats["intervention_steps"]
        require(
            stats["strict_misses"] == misses
            and stats["strict_misses_cumulative"] == missed
            and stats["end_kwh"] == energy,
            "continuation task or SOC totals differ",
        )
        expected = updated_average(
            main, average, cfg["training"]["economic_repair"]["average_rate"]
        )
        require(
            np.allclose(expected, stats["average_signal_after"], rtol=0.0, atol=1e-11),
            "incorrect continuation signal average",
        )
        average = np.array(stats["average_signal_after"])
        elapsed = stats["seconds"]
        journal = digest([journal, *(hashes[name] for name in names)])
        labels = []
        if f"restart_{cursor}.pt" in hashes:
            labels.append(f"restart_{cursor}")
        if cursor == RESUME_CURSOR + 1:
            labels.append("resumed_first_update")
        if recovery is not None:
            if cursor == recovery["cursor"]:
                require(
                    journal == recovery["journal"]
                    and hashes["recovery_boundary.pt"] == recovery["boundary_sha256"],
                    "recovered physical and journal boundary differs from original",
                )
                labels.append("recovery_boundary")
            if cursor == recovery["cursor"] + 1:
                labels.append("recovered_first_update")
        if cursor * BATCH_STEPS in STAGES:
            labels.append(f"actor_step_{cursor * BATCH_STEPS}")
        if cursor == TOTAL_BATCHES:
            labels.append("boundary")
        for label in labels:
            ck = checkpoint(source, spec, label, cursor)
            require(
                ck["journal"] == journal
                and ck["active_seconds"] == elapsed
                and ck["next_task_queue"] == opening
                and ck["next_start_kwh"] == energy
                and np.array_equal(ck["average_signal"], average),
                "unbound checkpoint: " + label,
            )
            if label in ("resumed_first_update", "recovery_boundary", "recovered_first_update"):
                milestones[label] = ck
            if cursor == TOTAL_BATCHES:
                if final_stage is None:
                    final_stage = ck
                else:
                    require(
                        same_state(final_stage, ck),
                        "terminal stage and boundary checkpoint states differ",
                    )
    expected_total = dict(
        batches=TOTAL_BATCHES,
        actor_steps=TOTAL_BATCHES * BATCH_STEPS,
        critic_auxiliary_steps=TOTAL_BATCHES * BATCH_STEPS * 2,
        strict_misses=missed,
        intervention_steps=fork_steps,
        seconds=elapsed,
        end_kwh=energy,
        journal=journal,
    )
    require(
        all(report["training"][k] == v for k, v in expected_total.items()),
        "terminal continuation accounting mismatch",
    )
    return milestones


def audit(folder, source):
    from scripts.train_v6_joint import registered_sources
    from scripts.v62_resume_state import prepare_parent

    torch.set_num_threads(1)
    spec, report = read(source / "registration.json"), read(source / "report.json")
    lineage = spec["lineage"]
    parent_spec, parent_report, parent_ck, expected_lineage = prepare_parent(
        Path(lineage["path"]), spec["seed"]
    )
    require(
        expected_lineage == lineage == report["lineage"],
        "parent audit or continuation lineage changed",
    )
    recovery = recovery_receipt(source, report, spec)
    source_hashes = (
        registered_sources(continuation=True)
        if recovery is None
        else original_source_hashes(parent_spec)
    )
    expected = dict(
        parent_spec,
        initialization="continuation",
        lineage=lineage,
        resume_cursor=RESUME_CURSOR,
        stages=list(STAGES),
        batches=TOTAL_BATCHES,
        source_hashes=source_hashes,
    )
    require(
        expected == spec and yaml.safe_load((source / "config.yaml").read_text()) == spec,
        "unexpected continuation registration",
    )
    manifest = read(source / "manifest.json")
    if recovery is not None:
        original = Path(recovery["source"])
        require(
            (
                manifest["revision"] == recovery["runtime_revision"]
                or (
                    (source / "restart_3136.pt").exists()
                    and manifest["revision"]
                    == subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip()
                )
            )
            and spec == read(original / "registration.json")
            and sha(source / "registration.json") == recovery["registration_sha256"]
            and sha(original / "boundary.pt") == recovery["boundary_sha256"],
            "original registration, interrupted boundary or recovery execution revision changed",
        )
    require(
        manifest["run_id"] == source.name
        and manifest["status"] == "success"
        and manifest["seed"] == spec["seed"]
        and manifest["dependency_lock_hash"] == sha(ROOT / "uv.lock")
        and manifest["data_hash"] == MODEL_SHA
        and manifest["scenario_hash"] == spec["scenario_hash"],
        "completed continuation manifest is unbound",
    )
    n_artifacts = verify_artifacts(source, report["sha256"], parent_report["sha256"])
    resumed = checkpoint(source, spec, "resumed", RESUME_CURSOR)
    check_handoff(parent_ck, resumed, parent_spec, spec)
    records = report["value_diagnostics"]
    require(
        len(records) == TOTAL_BATCHES
        and records[:RESUME_CURSOR] == parent_report["value_diagnostics"]
        and report["calibration"] == parent_report["calibration"]
        and read(source / "progress.json") == records[-1],
        "altered parent history or incomplete continuation records",
    )
    scalar_rows = [
        {k: v for k, v in r.items() if isinstance(v, (int, float, bool))} for r in records
    ]
    pd.testing.assert_frame_equal(
        pd.read_parquet(source / "metrics.parquet"), pd.DataFrame(scalar_rows), check_exact=True
    )
    checkpoints = check_remaining_batches(
        source, spec, report, parent_report["training"], resumed, recovery
    )
    replay_first(
        folder, source, spec, resumed, checkpoints["resumed_first_update"], records[RESUME_CURSOR]
    )
    if recovery is not None:
        replay_first(
            folder,
            source,
            spec,
            checkpoints["recovery_boundary"],
            checkpoints["recovered_first_update"],
            records[recovery["cursor"]],
        )
    names = list(parent_report["stages"]) + [f"actor_step_{s}" for s in STAGES]
    require(set(names) == set(report["stages"]), "stage list differs")
    for name, summary in parent_report["stages"].items():
        require(
            report["stages"][name]
            == summary
            == read(source / "stages" / (name + ".json"))["summary"],
            "inherited stage verdict changed",
        )
    for n in STAGES:
        name = f"actor_step_{n}"
        ck = checkpoint(source, spec, name, n // BATCH_STEPS)
        require(
            check_stage(source, name, folder, ck, spec["config"]) == report["stages"][name],
            "stage audit differs: " + name,
        )
    require(
        json.loads(json.dumps(stage_progress(source, names))) == report["ppo_progress"],
        "trajectory comparison differs",
    )
    summary = dict(
        verification_passed=True,
        source=source.name,
        initialization="continuation",
        protocol=PROTOCOL,
        seed=spec["seed"],
        lineage=lineage,
        resumed_from_steps=RESUME_CURSOR * BATCH_STEPS,
        first_replayed_batch=RESUME_CURSOR + 1,
        first_batch_raw_error=0.0,
        first_batch_log_probability_error=0.0,
        artifacts=n_artifacts,
        source_files=len(spec["source_hashes"]),
        stages=names,
        **report["training"],
        engineering_pass=report["stages"][names[-1]]["engineering_pass"],
    )
    if recovery is not None:
        summary["recovery"] = recovery
        summary["replayed_updates"] = [RESUME_CURSOR + 1, recovery["cursor"] + 1]
        summary["replayed_credit_sha256"] = records[recovery["cursor"]]["credit_sha256"]
    write_run(
        folder.name,
        config=dict(
            source=source.name, source_report_sha256=sha(source / "report.json"), lineage=lineage
        ),
        metrics=pd.DataFrame([dict(steps=s) for s in STAGES]),
        report=summary,
        seed=spec["seed"],
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
        command=(
            f"python -m scripts.audit_v62_continuation --source {source.name} --run {folder.name}"
        ),
    )
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    with forbid_online_optimization():
        guarded(args.run, audit, run_path(args.source, ROOT / "runs"))


if __name__ == "__main__":
    main()
