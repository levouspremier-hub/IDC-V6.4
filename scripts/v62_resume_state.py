"""Bind a V6.2 continuation to its released, independently audited training state."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from safe_rl_v2.v6_joint_ppo import PROTOCOL, SETTINGS, JointPPOPolicy
from scenario.research_grid_pv import CURRENT_SCENARIO, scenario_binding
from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_v6_joint import checkpoint, require
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, registered
from scripts.storage_wait_service import DATES, NOISE
from scripts.v6_task_value_decision import verify_decision


def _read(path):
    return json.loads(path.read_bytes())


def _verify_source_files(spec, revision):
    # The child runner extends the budget. All other registered source bytes remain pinned.
    trainer = "scripts/train_v6_joint.py"
    hashes = spec["source_hashes"]
    for name, expected in hashes.items():
        if name != trainer:
            require(sha(ROOT / name) == expected, "parent source dependency changed: " + name)
    # The original registration did not enumerate every imported module. Also check the
    # release's existing physical model, scenario, learner, and checkpoint implementation.
    result = subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "--no-ext-diff",
            "--no-renames",
            "--diff-filter=MDT",
            revision,
            "--",
            "envs",
            "idc_model",
            "scenario",
            "safe_rl_v2",
            "evaluation",
            "scripts/ranked_dispatch_2h.py",
            "scripts/audit_economic_repair.py",
        ],
        cwd=ROOT,
        check=False,
    )
    require(result.returncode == 0, "current physical or learning source differs from V6.2")


def _verify_history(source, spec, report, audit):
    hashes = report["sha256"]
    excluded = {"manifest.json", "metrics.parquet", "report.json", "config.yaml"}
    files = {
        str(p.relative_to(source))
        for p in source.rglob("*")
        if p.is_file() and p.name not in excluded
    }
    require(files == set(hashes) and len(files) == audit["artifacts"], "parent file set differs")
    for name, expected in hashes.items():
        require(sha(source / name) == expected, "parent artifact digest differs: " + name)
    records = report["value_diagnostics"]
    count = spec["batches"]
    total = report["training"]
    require(
        len(records) == total["batches"] == count
        and records[-1] == _read(source / "progress.json"),
        "parent terminal training record differs",
    )
    journal = digest(spec)
    for cursor, stats in enumerate(records, start=1):
        prefix = f"batch_{cursor:03}"
        stats_file = prefix + "_stats.json"
        require(
            stats["batch"] == cursor and stats == _read(source / stats_file),
            "parent batch record differs: " + prefix,
        )
        journal = digest(
            [
                journal,
                hashes[prefix + ".json.gz"],
                hashes[f"critic_{cursor:03}_soc10.json.gz"],
                hashes[f"critic_{cursor:03}_soc90.json.gz"],
                hashes[stats_file],
            ]
        )
    require(
        journal == audit["journal"] == total["journal"]
        and audit["actor_steps"] == total["actor_steps"] == 192 * count
        and audit["critic_auxiliary_steps"] == total["critic_auxiliary_steps"] == 384 * count
        and audit["strict_misses"]
        == total["strict_misses"]
        == sum(r["strict_misses"] for r in records)
        and audit["intervention_steps"]
        == total["intervention_steps"]
        == sum(r["intervention_steps"] for r in records),
        "parent budget or journal differs",
    )


def prepare_parent(source: Path, seed: int):
    """Return verified registration, full results, boundary state and immutable lineage."""
    source = Path(source).resolve(strict=True)
    plan = _read(ROOT / "configs/experiments/V6.2-million-continuation.json")
    release = _read(ROOT / plan["release_config"])
    require(type(seed) is int and seed in (0, 1), "unregistered V6.2 seed")
    entry = plan["parent_runs"][str(seed)]
    audit_dir = source.with_name(source.name + "_audit")
    require(
        source.name == entry["run"]
        and release["version"] == plan["version"] == "V6.2"
        and release["protocol"] == plan["protocol"] == PROTOCOL
        and release["training_split"] == plan["split"] == "train",
        "wrong parent run or release",
    )
    lineage = dict(
        path=str(source),
        report_sha256=sha(source / "report.json"),
        checkpoint_sha256=sha(source / "boundary.pt"),
        audit_sha256=sha(audit_dir / "report.json"),
        registration_sha256=sha(source / "registration.json"),
    )
    for key in ("report_sha256", "audit_sha256", "checkpoint_sha256"):
        require(lineage[key] == entry[key], "unreleased V6.2 parent: " + key)
    report = _read(source / "report.json")
    spec = _read(source / "registration.json")
    audit = _read(audit_dir / "report.json")
    origins, proof, _ = registered()
    scenario = scenario_binding(CURRENT_SCENARIO)
    require(
        spec == yaml.safe_load((source / "config.yaml").read_text())
        and spec["seed"] == seed
        and spec["protocol"] == PROTOCOL
        and spec["initialization"] == release["initialization"] == "fresh"
        and spec["training_split"] == "train"
        and spec["sampling_workers"] == 3
        and spec["scenario"] == scenario
        and spec["scenario_hash"] == digest([proof, scenario])
        and spec["train_origins"] == origins
        and len(set(origins)) == 212
        and spec["config"]["research_scenario"] == release["scenario"] == CURRENT_SCENARIO
        and spec["config"]["training"]["deadline_reservation"] == "restore-aware-exact-v2"
        and spec["config"]["training"]["joint_factor_ppo"] == SETTINGS
        and spec["config"]["training"]["policy"]["policy_probability"]
        == JointPPOPolicy.raw_probability_contract
        and spec["batches"] == release["max_batches_per_seed"] == 521
        and release["max_actor_steps_per_seed"] == plan["parent_actor_steps"] == 100032
        and spec["stages"] == release["stage_actor_steps_per_seed"] == [768, 10176, 50112, 100032],
        "parent environment, budget or registration differs",
    )
    for folder in (source, audit_dir):
        manifest = _read(folder / "manifest.json")
        require(
            manifest["status"] == "success"
            and manifest["run_id"] == folder.name
            and manifest["seed"] == seed
            and manifest["data_hash"] == MODEL_SHA
            and manifest["revision"] == release["training_revision"]
            and manifest["scenario_hash"] == spec["scenario_hash"]
            and manifest["dependency_lock_hash"] == sha(ROOT / "uv.lock"),
            "invalid V6.2 manifest: " + folder.name,
        )
    require(
        audit["verification_passed"] is True
        and audit["fresh_seed_verified"] == seed
        and audit["source"] == source.name
        and audit["protocol"] == PROTOCOL
        and audit["initialization"] == "fresh"
        and yaml.safe_load((audit_dir / "config.yaml").read_text())
        == {"source": source.name, "source_report_sha256": lineage["report_sha256"]}
        and report["sha256"]["registration.json"] == lineage["registration_sha256"]
        and report["sha256"]["actor_step_100032.pt"] == lineage["checkpoint_sha256"],
        "parent audit or checkpoint registration differs",
    )
    decision_path = source.parent / spec["opportunity_run"] / "report.json"
    require(
        sha(decision_path) == spec["opportunity_report_sha256"],
        "parent opportunity receipt changed",
    )
    decision = verify_decision(decision_path)
    require(
        decision["supports_controlled_learning_diagnostic"]
        and spec["opportunity_disposition"] == decision["disposition"],
        "parent opportunity decision differs",
    )
    _verify_source_files(spec, release["training_revision"])
    _verify_history(source, spec, report, audit)
    # checkpoint() strictly loads policy, both optimizers and all three RNG snapshots.
    # It instantiates a temporary model, so keep the caller's global RNG untouched.
    with torch.random.fork_rng(devices=[]):
        ck = checkpoint(source, spec, "boundary", spec["batches"])
    last = report["value_diagnostics"][-1]
    final_day = traces(source / f"batch_{spec['batches']:03}.json.gz")[-1]
    require(
        ck["journal"] == report["training"]["journal"]
        and ck["next_task_queue"] == final_day["next_task_queue"]
        and ck["next_task_queue"]["next_origin"] == origins[4 * ck["cursor"] % len(origins)]
        and ck["next_start_kwh"] == last["end_kwh"] == report["training"]["end_kwh"]
        and ck["active_seconds"] == last["seconds"] == report["training"]["seconds"]
        and ck["average_signal"] == last["average_signal_after"],
        "boundary checkpoint differs from the final physical trajectory",
    )
    return spec, report, ck, lineage


def prepare_stage_cache(source: Path, folder: Path, parent_report):
    """Copy the frozen stage references and historical summaries without modifying their source."""
    source = Path(source).resolve(strict=True)
    folder = Path(folder).resolve(strict=True)
    destination = folder / "stages"
    if folder.is_relative_to(source) or destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"stage cache destination must be new and outside the parent: {destination}"
        )
    checksums = parent_report["sha256"]
    stages = (
        "fitted",
        "actor_step_768",
        "actor_step_10176",
        "actor_step_50112",
        "actor_step_100032",
    )
    require(set(parent_report["stages"]) == set(stages), "parent historical stages differ")
    arms = ("fixed", "joint_rule", "R6", "fitted", "edf_R6", "edf_fitted")
    with TemporaryDirectory(dir=folder, prefix=".stage-cache-") as temporary:
        scratch = Path(temporary) / "stages"
        scratch.mkdir()

        def copy_verified(name):
            dest = scratch / name
            shutil.copyfile(source / "stages" / name, dest)
            require(
                sha(dest) == checksums["stages/" + name], "invalid frozen stage artifact: " + name
            )
            return dest

        for stage in stages:
            receipt = _read(copy_verified(stage + ".json"))
            require(receipt["summary"] == parent_report["stages"][stage], "stage summary changed")
        for offset in DATES:
            for noise in NOISE:
                prefix = f"{offset}_{noise}_"
                references = _read(copy_verified(prefix + "references.json"))
                expected = {
                    prefix + arm + suffix + ".json.gz" for arm in arms for suffix in ("", "_tail")
                }
                require(set(references) == expected, "incomplete frozen reference cache: " + prefix)
                for name in sorted(expected):
                    require(
                        references[name] == checksums["stages/" + name],
                        "parent reference hashes differ",
                    )
                    copy_verified(name)
        scratch.rename(destination)
