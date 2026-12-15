"""Recover the committed V6.2 seed-0 PPO prefix from the recorded WSL interruption."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_v6_joint import checkpoint, require
from scripts.audit_v62_continuation import batch_files, check_handoff
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT
from scripts.storage_wait_service import DATES, NOISE
from scripts.v6_joint_stages import assess_stage
from scripts.v62_resume_state import prepare_parent

CONFIG = "configs/experiments/V6.2-recovery-2808.json"
RECOVERY_CODE = {"scripts/v62_interrupted_state.py", CONFIG}
CHANGED_ORCHESTRATION = {
    "scripts/train_v6_joint.py",
    "scripts/audit_v62_continuation.py",
    "scripts/run_v62_million.sh",
}
REFERENCE_ARMS = ("fixed", "joint_rule", "R6", "fitted", "edf_R6", "edf_fitted")


def _read(path):
    return json.loads(path.read_bytes())


def _revision(tree):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()


def _git_hash(tree, revision, name):
    data = subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{name}"], cwd=tree)
    return hashlib.sha256(data).hexdigest()


def _origin(source, seed, plan):
    tree = Path(plan["original_workspace"]).resolve(strict=True)
    require(
        type(seed) is int
        and seed == plan["seed"] == 0
        and source == tree / "runs" / plan["original_run"]
        and _revision(tree) == plan["original_revision"],
        "wrong interrupted run, revision, or seed",
    )
    for name, expected in plan["hashes"].items():
        require(sha(source / name) == expected, "changed interrupted anchor: " + name)
    spec = _read(source / "registration.json")
    manifest = _read(source / "manifest.json")
    require(
        manifest["status"] == "running"
        and manifest["seed"] == spec["seed"] == seed
        and manifest["revision"] == plan["original_revision"]
        and manifest["run_id"] == source.name
        and yaml.safe_load((source / "config.yaml").read_text()) == spec
        and spec["initialization"] == "continuation"
        and spec["resume_cursor"] == 521
        and spec["batches"] == 5209
        and plan["actor_steps"] == 192 * plan["cursor"] == 539136
        and not (source / f"batch_{plan['cursor'] + 1:03}_stats.json").exists(),
        "wrong interrupted registration or a later committed batch exists",
    )
    for name, expected in spec["source_hashes"].items():
        require(
            sha(tree / name) == expected == _git_hash(tree, plan["original_revision"], name),
            "unbound original execution source: " + name,
        )
    return spec


def _runtime(spec, revision, tree=ROOT):
    hashes = {}
    for name in sorted(set(spec["source_hashes"]) | RECOVERY_CODE):
        hashes[name] = sha(tree / name)
        require(
            hashes[name] == _git_hash(tree, revision, name), "uncommitted recovery code: " + name
        )
        if name not in CHANGED_ORCHESTRATION | RECOVERY_CODE:
            require(
                hashes[name] == spec["source_hashes"][name], "learning dependency changed: " + name
            )
    return hashes


def _stage_files(parent_report, steps):
    """Enumerate only the stage inputs and complete evaluations needed by the continuation."""
    inherited = {f"stages/{stage}.json" for stage in parent_report["stages"]}
    raw = set()
    for date in DATES:
        for noise in NOISE:
            prefix = f"stages/{date}_{noise}_"
            inherited.add(prefix + "references.json")
            for suffix in (".json.gz", "_tail.json.gz"):
                inherited.update(prefix + arm + suffix for arm in REFERENCE_ARMS)
                for n in steps:
                    for arm in (f"actor_step_{n}", f"edf_actor_step_{n}"):
                        raw.add(prefix + arm + suffix)
    return inherited, raw


def _artifacts(spec, parent_report, cursor):
    origin = spec["resume_cursor"]
    steps = [s for s in spec["stages"] if origin * 192 < s <= cursor * 192]
    inherited, raw = _stage_files(parent_report, steps)
    names = inherited | raw | {"resumed.pt", "resumed_first_update.pt", "recovery_boundary.pt"}
    for n in steps:
        names.update({f"stages/actor_step_{n}.json", f"actor_step_{n}.pt"})
    for i in range(origin + 1, cursor + 1):
        names.update(batch_files(i))
        if (i - 1) % 8 == 0:
            names.add(f"credit/batch_{i:03}.json")
    return names, inherited, raw, steps


def _history(folder, spec, ck, records, hashes, stop, steps):
    first = spec["resume_cursor"]
    journal = ck["journal"]
    previous = records[-1]
    require(len(records) == first == ck["cursor"], "invalid interrupted parent history")
    snapshots = {n // 192: f"actor_step_{n}" for n in steps}
    snapshots[first + 1] = "resumed_first_update"
    snapshots[stop] = "recovery_boundary"
    for i in range(first + 1, stop + 1):
        names = batch_files(i)
        row = _read(folder / names[-1])
        require(
            row["batch"] == i
            and row["actor_steps"] == 192 * i
            and row["critic_auxiliary_steps"] == 384 * i
            and row["average_signal_before"] == previous["average_signal_after"]
            and row["strict_misses_cumulative"]
            == previous["strict_misses_cumulative"] + row["strict_misses"]
            and row["raw_likelihood_error"] == 0
            and row["seconds"] > previous["seconds"],
            "invalid interrupted training stats: " + names[-1],
        )
        credit = f"credit/batch_{i:03}.json"
        if (i - 1) % 8 == 0:
            require(
                hashes[credit] == row["credit_sha256"]
                and _read(folder / credit)["simulated_steps"] == row["intervention_steps"],
                "changed interrupted action credit: " + credit,
            )
        else:
            require(
                row["credit_sha256"] is None and row["intervention_steps"] == 0,
                "unexpected interrupted action credit: " + credit,
            )
        journal = digest([journal, *(hashes[name] for name in names)])
        if i in snapshots:
            ck = checkpoint(folder, spec, snapshots[i], i)
            day = traces(folder / names[0])[-1]
            require(
                ck["journal"] == journal
                and ck["active_seconds"] == row["seconds"]
                and ck["next_start_kwh"] == row["end_kwh"] == day["inventory"]["final_energy_kwh"]
                and ck["next_task_queue"] == day["next_task_queue"]
                and ck["next_task_queue"]["next_origin"]
                == spec["train_origins"][4 * i % len(spec["train_origins"])]
                and ck["average_signal"] == row["average_signal_after"],
                "interrupted checkpoint does not commit this history: " + snapshots[i],
            )
        records.append(row)
        previous = row
    return ck


def _verify_prefix(folder, spec, parent_spec, parent_report, parent_ck, plan):
    names, inherited, raw, steps = _artifacts(spec, parent_report, plan["cursor"])
    hashes = {name: sha(folder / name) for name in sorted(names)}
    for name in inherited:
        require(hashes[name] == parent_report["sha256"][name], "changed parent stage: " + name)
    require(
        digest({k: hashes[k] for k in raw}) == plan["stage_trace_set_sha256"],
        "interrupted stage traces changed",
    )
    for name in names:
        anchor = "boundary.pt" if name == "recovery_boundary.pt" else name
        if anchor in plan["hashes"]:
            require(hashes[name] == plan["hashes"][anchor], "changed recovered anchor: " + name)
    reports = dict(parent_report["stages"])
    for n in steps:
        stage = f"actor_step_{n}"
        receipt = _read(folder / "stages" / (stage + ".json"))
        require(
            receipt["summary"] == json.loads(json.dumps(assess_stage(receipt["cases"], stage))),
            "invalid interrupted stage summary: " + stage,
        )
        reports[stage] = receipt["summary"]
    records = list(parent_report["value_diagnostics"])
    with torch.random.fork_rng(devices=[]):
        resumed = checkpoint(folder, spec, "resumed", spec["resume_cursor"])
        check_handoff(parent_ck, resumed, parent_spec, spec)
        ck = _history(folder, spec, resumed, records, hashes, plan["cursor"], steps)
    require(
        ck["journal"] == plan["journal"]
        and plan["hashes"]["progress.json"] == hashes[batch_files(ck["cursor"])[-1]],
        "interrupted prefix does not reach the recorded boundary",
    )
    return ck, records, reports, hashes


def _receipt(source, plan, hashes, runtime_revision, runtime_hashes):
    return dict(
        source=str(source),
        original_revision=plan["original_revision"],
        cursor=plan["cursor"],
        actor_steps=plan["actor_steps"],
        journal=plan["journal"],
        registration_sha256=plan["hashes"]["registration.json"],
        boundary_sha256=plan["hashes"]["boundary.pt"],
        copied_files=len(hashes),
        copied_sha256=digest(hashes),
        runtime_revision=runtime_revision,
        runtime_source_hashes=runtime_hashes,
        config_sha256=sha(ROOT / CONFIG),
    )


def prepare_interrupted(source: Path, folder: Path, seed: int):
    """Verify and publish only the committed prefix in a new run, keeping its original binding."""
    source = Path(source).resolve(strict=True)
    folder = Path(folder).resolve(strict=True)
    plan = _read(ROOT / CONFIG)
    require(
        not folder.is_relative_to(source.parent.parent) and not any(folder.iterdir()),
        "recovery needs an empty new output outside the interrupted worktree",
    )
    spec = _origin(source, seed, plan)
    runtime_revision = _revision(ROOT)
    runtime = _runtime(spec, runtime_revision)
    parent_spec, parent_report, parent_ck, lineage = prepare_parent(
        Path(spec["lineage"]["path"]), seed
    )
    require(lineage == spec["lineage"], "interrupted parent lineage differs")
    names = _artifacts(spec, parent_report, plan["cursor"])[0]
    with TemporaryDirectory(dir=folder.parent, prefix=".v62-recovery-") as tmp:
        scratch = Path(tmp) / "prefix"
        scratch.mkdir()
        for name in sorted(names):
            original = "boundary.pt" if name == "recovery_boundary.pt" else name
            target = scratch / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / original, target)
        ck, records, stages, hashes = _verify_prefix(
            scratch, spec, parent_spec, parent_report, parent_ck, plan
        )
        require(records[-1] == _read(source / "progress.json"), "interrupted progress moved")
        receipt = _receipt(source, plan, hashes, runtime_revision, runtime)
        scratch.replace(folder)
    return spec, parent_report, ck, records, stages, receipt


def verify_recovery_receipt(child: Path, spec: dict, receipt: dict, *, execution_tree=ROOT):
    """Independently bind the recovered prefix in a finished run to the pinned original."""
    plan = _read(ROOT / CONFIG)
    source = Path(receipt["source"]).resolve(strict=True)
    require(_origin(source, spec["seed"], plan) == spec, "recovered registration differs")
    runtime = _runtime(spec, receipt["runtime_revision"], execution_tree)
    parent = Path(spec["lineage"]["path"])
    require(
        sha(parent / "report.json") == spec["lineage"]["report_sha256"]
        and sha(parent / "boundary.pt") == spec["lineage"]["checkpoint_sha256"]
        and sha(parent / "registration.json") == spec["lineage"]["registration_sha256"],
        "changed independently audited parent",
    )
    parent_spec, parent_report = _read(parent / "registration.json"), _read(parent / "report.json")
    with torch.random.fork_rng(devices=[]):
        parent_ck = checkpoint(parent, parent_spec, "boundary", spec["resume_cursor"])
    _, _, _, hashes = _verify_prefix(child, spec, parent_spec, parent_report, parent_ck, plan)
    require(
        receipt == _receipt(source, plan, hashes, receipt["runtime_revision"], runtime),
        "recovery receipt differs from committed files or executing code",
    )
