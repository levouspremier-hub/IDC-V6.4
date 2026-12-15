"""Restore a committed PPO boundary after a host stop in the two-seed V6.2 run."""

import json
import os
from pathlib import Path
from tempfile import mkdtemp

from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_v6_joint import checkpoint, require
from scripts.audit_v62_continuation import batch_files, check_handoff
from scripts.ranked_experiment import digest
from scripts.v62_resume_state import prepare_parent

LEGACY_REVISION = "62697a768c0a508e6c56981f9532e76e839831fb"
ORIGINAL = Path("/srv/idc/training/v62-recovery19/runs/v62_recovery_19_s0")
ORIGINAL_SHA = "c08c2ff00249b1617f8f1dbb3e28b367cefa25040f0d89c029548a27ef69e8fb"


def read(path):
    return json.loads(path.read_bytes())


def set_aside(folder, paths):
    """Preserve partial outputs outside the scientific artifact inventory."""
    paths = [p for p in paths if p.exists()]
    if paths:
        archive = Path(mkdtemp(prefix=folder.name + "_partial_", dir=folder.parent))
        for p in paths:
            dest = archive / p.relative_to(folder)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)


def restored(folder, seed):
    spec = read(folder / "registration.json")
    parent_spec, report, parent, lineage = prepare_parent(Path(spec["lineage"]["path"]), seed)
    require(spec["lineage"] == lineage and spec["seed"] == seed, "unexpected restart parent")
    from scripts.train_v6_joint import registered_sources

    current = registered_sources(continuation=True)
    if seed == 0:
        require(
            sha(folder / "registration.json") == sha(ORIGINAL / "registration.json")
            and sha(folder / "recovery.json") == sha(ORIGINAL / "recovery.json"),
            "changed seed-0 lineage",
        )
        for name, expected in spec["source_hashes"].items():
            if name not in {
                "scripts/train_v6_joint.py",
                "scripts/audit_v62_continuation.py",
                "scripts/run_v62_million.sh",
            }:
                require(current[name] == expected, "changed learning dependency: " + name)
    else:
        require(current == spec["source_hashes"], "seed-1 source mismatch")
    start = spec["resume_cursor"]
    initial = checkpoint(folder, spec, "resumed", start)
    check_handoff(parent, initial, parent_spec, spec)
    path = folder / "boundary.pt"
    n = read_checkpoint(path)["cursor"] if path.exists() else start
    ck = checkpoint(folder, spec, "boundary", n) if path.exists() else initial
    require(start <= n <= spec["batches"], "invalid restart budget")
    records = list(report["value_diagnostics"])
    journal = initial["journal"]
    for i in range(start + 1, n + 1):
        files = batch_files(i)
        stats = read(folder / files[-1])
        require(stats["batch"] == i and stats["actor_steps"] == i * 192, "batch identity mismatch")
        if (i - 1) % 8 == 0:
            require(
                sha(folder / f"credit/batch_{i:03}.json") == stats["credit_sha256"],
                "invalid action credit",
            )
        journal = digest([journal, *(sha(folder / f) for f in files)])
        records.append(stats)
    require(ck["journal"] == journal, "incomplete or inconsistent committed journal")
    if n > start:
        day = traces(folder / batch_files(n)[0])[-1]
        require(
            ck["next_task_queue"] == day["next_task_queue"]
            and ck["next_start_kwh"] == records[-1]["end_kwh"]
            and ck["average_signal"] == records[-1]["average_signal_after"],
            "invalid physical boundary",
        )
    recovery_path = folder / "recovery.json"
    recovery = read(recovery_path) if recovery_path.is_file() else None
    if seed == 0:
        require(recovery is not None and n >= 3136, "missing seed-0 recovery lineage")
        anchor = folder / "restart_3136.pt"
        require(
            sha(anchor if anchor.exists() else path) == ORIGINAL_SHA, "unregistered seed-0 boundary"
        )
    stages = dict(report["stages"])
    for step in spec["stages"]:
        if step <= n * 192:
            stage = f"actor_step_{step}"
            receipt = folder / "stages" / (stage + ".json")
            if receipt.is_file():
                stages[stage] = read(receipt)["summary"]
            else:
                require(step == n * 192, "missing earlier stage")
                set_aside(folder, (folder / "stages").glob(f"*_{stage}*.gz"))
    # The journal is committed by the atomic boundary rename. Stats may lead progress.json.
    pending = [folder / f for f in batch_files(n + 1)]
    pending += [folder / f"credit/batch_{n + 1:03}.json", *(folder / "credit").glob("tmp*")]
    set_aside(folder, pending)
    if path.is_file():
        anchor = folder / f"restart_{n}.pt"
        if not anchor.exists():
            os.link(path, anchor)
        require(sha(anchor) == sha(path), "restart anchor collision")
    return spec, report, ck, records, stages, recovery
