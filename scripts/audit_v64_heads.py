"""Cross the battery and task-side weights of two V6.4 stages at fixed noise and delivery."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from safe_rl_v2.v64_joint import SCHEMA
from scripts.audit_economic_repair import read_checkpoint
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import atomic_json, digest
from scripts.train_v64 import HOLD, evaluate


def compare(folder, step, out):
    reg = json.loads((folder / "registration.json").read_text())
    stages = [read_checkpoint(folder / f"stage_{s}.pt") for s in (0, step)]
    if any(ck["schema"] != SCHEMA or ck["binding"] != digest(reg) for ck in stages):
        raise ValueError("stage registration mismatch")
    old, new = (ck["actor"] for ck in stages)
    if stages[1]["initial_sha"] != policy_state_hash(old) or stages[1]["cursor"] * 192 != step:
        raise ValueError("stages are not from the same training history")
    audit = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for arm in ("battery_only", "task_only"):
            weights = {
                k: (new[k] if (k.startswith("heads.battery.") == (arm == "battery_only")) else w)
                for k, w in old.items()
            }
            audit[arm] = list(pool.map(evaluate, [(weights, off) for off in HOLD]))
    for name, s in (("zero", 0), ("joint", step)):
        audit[name] = json.loads((folder / f"replay_{s}.json").read_text())["rows"]
    keys = (
        "bill",
        "high_grid",
        "spill",
        "low",
        "high",
        "work_in_reference_peak",
        "work_in_reference_spill",
        "discharge_in_reference_peak",
    )
    totals = {
        name: {k: sum(r["current"][k] for r in rows) for k in keys} for name, rows in audit.items()
    }
    matched = {name: sum(r["matched"] for r in rows) for name, rows in audit.items()}
    atomic_json(out, dict(schema=SCHEMA, step=step, matched=matched, totals=totals, rows=audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    compare(args.folder, args.step, args.out)
