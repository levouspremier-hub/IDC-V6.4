"""Aggregate the four-day control / two-day settlement experiments and raw task probes."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.evaluate_task54 import CONFIRM, FOLLOW, NEW
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT
from scripts.train_v63 import PANEL
from scripts.train_v63_repair import comparable

GROUPS = {"original9": PANEL, "shifted12": FOLLOW + CONFIRM, "new2": NEW, "last1": (30,)}
RUNS = {
    "per_grade": "task54_ppo_full",
    "shared_prices": "task54_price_full",
    "rule_fixed": "task54_rule_fixed",
    "solar": "task54_solar_final",
    "last": "task54_solar_last",
}
TRAINS = ("task54_ppo_s0_3072", "task54_price_s0_3072", "task54_solar_s0_3072")


def summary(rows):
    result = {}
    for key in rows[0]:
        if key in ("arm", "offset", "matched") or not all(
            isinstance(r[key], (float, int)) for r in rows
        ):
            continue
        result[key] = sum(r[key] for r in rows)
    for key in ("base_three_grade_counts", "candidate_three_grade_counts"):
        if key in rows[0]:
            result[key] = np.sum([r[key] for r in rows], axis=0).tolist()
    if "control_spill_by_grade" in rows[0]:
        result["control_spill_by_grade"] = {
            k: np.sum([r["control_spill_by_grade"].get(k, [0, 0.0]) for r in rows], axis=0).tolist()
            for k in ("no_choice", "all_max", "could_raise")
        }
    result.update(
        matched=sum(r["matched"] for r in rows),
        bill_improved=sum(r["bill"] > 1e-7 for r in rows),
        both_improved=sum(r["bill"] > 1e-7 and r["spill_saved"] > 1e-7 for r in rows),
        v62_both_shift=sum(r["v62_low"] > 1e-7 and r["v62_high"] < -1e-7 for r in rows),
        phase53_both_shift=sum(r["low"] > 1e-7 and r["high"] < -1e-7 for r in rows),
    )
    return result


def trained(folder):
    spec = json.loads((folder / "registration.json").read_text())
    report = json.loads((folder / "report.json").read_text())
    path = folder / "boundary.pt"
    model = read_checkpoint(path)
    if (
        sha(path) != report["checkpoint_sha"]
        or model["binding"] != digest(spec)
        or model["history"] != report["history"]
    ):
        raise ValueError("unmatched PPO policy or batch receipt")
    probes = []
    for batch in report["history"]:
        path = folder / batch["journal"]
        if sha(path) != batch["sha"]:
            raise ValueError("PPO evidence changed")
        data = read_checkpoint(path)
        if data["binding"] != model["binding"]:
            raise ValueError("PPO journal binding mismatch")
        for pack in data["packs"]:
            for p in pack["probes"]:
                if comparable(p) and np.ptp([a["cost"] for a in p["alternatives"]]) > 1e-7:
                    probes.append(p)
    return dict(
        checkpoint_sha=report["checkpoint_sha"],
        steps=report["history"][-1]["steps"],
        matched_probes=len(probes),
        frozen_storage=not model["policy"]["battery"].count_nonzero().item(),
        task_parameters={k: v.tolist() for k, v in model["policy"].items() if k != "battery"},
        sampled_at_min_bill=sum(
            p["alternatives"][p["raw"]]["bill"] <= min(a["bill"] for a in p["alternatives"]) + 1e-7
            for p in probes
        ),
        three_grades=len([p for p in probes if len(p["alternatives"]) == 3]),
        half_unique_min_bill=sum(
            len(p["alternatives"]) == 3
            and p["alternatives"][1]["bill"]
            < min(p["alternatives"][j]["bill"] for j in (0, 2)) - 1e-7
            for p in probes
        ),
    )


def collect():
    output = {}
    for label, name in RUNS.items():
        folder = ROOT / "runs" / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["status"] != "success":
            raise ValueError(f"incomplete run {name}")
        data = json.loads((folder / "report.json").read_text())["rows"]
        groups = {}
        for arm in sorted({r["arm"] for r in data}):
            wanted = ["last1"] if label == "last" else ["original9", "shifted12", "new2"]
            groups[arm] = {}
            for group in wanted:
                offsets = GROUPS[group]
                rows = [r for r in data if r["offset"] in offsets and r["arm"] == arm]
                if sorted(r["offset"] for r in rows) != sorted(offsets) or not all(
                    r["matched"] and not r["missed"] for r in rows
                ):
                    raise ValueError(f"missing or unmatched comparison: {label} {arm} {group}")
                groups[arm][group] = summary(rows)
        output[label] = dict(run=name, report_sha=sha(folder / "report.json"), arms=groups)
    return dict(
        evaluation=output, training={name: trained(ROOT / "runs" / name) for name in TRAINS}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = collect()
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
