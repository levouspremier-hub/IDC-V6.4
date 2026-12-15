"""Verify the usable checkpoint against all completed task and storage comparisons."""

import argparse
import json
from pathlib import Path

import yaml

from safe_rl_v2.guarded_task_shift import SCHEMA, GuardedTaskShift
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.train_guarded_task_shift import (
    FIT,
    KEYS,
    OLD,
    calendars,
    checked_row,
    frozen_parent,
    guard,
    limits,
    stage_choice,
    summarize,
)


def verify_checkpoints(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    report = load("report.json")
    if load("manifest.json")["status"] != "success":
        raise ValueError("run is incomplete")
    spec = yaml.safe_load((folder / "config.yaml").read_text())
    if spec["schema"] != SCHEMA:
        raise ValueError("unexpected task training protocol")
    for n, v in report["sha256"].items():
        if sha(folder / n) != v:
            raise ValueError(f"changed evidence: {n}")

    def checkpoint(name, setting):
        ck = read_checkpoint(folder / name)
        state = ck["policy"]
        if (
            ck["schema"] != SCHEMA
            or ck["binding"] != digest(spec)
            or ck["parent"] != spec["task_parent"]
            or list(ck["setting"]) != list(setting)
            or state["shift_setting"].tolist() != list(setting)
            or policy_state_hash({k: v for k, v in state.items() if k != "shift_setting"})
            != report["base_state"]
        ):
            raise ValueError("task checkpoint does not reproduce its stage")
        return state

    checkpoint("initial.pt", OLD)
    fit = load("fit.json")
    current, rows = list(OLD), fit["baseline"]
    if [(r["offset"], r["seed"]) for r in rows] != [(o, spec["fit_seed"]) for o in FIT]:
        raise ValueError("missing fit comparison")
    for stage, r in enumerate(fit["stages"], 1):
        i, diag, checks = stage_choice(rows, r["rows"])
        if (
            current != r["start"]
            or checks != r["checks"]
            or i != r["accepted"]
            or diag != r["diagnostic"]
            or stage != r["stage"]
        ):
            raise ValueError("training choice cannot be reproduced")
        if i is not None:
            current, rows = r["proposals"][i], r["rows"][i]
        checkpoint(f"stage_{stage}.pt", current)
    if len(fit["stages"]) != 2 or current != report["fit_retained"]:
        raise ValueError("incomplete guarded training")
    tested = current if current != list(OLD) else r["proposals"][diag]
    checkpoint("evaluated.pt", tested)
    if tested != report["tested"]:
        raise ValueError("report describes another trial")
    checks = load("checks.json")
    passed = current != list(OLD)
    suites_to_check = () if spec.get("night_only") and current == list(OLD) else calendars(spec)
    if set(checks) != {s for s, _, _ in suites_to_check}:
        raise ValueError("unexpected suite coverage")
    for split, offs, noises in suites_to_check:
        s = checks[split]
        if [(r["offset"], r["seed"]) for r in s["old"]] != [(o, n) for o in offs for n in noises]:
            raise ValueError("missing confirmation window")
        result = limits(s["old"], s["trial"])
        anchors = [dict(r, **{k: 0.0 for k in KEYS}, candidate=r["parent"]) for r in s["old"]]
        anchor = guard(anchors, s["trial"])
        if result != s["checks"] or result != report["suites"][split] or anchor != s["anchor"]:
            raise ValueError("regression checks cannot be reproduced")
        passed &= result["passed"] and anchor["passed"]
    active = current if passed else list(OLD)
    state = checkpoint("retained.pt", active)
    if (
        report["advanced"] != passed
        or report["final"] != active
        or policy_state_hash(state) != report["retained_state"]
    ):
        raise ValueError("retained model failed capability checks")
    return state, report, checks


def load_retained_task_shift(folder):
    """Load the retained research policy after verifying its training and retention checks."""
    state, _, _ = verify_checkpoints(folder)
    model = GuardedTaskShift()
    model.load_state_dict(state)
    return model.requires_grad_(False).eval()


def audit(folder, previous, reused=None, low_run=None):
    _, report, checks = verify_checkpoints(folder)
    spec = yaml.safe_load((folder / "config.yaml").read_text())
    original = frozen_parent(previous).state_dict()
    if (
        spec["task_parent"] != sha(previous / "candidate.pt")
        or policy_state_hash({k: v for k, v in original.items() if k != "shift_setting"})
        != report["base_state"]
    ):
        raise ValueError("frozen starting state differs from experiment")
    for split, source, key in (
        ("recheck", reused, "reused_report"),
        ("low_recheck", low_run, "low_report"),
    ):
        if split in checks:
            if source is None or sha(source / "report.json") != spec[key]:
                raise ValueError("missing or changed reused confirmation source")
            _, _, original_suites = verify_checkpoints(source)
            if checks[split]["old"] != original_suites["new"]["old"]:
                raise ValueError("reused comparator differs from original confirmation")
    results = {}
    for split, suite in checks.items():
        refs, inspected = [], []
        for a, b in zip(suite["old"], suite["trial"], strict=True):
            o, n = a["offset"], a["seed"]
            suffix = f"{split}_{o}_{n}"
            if split == "retention":
                raw = read_days(previous, f"base_{o}_{n}")
                old = read_days(previous, f"candidate_{o}_{n}")
            elif split == "low_recheck":
                raw = read_days(low_run, f"gate_new_{o}_{n}")
                old = read_days(low_run, f"old_new_{o}_{n}")
            elif split == "recheck":
                raw = read_days(reused, f"gate_new_{o}_{n}")
                old = read_days(reused, f"old_new_{o}_{n}")
            else:
                raw = read_days(folder, "gate_" + suffix)
                old = read_days(folder, "old_" + suffix)
            if checked_row(raw, old, old, o, n) != a:
                raise ValueError("protected trajectory and reported measurements disagree")
            refs.append(a)
            tag = "trial_" + suffix
            if (folder / (tag + "_tail.json.gz")).is_file():
                measured = checked_row(raw, old, read_days(folder, tag), o, n)
            else:
                measured = dict(offset=o, seed=n, matched=False)
            if measured != b:
                raise ValueError("candidate trajectory and reported measurements disagree")
            inspected.append(b)
        used = inspected if report["advanced"] else refs
        results[split] = dict(
            groups=len(refs),
            matched=sum(b["matched"] for b in inspected),
            initial=summarize(refs),
            proposal=summarize(inspected),
            retained=summarize(used),
            trial_checks=suite["checks"],
            against_compute=suite["anchor"],
            forks=suite["forks"],
            windows=[
                dict(
                    offset=r["offset"],
                    seed=r["seed"],
                    matched=r["matched"],
                    initial={k: a[k] for k in KEYS},
                    proposal={k: r.get(k) for k in KEYS},
                    extra_slots=r.get("extra_slots"),
                )
                for a, r in zip(refs, inspected, strict=True)
            ],
        )
    return dict(
        report_hash=sha(folder / "report.json"),
        active=report["final"],
        tested=report["tested"],
        advanced=report["advanced"],
        suites=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--reused", type=Path)
    parser.add_argument("--low-run", type=Path)
    a = parser.parse_args()
    print(json.dumps(audit(a.folder, a.previous, a.reused, a.low_run), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
