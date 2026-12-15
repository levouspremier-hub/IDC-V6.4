"""Constrained task-policy improvement against immutable task and battery behaviour."""

import argparse
import json
import shlex
import sys
from pathlib import Path
from shutil import copyfile

import pandas as pd
import torch

from runs.writer import run_path, write_run
from safe_rl_v2.guarded_task_shift import SCHEMA, GuardedTaskShift
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_compute_only_dispatch import Archive, load_fixed_compute_policy
from scripts.train_task_opportunity_head import steps
from scripts.train_task_timing_value import FIT, SOLAR_CHECK, SOLAR_NOISE, probe, rollout, window
from scripts.v6_task_value import opening, registered

NEW = (12, 36, 78, 114, 144, 184)
NIGHT_CHECK = (48, 94, 164, 178, 192, 198)
NIGHT_NOISE = (202661, 202662)
LOW_SOC = (6, 30, 54, 84, 126, 170)
LOW_NOISE = (202651, 202652)
NEW_NOISE = (202641, 202642)
OLD = (1, 0, 0)
KEYS = ("high_out", "pv_in", "bill", "cost", "carbon")
TOL = 1e-7


def summarize(rows):
    if not rows or not all(r["matched"] for r in rows):
        return None

    def total(key):
        return sum(r["candidate"][key] for r in rows)

    def fraction(n, d):
        return total(n) / total(d) if total(d) > TOL else None

    return {
        **{k: sum(r[k] for r in rows) for k in KEYS},
        "uptake": fraction("stored", "available"),
        "coverage": fraction("discharge", "deficit"),
        "voluntary": total("voluntary"),
        "due": int(total("due")),
        "missed": int(total("missed")),
    }


def gains(reference, candidate):
    output = {}
    for key in (*KEYS, "uptake", "coverage", "voluntary"):
        a, b = reference[key], candidate[key]
        if a is None and b is None:
            continue
        if a is None or b is None:
            output[key] = None
        else:
            output[key] = (a - b) if key == "voluntary" else (b - a)
    return output


def guard(before, after):
    if not before or [(r["offset"], r["seed"]) for r in before] != [
        (r["offset"], r["seed"]) for r in after
    ]:
        raise ValueError("mismatched check calendars")
    a, b = summarize(before), summarize(after)
    if not a or not b or a["due"] != b["due"] or a["missed"] or b["missed"]:
        return dict(passed=False, fail=["delivery"], gain={})
    gain = gains(a, b)
    fail = [k for k, v in gain.items() if v is None or v < -TOL]
    improved = min(gain["bill"], gain["cost"]) > TOL and max(gain["high_out"], gain["pv_in"]) > TOL
    return dict(passed=not fail and improved, fail=fail, gain=gain, improved=improved)


def stage_choice(old, trials):
    checks = [guard(old, v) for v in trials]

    def rank(i):
        g = checks[i]["gain"]
        return (bool(g), min(g.get("pv_in", 0), g.get("high_out", 0)), g.get("cost", 0))

    best = max(range(len(trials)), key=rank)
    eligible = [i for i, c in enumerate(checks) if c["passed"] and limits(old, trials[i])["passed"]]
    return max(eligible, key=rank) if eligible else None, best, checks


def frozen_parent(folder):
    ck = read_checkpoint(folder / "candidate.pt")
    receipt = json.loads((ROOT / "docs/research/2026-11-20-task-timing-value.json").read_text())
    proof = receipt["task_solar_backlog31_s0"]["audit"]
    if (
        sha(folder / "report.json") != proof["report_sha256"]
        or sha(folder / "candidate.pt") != proof["report"]["sha256"]["candidate.pt"]
    ):
        raise ValueError("unexpected task starting checkpoint")
    model = GuardedTaskShift()
    model.load_state_dict(dict(ck["policy"], shift_setting=model.shift_setting))
    return model


def set_level(model, setting):
    model.shift_setting.copy_(model.shift_setting.new_tensor(setting))


def checked_row(ref, prior, days, off, seed):
    if days is None:
        return dict(offset=off, seed=seed, matched=False)
    row = window(ref, days)
    row["matched"] &= compare(prior, days)["matched"]
    row["mandatory_shortfalls"] = sum(
        float(v) > 1e-6
        for s in steps(days[:4])
        for v in s.get("reservation_shortfall", {}).values()
    )
    row["matched"] &= not row["mandatory_shortfalls"]
    row["extra_slots"] = sum(bool(s["task_decision"].get("extra_ids")) for s in steps(days[:4]))
    return dict(offset=off, seed=seed, **row)


def limits(old, rows):
    check = guard(old, rows)
    offsets = sorted({r["offset"] for r in old})
    by_date = {
        str(o): guard([r for r in old if r["offset"] == o], [r for r in rows if r["offset"] == o])
        for o in offsets
    }
    # Require no measured capability loss on any date before marking it usable.
    date_fail = {k: v["fail"] for k, v in by_date.items() if v["fail"]}
    return dict(
        overall=check,
        by_date=by_date,
        date_fail=date_fail,
        passed=check["passed"] and not date_fail,
    )


def experiment(folder, previous, gate, archive, spec, reuse=None, low_run=None):
    model = frozen_parent(previous)
    initial = policy_state_hash(
        {k: v for k, v in model.state_dict().items() if k != "shift_setting"}
    )
    source, reg, _ = registered("R6")
    cfg = archive.spec["config"]

    def run(policy, off, seed, tag):
        dates, q = opening(source, reg, off)
        return rollout(policy, cfg, dates, q, seed, folder, tag)

    def snapshot(name, setting):
        set_level(model, setting)
        if (
            policy_state_hash({k: v for k, v in model.state_dict().items() if k != "shift_setting"})
            != initial
        ):
            raise ValueError("protected parameters changed")
        save_checkpoint(
            folder / name,
            dict(
                schema=SCHEMA,
                binding=digest(spec),
                parent=spec["task_parent"],
                setting=setting,
                policy=model.state_dict(),
            ),
        )

    seed = 202610
    baseline = []
    for off in FIT:
        if reuse:
            for tag in (f"gate_fit_{off}", f"old_fit_{off}"):
                for end in (".json.gz", "_tail.json.gz"):
                    copyfile(reuse / (tag + end), folder / (tag + end))
            raw = read_days(folder, f"gate_fit_{off}")
            prior = read_days(folder, f"old_fit_{off}")
        else:
            raw = run(gate, off, seed, f"gate_fit_{off}")
            set_level(model, OLD)
            prior = run(model, off, seed, f"old_fit_{off}")
        if raw is None or prior is None:
            raise ValueError("incomplete fit reference")
        baseline.append(checked_row(raw, prior, prior, off, seed))

    if reuse:
        old_fit = json.loads((reuse / "fit.json").read_text())
        if baseline != old_fit["baseline"]:
            raise ValueError("cached training benchmark changed")

    def trial(level):
        set_level(model, level)
        rows = []
        for off in FIT:
            raw = read_days(folder, f"gate_fit_{off}")
            prior = read_days(folder, f"old_fit_{off}")
            tag = f"fit_{''.join(map(str, level))}_{off}"
            days = run(model, off, seed, tag)
            rows.append(checked_row(raw, prior, days, off, seed))
        return rows

    fit_records = []
    current = OLD
    current_rows = baseline
    snapshot("initial.pt", current)
    for stage in (1, 2):
        proposals = (
            [(0, 0, 0)] if stage == 1 else [(current[0], q, c) for q in (1, 3) for c in (0, 1)]
        )
        if spec.get("battery_aware"):
            proposals = [(1, 1, 2)] if stage == 1 else [(1, 3, 2), (1, 1, 3), (1, 3, 3)]
        if spec.get("night_only"):
            proposals = [(1, 1, 4)] if stage == 1 else [(1, 3, 4)]
        rows = []
        for level in proposals:
            rows.append(trial(level))
            print("fit", level, flush=True)
        accept, diagnostic, checks = stage_choice(current_rows, rows)
        fit_records.append(
            dict(
                stage=stage,
                start=current,
                proposals=proposals,
                checks=checks,
                accepted=accept,
                diagnostic=diagnostic,
                rows=rows,
            )
        )
        if accept is not None:
            current, current_rows = proposals[accept], rows[accept]
        snapshot(f"stage_{stage}.pt", current)
        atomic_json(folder / "fit.json", dict(baseline=baseline, stages=fit_records))
    tested = current if current != OLD else proposals[diagnostic]
    snapshot("evaluated.pt", tested)
    saved = read_checkpoint(folder / "evaluated.pt")
    model.load_state_dict(saved["policy"])
    binding = json.loads((previous / "report.json").read_text())["sha256"]
    if sha(previous / "windows.json") != binding["windows.json"]:
        raise ValueError("prior confirmation file changed")
    historical = {
        (r["offset"], r["seed"]): r for r in json.loads((previous / "windows.json").read_text())
    }
    suites = {}
    suites_to_check = () if spec.get("night_only") and current == OLD else calendars(spec)
    for split, dateset, noises in suites_to_check:
        old_rows, rows, forks = [], [], []
        for off in dateset:
            for noise in noises:
                suffix = f"{split}_{off}_{noise}"
                if split == "retention":
                    raw = read_days(previous, f"base_{off}_{noise}")
                    prior = read_days(previous, f"candidate_{off}_{noise}")
                    old_window = window(raw, prior)
                    if any(v != historical[off, noise][k] for k, v in old_window.items()):
                        raise ValueError("prior retention window no longer matches")
                elif split == "low_recheck":
                    raw = read_days(low_run, f"gate_new_{off}_{noise}")
                    prior = read_days(low_run, f"old_new_{off}_{noise}")
                elif split == "recheck":
                    raw = read_days(reuse, f"gate_new_{off}_{noise}")
                    prior = read_days(reuse, f"old_new_{off}_{noise}")
                else:
                    raw = run(gate, off, noise, "gate_" + suffix)
                    set_level(model, OLD)
                    prior = run(model, off, noise, "old_" + suffix)
                if raw is None or prior is None:
                    raise ValueError("incomplete confirmation reference")
                if (split, off, noise) == ("retention", dateset[0], noises[0]):
                    set_level(model, OLD)
                    reloaded = run(model, off, noise, "replayed_start")

                    def physical(days):
                        return digest(
                            [
                                [s[k] for k in ("raw", "mapped", "served", "end_kwh", "grid_kw")]
                                for s in steps(days)
                            ]
                        )

                    if reloaded is None or physical(prior) != physical(reloaded):
                        raise ValueError("starting policy changed original six-day behaviour")
                old_rows.append(checked_row(raw, prior, prior, off, noise))
                set_level(model, tested)
                days = run(model, off, noise, "trial_" + suffix)
                row = checked_row(raw, prior, days, off, noise)
                rows.append(row)
                if split == "new" and noise == noises[0] and row["matched"]:
                    origins, q = opening(source, reg, off)
                    forks.extend(
                        dict(offset=off, seed=noise, **r)
                        for r in probe(model, cfg, origins, q, noise, folder, days)
                    )
            print(split, off, flush=True)
        anchors = [dict(r, **{k: 0.0 for k in KEYS}, candidate=r["parent"]) for r in old_rows]
        suites[split] = dict(
            old=old_rows,
            trial=rows,
            checks=limits(old_rows, rows),
            anchor=guard(anchors, rows),
            forks=forks,
        )
        atomic_json(folder / "checks.json", suites)
    atomic_json(folder / "checks.json", suites)
    eligible = (
        current != OLD
        and bool(suites)
        and all(s["checks"]["passed"] and s["anchor"]["passed"] for s in suites.values())
    )
    active = current if eligible else OLD
    snapshot("retained.pt", active)
    return dict(
        start=OLD,
        tested=tested,
        fit_retained=current,
        final=active,
        advanced=eligible,
        base_state=initial,
        retained_state=policy_state_hash(model.state_dict()),
        stage_choices=[r["accepted"] for r in fit_records],
        suites={k: v["checks"] for k, v in suites.items()},
        sha256={
            n: sha(folder / n)
            for n in (
                "fit.json",
                "checks.json",
                "evaluated.pt",
                "initial.pt",
                "stage_1.pt",
                "stage_2.pt",
                "retained.pt",
            )
        },
    )


def calendars(spec):
    if spec.get("night_only"):
        return (
            ("retention", SOLAR_CHECK, SOLAR_NOISE),
            ("recheck", NEW, NEW_NOISE),
            ("low_recheck", LOW_SOC, LOW_NOISE),
            ("new", NIGHT_CHECK, NIGHT_NOISE),
        )
    if spec.get("battery_aware"):
        return (
            ("retention", SOLAR_CHECK, SOLAR_NOISE),
            ("recheck", NEW, NEW_NOISE),
            ("new", LOW_SOC, LOW_NOISE),
        )
    return (("retention", SOLAR_CHECK, SOLAR_NOISE), ("new", NEW, NEW_NOISE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--battery-aware-from", type=Path)
    parser.add_argument("--night-after", type=Path)
    a = parser.parse_args()
    if a.night_after and not a.battery_aware_from:
        parser.error("--night-after requires the protected fit reference")
    torch.set_num_threads(1)
    archive = Archive(a.source)
    gate = load_fixed_compute_policy(a.gate)
    previous = frozen_parent(a.previous)
    base = {
        k: v
        for k, v in previous.state_dict().items()
        if k not in ("timing_setting", "shift_setting")
    }
    if policy_state_hash(base) != policy_state_hash(gate.state_dict()):
        raise ValueError("task and compute parents differ")
    folder = run_path(a.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    spec = dict(
        schema=SCHEMA,
        task_parent=sha(a.previous / "candidate.pt"),
        fit=FIT,
        retention=SOLAR_CHECK,
        retention_noise=SOLAR_NOISE,
        new=NEW,
        new_noise=NEW_NOISE,
        fit_seed=202610,
        stage1=[[0, 0, 0]],
        extra_quota=[1, 3],
        cheap_grid=[0, 1],
        split="train",
    )
    if a.battery_aware_from:
        from scripts.audit_guarded_task_shift import verify_checkpoints

        _, prior_report, _ = verify_checkpoints(a.battery_aware_from)
        if prior_report["final"] != list(OLD):
            raise ValueError("refinement requires the retained starting policy")
        spec.update(
            battery_aware=True,
            reused_fit=sha(a.battery_aware_from / "fit.json"),
            reused_report=sha(a.battery_aware_from / "report.json"),
            stage1=[[1, 1, 2]],
            cheap_grid=[2, 3],
            new=LOW_SOC,
            new_noise=LOW_NOISE,
            recheck=NEW,
            recheck_noise=NEW_NOISE,
        )
    if a.night_after:
        _, low_report, _ = verify_checkpoints(a.night_after)
        if low_report["final"] != list(OLD):
            raise ValueError("night trial requires unchanged parent")
        spec.update(
            night_only=True,
            low_report=sha(a.night_after / "report.json"),
            stage1=[[1, 1, 4]],
            cheap_grid=[4],
            new=NIGHT_CHECK,
            new_noise=NIGHT_NOISE,
            low_recheck=LOW_SOC,
            low_recheck_noise=LOW_NOISE,
        )
    common = dict(
        config=spec,
        seed=0,
        command=shlex.join(
            [sys.executable, "-m", "scripts.train_guarded_task_shift", *sys.argv[1:]]
        ),
        base_dir=str(ROOT / "runs"),
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
        scenario_hash=archive.spec["scenario_hash"],
    )
    write_run(a.run, status="running", report={}, metrics=pd.DataFrame(), **common)
    try:
        report = experiment(
            folder, a.previous, gate, archive, spec, a.battery_aware_from, a.night_after
        )
        checks = json.loads((folder / "checks.json").read_text())
        metrics = pd.DataFrame(
            [
                dict(split=k, **{j: r.get(j) for j in ("offset", "seed", "matched", *KEYS)})
                for k, s in checks.items()
                for r in s["trial"]
            ]
        )
        write_run(a.run, report=report, metrics=metrics, **common)
    except BaseException as exc:
        write_run(
            a.run,
            report=dict(error=str(exc)),
            metrics=pd.DataFrame(),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
