"""Decide task value from a completed, fingerprinted PV60 train-only opportunity panel."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from runs.writer import run_path, write_run
from scripts.audit_grid_pv_training import sha
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.v6_task_value import NOISE, OBJECTIVES, PANELS, PROOF, REFERENCE_PCT, read

SCHEMA = "pv60-task-value-decision-v1"
FIXED, STRONG, R6 = "fixed_R6battery", "task_rule_R6battery", "boundary_boundary"
# Savings are early minus alternative, always on the same opening and frozen R6 battery.
COMPARISONS = {
    "strong_vs_fixed": (FIXED, STRONG),
    "R6_vs_fixed": (FIXED, R6),
    "R6_vs_strong": (STRONG, R6),
}
MIN_DATES = 5
DRAWS = 20_000
BOOT_SEED = 916
# Two alternative opportunity witnesses, two primary meters, two potentially examined panels.
# Report both the registered primary bound and this more conservative exploration sensitivity.
FAMILY_TAIL = 0.05 / (2 * 2 * 2)


def _match(case, before, after):
    key = before + "__" + after
    result = case["opportunity"]["matches"].get(key, False)
    if type(result) is not bool:
        raise ValueError("invalid comparison flag: " + key)
    if result:
        for arm in (before, after):
            meter = case["meters"].get(arm)
            if meter is None or meter["missed"] or arm in case["failures"]:
                raise ValueError("a matched comparison has missing or late service")
    return result


def _estimate(rows, normalized):
    if not rows:
        return {}
    indices = np.random.default_rng(BOOT_SEED).integers(len(rows), size=(DRAWS, len(rows)))
    result = {}
    for metric in OBJECTIVES:
        savings = np.array([r["savings"][metric] for r in rows], dtype=float)
        samples = savings[indices]
        if normalized:
            denominator = np.array([r["R6"][metric] for r in rows], dtype=float)
            if not np.isfinite(denominator).all() or min(denominator) <= 0:
                raise ValueError("R6 denominator must be positive and finite")
            estimate = 100 * savings.sum() / denominator.sum()
            boot = 100 * samples.sum(1) / denominator[indices].sum(1)
        else:
            estimate = savings.mean()
            boot = samples.mean(1)
        if not np.isfinite(boot).all():
            raise ValueError("nonfinite date-cluster savings")
        result[metric] = dict(
            estimate=float(estimate),
            lower95=float(np.quantile(boot, 0.05)),
            simultaneous_lower=float(np.quantile(boot, FAMILY_TAIL)),
        )
    return result


def compare_arms(cases, panel, before, after):
    complete, common = [], []
    count = common_count = 0
    # A task benefit may exist on dates where the R6 baseline cannot be a valid denominator.
    for off in PANELS[panel]:
        paired = []
        triple = []
        for seed in NOISE:
            c = cases[off, seed]
            three = all(_match(c, a, b) for a, b in COMPARISONS.values())
            if (
                three != c["opportunity"]["matched"]
                or _match(c, FIXED, STRONG) != c["opportunity"]["task_pair_matched"]
            ):
                raise ValueError("case flags disagree with constituent service comparisons")
            if _match(c, before, after):
                paired.append(c)
            if three if R6 not in (before, after) else _match(c, before, after):
                triple.append(c)
        count += len(paired)
        common_count += len(triple)
        if len(paired) != len(NOISE):
            continue
        row = dict(
            offset=off,
            savings={
                m: float(np.mean([c["meters"][before][m] - c["meters"][after][m] for c in paired]))
                for m in OBJECTIVES
            },
        )
        if "tasks" in paired[0]:
            row["deferrable_work_change"] = {
                band: float(
                    np.mean(
                        [
                            c["tasks"][after]["work"][band] - c["tasks"][before]["work"][band]
                            for c in paired
                        ]
                    )
                )
                for band in ("low", "high", "solar", "other")
            }
        complete.append(row)
        if len(triple) == len(NOISE):
            common.append(
                dict(
                    row,
                    R6={
                        m: float(np.mean([c["meters"][R6][m] for c in triple])) for m in OBJECTIVES
                    },
                )
            )
    absolute = _estimate(complete, False)
    pct = _estimate(common, True)
    return dict(
        before=before,
        after=after,
        matched_pairs=count,
        matched_R6_pairs=common_count,
        dates=len(complete),
        dates_with_R6=len(common),
        paired_dates=complete,
        paired_dates_with_R6=common,
        absolute_savings=absolute,
        pct_R6=pct,
        reference_line_pct=REFERENCE_PCT,
        reference_line_cleared={
            m: len(common) >= MIN_DATES and pct[m]["lower95"] >= target
            for m, target in REFERENCE_PCT.items()
        },
    )


def analyze(rows, panel):
    rows = [r for r in rows if "opportunity" in r]
    cases = {(r["offset"], r["seed"]): r for r in rows}
    if (
        len(cases) != len(rows)
        or set(cases) != set(product(PANELS[panel], NOISE))
        or any(r["track"] != "R6" for r in rows)
    ):
        raise ValueError("duplicate or missing preregistered R6 calendar cases")
    comparisons = {name: compare_arms(cases, panel, a, b) for name, (a, b) in COMPARISONS.items()}
    service = {}
    for arm in (FIXED, STRONG, R6):
        meters = [r["meters"][arm] for r in rows if arm in r["meters"]]
        failures = [
            (r["offset"], r["seed"]) for r in rows if arm in r["failures"] or arm not in r["meters"]
        ]
        misses = sum(m["missed"] for m in meters)
        service[arm] = dict(
            failures=failures,
            misses=misses,
            due=sum(m["due"] for m in meters),
            full_service=(not failures and misses == 0),
        )

    primary = comparisons["strong_vs_fixed"]
    # Keep the original one-sided decision on strictly R6-comparable full dates; independent
    # two-arm evidence can qualify even when the third arm has a different ending queue.
    primary_witness = [
        m
        for m in REFERENCE_PCT
        if primary["dates_with_R6"] >= MIN_DATES and primary["pct_R6"][m]["lower95"] > 0.0
    ]
    alternative_witnesses = {}
    for name in ("strong_vs_fixed", "R6_vs_fixed"):
        v = comparisons[name]
        alternative_witnesses[name] = [
            m
            for m in REFERENCE_PCT
            if v["dates"] >= MIN_DATES and v["absolute_savings"][m]["simultaneous_lower"] > 0.0
        ]
    supported = bool(primary_witness or any(alternative_witnesses.values()))
    disposition = (
        "feasible_task_value"
        if supported
        else "expand_to_train35"
        if panel == "six"
        else "unresolved_use_controlled_interventions"
    )
    return dict(
        panel=panel,
        total=len(rows),
        comparisons=comparisons,
        all_case_service=service,
        registered_primary_positive=primary_witness,
        simultaneous_witnesses=alternative_witnesses,
        supports_controlled_learning_diagnostic=supported,
        disposition=disposition,
        scenario_change_supported=False,
        scenario_note="Scenario review requires a certified physical task-value upper bound.",
    )


def load_inputs(source, expected_sha):
    source = Path(source).resolve()
    files = ("report.json", "registration.json", "config.yaml", "manifest.json")
    hashes = {f: sha(source / f) for f in files}
    if hashes["report.json"] != expected_sha:
        raise ValueError("opportunity report SHA-256 mismatch")
    report = read(source / "report.json")
    spec = read(source / "registration.json")
    manifest = read(source / "manifest.json")
    if (
        manifest["status"] != "success"
        or manifest["run_id"] != source.name
        or manifest["data_hash"] != MODEL_SHA
        or spec != yaml.safe_load((source / "config.yaml").read_text())
        or spec.get("split") != "train"
        or spec.get("part") not in ("opportunity", "all")
        or spec.get("study_sha256") != sha(ROOT / "scripts/v6_task_value.py")
        or spec.get("panel") not in PANELS
        or spec["offsets"] != list(PANELS[spec["panel"]])
        or spec["execution_seeds"] != list(NOISE)
        or spec["source_reports"]["R6"] != read(PROOF)["runs"]["R6"]["report_sha256"]
        or spec["reference_pct_R6"] != REFERENCE_PCT
        or spec["min_complete_dates"] != MIN_DATES
        or spec["date_bootstrap_seed"] != BOOT_SEED
        or spec["date_bootstrap_draws"] != DRAWS
    ):
        raise ValueError("unverified PV60 train-only opportunity source")
    diag = report["diagonal_checks"]["R6"]["boundary"]
    if (
        len(diag["trace_sha256"]) != 64
        or diag["offset"] != PANELS["six"][0]
        or diag["execution_seed"] != NOISE[0]
    ):
        raise ValueError("missing R6 native identity check")
    for case in report["cases"]:
        if "opportunity" not in case:
            continue
        file = source / f"R6_{case['offset']}_{case['seed']}_case.json"
        if read(file) != case:
            raise ValueError(f"case artifact disagrees with pinned report: {file.name}")
    src = dict(
        path=str(source),
        hashes=hashes,
        scenario_hash=manifest["scenario_hash"],
        training_R6_report_sha256=spec["source_reports"]["R6"],
        native_trace_sha256=diag["trace_sha256"],
    )
    return src, spec["panel"], report["cases"]


def build_report(source, expected_sha):
    src, panel, rows = load_inputs(source, expected_sha)
    return dict(
        schema=SCHEMA,
        source=src,
        analysis_sha256=sha(Path(__file__)),
        inference=dict(
            unit="nonoverlapping six-day windows, three execution seeds averaged per window",
            primary="strong_vs_fixed, either meter, nominal lower 95% on R6-matched dates",
            sensitivity="Bonferroni date bootstrap for two witnesses, two metrics and two panels",
            adjusted_tail=FAMILY_TAIL,
            draws=DRAWS,
            seed=BOOT_SEED,
            min_complete_dates=MIN_DATES,
            residual="R6_vs_strong is descriptive; positive indicates advantage of R6 tasks",
        ),
        **analyze(rows, panel),
    )


def verify_decision(path):
    path = Path(path)
    if path.is_dir():
        path = path / "report.json"
    if path.name != "report.json":
        raise ValueError("expected a completed decision run report")
    found = read(path)
    manifest = read(path.parent / "manifest.json")
    if (
        found.get("schema") != SCHEMA
        or manifest["status"] != "success"
        or manifest["run_id"] != path.parent.name
    ):
        raise ValueError("incomplete or incompatible task-value decision")
    spec = yaml.safe_load((path.parent / "config.yaml").read_text())
    if (
        spec.get("schema") != SCHEMA
        or spec.get("source_report_sha256") != found["source"]["hashes"]["report.json"]
        or spec.get("source_path") != found["source"]["path"]
        or manifest.get("scenario_hash") != found["source"]["scenario_hash"]
        or manifest.get("data_hash") != MODEL_SHA
    ):
        raise ValueError("decision registration does not match its sources")
    expected = build_report(found["source"]["path"], spec["source_report_sha256"])
    if digest(expected) != digest(found):
        raise ValueError("stored decision does not reproduce from the source report")
    return found


def verify_training_decision(run):
    report = verify_decision(run_path(run, ROOT / "runs") / "report.json")
    if not report["supports_controlled_learning_diagnostic"]:
        raise ValueError("independent task value not established: " + report["disposition"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--source-report-sha256", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    report = build_report(args.source, args.source_report_sha256)
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    spec = dict(
        schema=SCHEMA,
        source_path=report["source"]["path"],
        source_report_sha256=args.source_report_sha256,
    )
    rows = [
        dict(pair=key, metric=metric, dates=data["dates"], **values)
        for key, data in report["comparisons"].items()
        for metric, values in data["absolute_savings"].items()
    ]
    write_run(
        args.run,
        config=spec,
        metrics=pd.DataFrame(rows),
        report=report,
        base_dir=str(folder.parent),
        seed=0,
        command=f"python -m scripts.v6_task_value_decision --source {args.source} "
        f"--source-report-sha256 {args.source_report_sha256} --run {args.run}",
        data_hash=MODEL_SHA,
        scenario_hash=report["source"]["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


if __name__ == "__main__":
    main()
