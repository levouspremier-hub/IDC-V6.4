"""Summarize registered train-only arms. Ineligible or absent pairs have null deltas."""

import hashlib
import json
import statistics

import pandas as pd
import yaml

from contracts.models import EvaluationRecord
from evaluation.inventory import InventoryRecord, PairingKey, assess_fair_pairing
from runs.writer import write_run
from safe_rl_v2.ranked_checkpoint import read_study_boundary
from scripts.ranked_experiment import ARMS
from scripts.ranked_train_inputs import ROOT, registered

ID = "ranked_ppo_train_comparison_s0"


def qualified(row):
    return bool(
        row["record"]["service_qualified"] is True
        and row["inventory"]["episode_complete"]
        and row["inventory"]["final_soc_within_env_tolerance"]
    )


def load_stage(folder, stage, origins, proof):
    rows = {}
    for origin in origins:
        row = json.loads((folder / f"{stage}_{origin:05}.json").read_text())
        if row["origin"] != origin or row["scenario_hash"] != proof[str(origin)]:
            raise ValueError("scenario mismatch")
        row.pop("action_trace", None)  # Full traces remain in the per-date source files.
        rows[origin] = row
    return rows


def summarize(rows):
    complete = [r for r in rows.values() if r["inventory"]["episode_complete"]]
    return dict(
        dates=len(rows),
        complete_day_service_medians={
            k: statistics.median(vals)
            if (
                vals := [
                    r["record"]["service"][k]
                    for r in complete
                    if r["record"]["service"][k] is not None
                ]
            )
            else None
            for k in ("on_time_task_rate", "on_time_work_rate", "end_leftover_work_fraction")
        },
        complete_day_final_soc_median=statistics.median(
            r["inventory"]["final_soc"] for r in complete
        )
        if complete
        else None,
        complete=len(complete),
        failed=len(rows) - len(complete),
        service_days=sum(r["record"]["service_qualified"] is True for r in rows.values()),
        terminal_days=sum(r["inventory"]["final_soc_within_env_tolerance"] for r in complete),
        qualified=sum(qualified(r) for r in rows.values()),
        mean_step_time_s=sum(r["elapsed_s"] for r in rows.values())
        / max(1, sum(r["record"]["steps"] for r in rows.values())),
        observed_overdue_task_steps=sum(r.get("overdue_task_steps", 0) for r in rows.values()),
    )


def compare(left, right, origins):
    pairs = []
    for o in origins:
        r = right[o]
        if o not in left:
            if qualified(r):
                raise ValueError("missing potentially eligible reference")
            pairs.append(dict(origin=o, eligible=False, same_work=False, sgd=None, kg=None))
            continue
        baseline = left[o]
        if baseline["scenario_hash"] != r["scenario_hash"]:
            raise ValueError("mismatched scenarios")
        start = (
            pd.Timestamp("2024-01-01", tz="Asia/Singapore") + pd.Timedelta(minutes=30 * o)
        ).isoformat()
        key = PairingKey("train", start, 0)
        a, b = [EvaluationRecord.model_validate(v["record"]) for v in (baseline, r)]
        p = assess_fair_pairing(
            a,
            InventoryRecord(**baseline["inventory"]),
            key,
            b,
            InventoryRecord(**r["inventory"]),
            key,
        )
        strict = bool(
            p.eligible
            and a.service.on_time_due_tasks == b.service.on_time_due_tasks
            and a.service.on_time_service_work_exact is not None
            and a.service.on_time_service_work_exact == b.service.on_time_service_work_exact
            and abs(a.completed_work - b.completed_work) <= 1e-6
        )
        pairs.append(
            dict(
                origin=o,
                eligible=p.eligible,
                same_work=strict,
                sgd=p.fair_purchase_cost_delta_sgd,
                kg=p.fair_carbon_delta_kg_co2e,
            )
        )

    def means(subset):
        return {
            k: sum(x[k] for x in subset) / len(subset) if subset else None for k in ("sgd", "kg")
        }

    good = [r for r in pairs if r["eligible"]]
    strict = [r for r in good if r["same_work"]]
    return dict(
        scheduled=len(pairs),
        paired=len(good),
        strict=len(strict),
        candidate_minus_reference=means(good),
        strict_delta=means(strict),
    ), pairs


def publish_reference(rows):
    folder = ROOT / "runs/ranked_old_rule_reference"
    checksums = {
        str(origin): hashlib.sha256(
            (folder / f"reference_{origin:05}.json").read_bytes()
        ).hexdigest()
        for origin in rows
    }
    ledger_hash = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    manifest = folder / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["status"] == "success":
        if json.loads((folder / "report.json").read_text())["source_records_sha256"] != ledger_hash:
            raise ValueError("historical reference changed after publication")
        return
    results = [
        dict(
            origin=origin,
            steps=v["record"]["steps"],
            service=v["record"]["service_qualified"],
            qualified=qualified(v),
            terminal_kwh=v["inventory"]["final_energy_kwh"],
            cost=v["record"]["purchase_cost_sgd"],
            carbon=v["record"]["carbon_kg_co2e"],
            grid=v["record"]["grid_energy_kwh"],
            failure=v["record"]["failure_classification"],
            elapsed_s=v["elapsed_s"],
        )
        for origin, v in rows.items()
    ]
    write_run(
        folder.name,
        base_dir=str(folder.parent),
        config=dict(
            split="train",
            method="neutral_rule_with_joint_corrector",
            scenario_seed=0,
            runtime_revision="758da148d17ec5d3ead799291b91d87df6ca6cdf",
            corrector_time_limit_s=5,
        ),
        metrics=pd.DataFrame(results),
        report=dict(
            days=len(rows),
            qualified=sum(x["qualified"] for x in results),
            failed=sum(x["failure"] is not None for x in results),
            source_records_sha256=ledger_hash,
        ),
        command="python ranked_old_rule.py STUDY --full; python -m scripts.ranked_study_report",
        data_hash=json.loads(
            (ROOT / "runs/seed0_results_assessment_20261110/source/manifest.json").read_text()
        )["data_hash"],
        scenario_hash=hashlib.sha256(
            json.dumps([v["scenario_hash"] for v in rows.values()]).encode()
        ).hexdigest(),
        dependency_lock_hash=hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        seed=0,
    )


def main():
    origins, proof, _ = registered()
    results = {}
    stages = {}
    for arm in ARMS:
        folder = ROOT / "runs" / f"ranked_ppo_v1_{arm}_s0"
        rep = json.loads((folder / "report.json").read_text())
        if rep["status"] != "success" or rep["batches"] != (0 if arm == "A" else 53):
            raise ValueError(f"arm incomplete: {arm}")
        for stage in ("initial",) if arm == "A" else ("initial", "final"):
            rows = load_stage(folder, stage, origins, proof)
            name = "A" if arm == "A" else f"{arm}_{stage}"
            stages[name] = rows
            results[name] = summarize(rows)
        if arm != "A":
            batchrows = [
                json.loads((folder / f"batch_{b:02}.json").read_text()) for b in range(1, 54)
            ]
            if [r["origin"] for batch in batchrows for r in batch] != origins:
                raise ValueError("scheduled training episodes differ")
            results[name]["training_steps"] = sum(
                r["record"]["steps"] for batch in batchrows for r in batch
            )
            checkpoint = read_study_boundary(
                folder / "boundary.pt", yaml.safe_load((folder / "config.yaml").read_text())
            )
            actual_updates = max(int(v["step"]) for v in checkpoint["optimizer"]["state"].values())
            if (
                checkpoint["cursor"] != 53
                or actual_updates != 53 * 16
                or checkpoint["binding"]["arm"] != arm
            ):
                raise ValueError(f"incomplete optimizer boundary for {arm}")
            results[name]["optimizer_updates"] = actual_updates
    # This study registered a same-date historical control for all 212 dates.
    ref_origins = origins
    old = load_stage(ROOT / "runs/ranked_old_rule_reference", "reference", origins, proof)
    publish_reference(old)
    stages["old_rule"] = old
    comparisons = {}
    metrics = []
    advances = []
    for arm in ARMS:
        if arm == "A":
            continue
        name = arm + "_final"
        refs = ["A", "old_rule", arm + "_initial"]
        if arm == "C":
            refs.append("B_final")
        if arm.startswith("D"):
            refs.append("C_final")
        for ref in refs:
            key = name + " vs " + ref
            comparisons[key], pairs = compare(stages[ref], stages[name], origins)
            metrics.extend(dict(comparison=key, **p) for p in pairs)

        def better(ref, candidate=name):
            c = comparisons[candidate + " vs " + ref]
            return c["paired"] and all(v < 0 for v in c["candidate_minus_reference"].values())

        if (
            better("A")
            and better("old_rule")
            and results[name]["qualified"] >= results["A"]["qualified"]
        ):
            if results[name]["qualified"] >= summarize(old)["qualified"]:
                advances.append(arm)
    report = dict(
        scope="train_only",
        arms=results,
        comparisons=comparisons,
        old_reference_origins=ref_origins,
        old_reference_measured=dict(
            complete=sum(r["inventory"]["episode_complete"] for r in old.values()),
            qualified=sum(qualified(r) for r in old.values()),
        ),
        advance=advances,
        seed=0,
    )
    folder = write_run(
        ID,
        base_dir=str(ROOT / "runs"),
        metrics=pd.DataFrame(metrics),
        report=report,
        config=dict(arms=ARMS, origins=origins, training_seed=0, training_batches=53),
        command="python -m scripts.ranked_study_report",
        seed=0,
        data_hash=hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest(),
        scenario_hash=hashlib.sha256(json.dumps(origins).encode()).hexdigest(),
        dependency_lock_hash=hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    )

    import matplotlib.pyplot as plt

    labels = ["A", "B", "C", "D05", "D1", "D2"]
    names = [
        "Fixed rule",
        "Fixed / PPO-Lag",
        "Ranked / PPO-Lag",
        "Ranked / P3O 0.5",
        "Ranked / P3O 1",
        "Ranked / P3O 2",
    ]
    rows = [results[k if k == "A" else k + "_final"] for k in labels]
    data = pd.DataFrame(
        {
            title: [row[key] for row in rows]
            for title, key in [
                ("Completed", "complete"),
                ("Service qualified", "service_days"),
                ("Terminal SOC qualified", "terminal_days"),
                ("All conditions", "qualified"),
            ]
        },
        index=names,
    )
    ax = data.plot.barh(figsize=(10, 6), color=["#8296a5", "#286f73", "#d19755", "#754b72"])
    ax.set(
        xlabel="Days out of 212 registered training dates",
        ylabel="",
        title="Frozen solver-free policies after 53 training batches",
    )
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(folder / "figures" / "qualification.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
