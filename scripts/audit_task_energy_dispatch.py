"""Reconcile the paired energy meters and reproduce a window from the retained checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from evaluation.solar_accounting import readings
from safe_rl_v2.task_energy_dispatch import (
    METERED_SCHEMA,
    SCHEMA,
    MeteredTaskEnergyDispatch,
    TaskEnergyDispatch,
)
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.train_compute_only_dispatch import Archive
from scripts.train_task_energy_dispatch import EPS, pair, summary, tag
from scripts.train_task_opportunity_head import steps
from scripts.train_task_timing_value import rollout
from scripts.v6_task_value import opening, registered


def load_retained(folder):
    report = json.loads((folder / "report.json").read_text())
    config = yaml.safe_load((folder / "config.yaml").read_text())
    if (
        json.loads((folder / "manifest.json").read_text())["status"] != "success"
        or config["schema"] not in (SCHEMA, METERED_SCHEMA)
        or sha(folder / "retained.pt") != report["hashes"]["retained.pt"]
    ):
        raise ValueError("invalid task dispatch receipt")
    ck = read_checkpoint(folder / "retained.pt")
    model = (
        MeteredTaskEnergyDispatch() if config["schema"] == METERED_SCHEMA else TaskEnergyDispatch()
    )
    model.load_state_dict(ck["policy"])
    if (
        ck["schema"] != config["schema"]
        or ck["binding"] != digest(config)
        or model.task_energy_setting.tolist() != report["retained"]
        or policy_state_hash({k: v for k, v in ck["policy"].items() if k != "task_energy_setting"})
        != report["frozen_hash"]
    ):
        raise ValueError("incompatible retained task policy")
    return model.requires_grad_(False).eval()


def surplus_probe(folder, model, rows, cfg):
    """First near-full, current-surplus priority in the fixed confirmation calendar."""
    src, reg, _ = registered("R6")
    count = 0
    proof = None
    for r in rows:
        if not r["matched"]:
            continue
        off, seed = r["offset"], r["seed"]
        after = read_days(folder, tag(tuple(model.task_energy_setting.tolist()), off, seed))
        trace = steps(after[:4])
        for i, s in enumerate(trace):
            d = s["task_decision"]
            if (
                d["kind"] != "surplus"
                or d["action"] != "advance"
                or not d["ids"]
                or "allocation" in d
            ):
                continue
            count += 1
            if proof is not None:
                continue
            dates, queue = opening(src, reg, off)
            model.fork = (off * 48 + i, d["ids"], "wait")
            try:
                with TemporaryDirectory() as tmp:
                    before = rollout(model, cfg, dates, queue, seed, Path(tmp), "wait")
            finally:
                model.fork = None
            proof = dict(offset=off, seed=seed, slot=i, matched=False)
            if before is None:
                continue
            old = steps(before[:4])

            def prefix(rows, limit):
                return digest(
                    [[x[k] for k in ("raw", "mapped", "served", "end_kwh")] for x in rows[:limit]]
                )

            if (
                prefix(old, i) != prefix(trace, i)
                or any(
                    digest(old[i][k]) != digest(s[k])
                    for k in ("raw", "mapped", "bounds", "active_ids", "order")
                )
                or old[i]["task_decision"]["action"] != "wait"
            ):
                raise ValueError("surplus fork differs before intervention")
            a, b = readings(before), readings(after)
            w = pair(before, after, off, seed)
            proof.update(
                matched=w["matched"],
                target_work_now=sum(
                    s["served"].get(k, 0) - old[i]["served"].get(k, 0) for k in d["ids"]
                ),
                slot_work=float(b["work"][i] - a["work"][i]),
                spill_saved_now=float(a["spill"][i] - b["spill"][i]),
                later_grid_saved=float((a["grid"][i + 1 :] - b["grid"][i + 1 :]).sum()),
                six_day_cost_saved=w["cost"],
                six_day_carbon_saved=w["carbon"],
            )
    return dict(eligible_slots=count, first=proof)


def audit(folder, archive):
    model = load_retained(folder)
    report = json.loads((folder / "report.json").read_text())
    for filename, h in report["hashes"].items():
        if sha(folder / filename) != h:
            raise ValueError("changed artifact: " + filename)
    windows = json.loads((folder / "windows.json").read_text())
    output = {}
    for label in ("check_place", "check_time", "check_joint", "check_retained", "check_r6"):
        comp = windows[label]
        sums = {k: 0.0 for k in ("site", "grid", "carbon", "bill", "cost")}
        flow = {k: 0.0 for k in ("site", "grid", "spill", "charge", "discharge")}
        verified = []
        for expected in comp["rows"]:
            off, seed = expected["offset"], expected["seed"]
            a, b = (tag(tuple(comp[k]), off, seed) for k in ("base", "setting"))
            if not all((folder / (t + "_tail.json.gz")).is_file() for t in (a, b)):
                assert not expected["matched"]
                verified.append(expected)
                continue
            before, after = read_days(folder, a), read_days(folder, b)
            row = pair(before, after, off, seed)
            if row != expected:
                raise ValueError(f"window mismatch {label} {off} {seed}")
            verified.append(row)
            if not row["matched"]:
                continue
            old, new = readings(before), readings(after)
            for k in ("site", "grid"):
                sums[k] += float(old[k].sum())
            sums["carbon"] += row["parent"]["carbon"]
            sums["bill"] += row["parent"]["bill"]
            sums["cost"] += row["parent"]["wear_bill"]
            for k in ("site", "grid", "spill", "charge"):
                flow[k] += float(old[k].sum() - new[k].sum())
            flow["discharge"] += sum(s["discharge_kwh"] for s in steps(before)) - sum(
                s["discharge_kwh"] for s in steps(after)
            )
        if (
            abs(flow["grid"] - flow["site"] - flow["spill"] - flow["charge"] + flow["discharge"])
            > EPS
        ):
            raise ValueError("AC energy accounting mismatch")
        if summary(verified, site=label != "check_time") != comp["summary"]:
            raise ValueError("summary mismatch")
        output[label] = dict(
            reference=sums,
            flow=flow,
            percent={
                k: 100 * comp["summary"]["totals"][k] / v if v else None for k, v in sums.items()
            },
        )
    row = next(r for r in windows["check_retained"]["rows"] if r["matched"])
    src, reg, _ = registered("R6")
    dates, queue = opening(src, reg, row["offset"])
    archived = read_days(folder, tag(tuple(report["retained"]), row["offset"], row["seed"]))
    with TemporaryDirectory() as tmp:
        fresh = rollout(
            model, archive.spec["config"], dates, queue, row["seed"], Path(tmp), "reload"
        )

    def signature(days):
        return digest(
            [
                [
                    s[k]
                    for k in (
                        "raw",
                        "mapped",
                        "served",
                        "grid_kw",
                        "idc_kwh",
                        "charge_kwh",
                        "discharge_kwh",
                        "end_kwh",
                    )
                ]
                for s in steps(days)
            ]
        )

    if not fresh or signature(fresh) != signature(archived):
        raise ValueError("retained checkpoint replay mismatch")
    return dict(
        comparisons=output,
        surplus_probe=surplus_probe(
            folder, model, windows["check_retained"]["rows"], archive.spec["config"]
        ),
        replay=dict(
            offset=row["offset"], seed=row["seed"], slots=len(steps(fresh)), digest=signature(fresh)
        ),
        report_sha=sha(folder / "report.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.folder, Archive(args.source)), allow_nan=False))
