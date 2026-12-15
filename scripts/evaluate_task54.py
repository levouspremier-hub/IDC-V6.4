"""Full four-day task control and two-day settlement from verified shared queues."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from runs.writer import write_run
from safe_rl_v2.task_price_head import TaskPriceHead, heads_from
from safe_rl_v2.v63_repair import RepairController, RepairHeads
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.audit_v63_repair import days, inputs, verify_sources
from scripts.audit_v63_task54 import FixedStorage
from scripts.direct_service_windows import NOISE, controlled_rollout
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT, registered
from scripts.replay_v63_site_power import controller
from scripts.report_v63 import comparison
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import steps, trajectory
from scripts.train_v63 import PANEL
from scripts.train_v63_repair import warm_source

FOLLOW = (6, 78, 144, 158, 18, 98, 171, 185)
CONFIRM = (84, 24, 104, 191)
NEW = (36, 115)


def opening(off, package, scratch):
    cfg = package["scenario"]
    if str(off) in package["windows"]:
        data = package["windows"][str(off)]
        q, dates = data["queue"], data["dates"]
        if digest(q) != data["queue_sha"]:
            raise ValueError("opening queue hash changed")
        if off in PANEL:
            opening_hash = digest(
                [
                    (
                        t["task_id"],
                        t["remaining_work"],
                        t["status"],
                        t["start_time"] is not None,
                        t["is_paused"],
                        t["arrival_time"] + t["deadline"],
                    )
                    for t in q["tasks"]
                ]
            )
            if opening_hash != days("v63", off)[0]["opening_task_inventory"]:
                raise ValueError("source queue differs from archived native evaluation")
    else:
        old = off - (12 if off in CONFIRM else 6)
        end = days("v63", old)[-1]
        q = end["next_task_queue"]
        calendar = registered()[0]
        if abs(end["inventory"]["final_energy_kwh"] - 50) > 1e-7:
            raise ValueError("open state is outside the common SOC boundary")
        if off in CONFIRM:
            _, _, _, q = sequence(
                ResearchReference("fixed"),
                cfg,
                None,
                calendar[old + 6 : off],
                scratch,
                "bridge",
                queue=q,
                persist=False,
            )
        dates = calendar[off : off + 6]
    if (
        q["day_index"] != off
        or q["next_origin"] != dates[0]
        or dates != registered()[0][off : off + 6]
    ):
        raise ValueError("opening date mismatch")
    return dates, q


def run_arm(off, arm, dates, q, cfg, scratch, weights, flags, tape=None):
    heads = TaskPriceHead() if arm == "untrained_price" else RepairHeads()
    if arm == "ppo":
        heads = heads_from(weights)
        heads.load_state_dict(weights)
    cls = RepairController if tape is None else FixedStorage
    ctrl = cls(
        inputs()[0],
        warm_source()[1],
        heads,
        NOISE,
        preview=False,
        group_budget=True,
        stock_value=True,
        reserve_solar_work=arm == "untrained_solar"
        or (arm == "rule" and flags.get("reserve_solar_work", False)),
        **({} if tape is None else {"commands": tape}),
    )
    return controlled_rollout(ctrl, cfg, dates, q, NOISE, scratch, str(off))


def metrics(base, ds):
    r = comparison(base, ds)
    if (
        not r["matched"]
        or r["missed"]
        or any(abs(ds[j]["inventory"]["final_energy_kwh"] - 50) > 1e-6 for j in (3, 5))
    ):
        raise ValueError("incomparable task delivery or endpoint")
    a, b = readings(base), readings(ds)
    price = a["price"].reshape(-1, 48)
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, np.argsort(price, axis=1, kind="stable")[:, -12:], True, axis=1)
    for label, mask in (("high", high.ravel()), ("low", a["low"])):
        grid = a["grid"] > 1e-7
        for kind, reference_mask in (("grid", grid), ("no_grid", ~grid)):
            band = mask & reference_mask
            r[label + "_" + kind + "_work_delta"] = float((b["work"] - a["work"])[band].sum())
        for tag, mask_power in (
            ("both_grid", grid & (b["grid"] > 1e-7)),
            ("both_offgrid", ~grid & (b["grid"] <= 1e-7)),
            ("started_grid", ~grid & (b["grid"] > 1e-7)),
            ("stopped_grid", grid & (b["grid"] <= 1e-7)),
            ("base_spill", a["spill"] > 1e-7),
        ):
            r[label + "_" + tag + "_work_delta"] = float(
                (b["work"] - a["work"])[mask & mask_power].sum()
            )
        r[label + "_direct_pv_delta"] = float(
            (np.minimum(b["pv"], b["site"]) - np.minimum(a["pv"], a["site"]))[mask].sum()
        )
        r[label + "_grid_kwh_saved"] = float((a["grid"] - b["grid"])[mask].sum())
        r[label + "_bill_saved"] = float(((a["grid"] - b["grid"]) * a["price"])[mask].sum())
    slots = steps(ds[:4])
    ref = steps(base[:4])
    for name, control in (("base", ref), ("candidate", slots)):
        grade = [
            d["a_raw"]
            for slot in control
            for d in (slot.get("task_decision") or {}).get("decisions", ())
            if len(d["options"]) == 3 and d["options"][-1] - d["options"][0] > 1e-6
        ]
        r[name + "_three_grade_counts"] = np.bincount(grade, minlength=3).tolist()
    spill_by_choice = {kind: [0, 0.0] for kind in ("no_choice", "could_raise", "all_max")}
    for slot, spilled in zip(slots, b["spill"][: len(slots)], strict=True):
        if spilled <= 1e-7:
            continue
        decisions = (slot.get("task_decision") or {}).get("decisions")
        if decisions is None:
            continue
        optional = [d for d in decisions if d["options"][-1] - d["options"][0] > 1e-6]
        reason = (
            "no_choice"
            if not optional
            else "could_raise"
            if any(d["options"][-1] - d["requested"] > 1e-6 for d in optional)
            else "all_max"
        )
        ledger = spill_by_choice[reason]
        ledger[0] += 1
        ledger[1] += float(spilled)
    r["control_spill_by_grade"] = spill_by_choice
    r.update(
        direct_pv_delta=float(
            (a["spill"] + a["solar_charge"] - b["spill"] - b["solar_charge"]).sum()
        ),
        site_saved=float((a["site"] - b["site"]).sum()),
        charge_diff_kwh=sum(
            abs(x["charge_kwh"] - y["charge_kwh"]) for x, y in zip(slots, ref, strict=True)
        ),
        discharge_diff_kwh=sum(
            abs(x["discharge_kwh"] - y["discharge_kwh"]) for x, y in zip(slots, ref, strict=True)
        ),
        restore_work_saved=sum(
            x["restore_work"] - y["restore_work"]
            for x, y in zip(steps(base), steps(ds), strict=True)
        ),
        battery_raw_changes=sum(
            x["raw"][-1] != y["raw"][-1] for x, y in zip(slots, ref, strict=True)
        ),
    )
    return r


def evaluate_offset(off, *, package, weights, flags, fixed):
    torch.set_num_threads(1)
    cfg = package["scenario"]
    results = []
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        dates, q = opening(off, package, tmp)
        base = run_arm(off, "base", dates, q, cfg, tmp, None, {})
        peer = (
            days("v62_seed2", off)
            if off in PANEL
            else trajectory(
                controller("v62_seed2", "native", None), cfg, dates, q, NOISE, tmp, "v62"
            )
        )
        old = metrics(peer, base)
        arms = (["ppo"] if weights is not None else []) + (["rule"] if flags else [])
        if weights is not None and "task_price" in weights:
            arms.insert(0, "untrained_price")
        if weights is not None and "solar_bid" in weights:
            arms.insert(0, "untrained_solar")
        for arm in arms:
            alt = run_arm(off, arm, dates, q, cfg, tmp, weights, flags)
            row = dict(offset=off, arm=arm, baseline_v62_bill=old["bill"], **metrics(base, alt))
            r = metrics(peer, alt)
            row.update(
                v62_bill=r["bill"],
                v62_low=r["low"],
                v62_high=r["high"],
                v62_spill=r["spill_saved"],
            )
            if fixed:
                tape = {s["task_step"]: s["raw"][-1] for s in steps(base[:4])}
                trial = run_arm(off, arm, dates, q, cfg, tmp, weights, flags, tape=tape)
                recorded = metrics(base, trial)
                if recorded["battery_raw_changes"]:
                    raise ValueError("replayed battery command diverged")
                row.update(
                    {
                        "fixed_" + k: recorded[k]
                        for k in (
                            "bill",
                            "wear_bill",
                            "spill_saved",
                            "direct_pv_delta",
                            "charge_diff_kwh",
                            "discharge_diff_kwh",
                        )
                    }
                )
            results.append(row)
            print(off, arm, round(row["bill"], 4), round(row["spill_saved"], 4), flush=True)
    return results


def evaluate(folder, package_path, checkpoint, flags, offsets, fixed, workers=1):
    if not offsets or len(set(offsets)) != len(offsets) or workers < 1:
        raise ValueError("expected unique evaluation dates and a positive worker count")
    if not flags and checkpoint is None:
        raise ValueError("an experimental arm is required")
    if flags.keys() - {"reserve_solar_work"}:
        raise ValueError("unknown task policy")
    verify_sources()
    torch.set_num_threads(1)
    package = json.loads(gzip.decompress(package_path.read_bytes()))
    if digest(package) not in {
        "79baa2fe0bd15564b7f65a3ef7e726b7cc8f211c0d1d3987e3109b6c3269b6ee",
        "93afcc45fdfe00273ef9b9bcf4efe6e294e741eacc1aab4093d9ba097b4a58f8",
    }:
        raise ValueError("source-bound opening bundle changed")
    cfg = package["scenario"]
    weights = None
    if checkpoint:
        ck = read_checkpoint(checkpoint)
        registration = json.loads((checkpoint.parent / "registration.json").read_text())
        receipt = json.loads((checkpoint.parent / "report.json").read_text())
        if (
            sha(checkpoint) != receipt["checkpoint_sha"]
            or digest(registration) != ck["binding"]
            or registration["scenario_hash"] != digest(cfg)
            or registration["actor"] != sha(warm_source()[0] / "boundary.pt")
            or ck["schema"] != registration["schema"]
            or ck["batch"] != 4
            or ck["policy"]["battery"].count_nonzero()
            or any(abs(i - j) < 6 for i in offsets for j in registration["fit"])
        ):
            raise ValueError("wrong training checkpoint, changed storage, or dates overlap")
        weights = ck["policy"]
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    spec = dict(
        seed=0,
        sampled_noise=NOISE,
        flags=flags,
        offsets=offsets,
        fixed=fixed,
        opening_sha=sha(package_path),
        scenario_hash=digest(cfg),
        checkpoint_sha=sha(checkpoint) if checkpoint else None,
    )

    def publish(status, failure=None):
        write_run(
            folder.name,
            base_dir=str(folder.parent),
            config=spec,
            metrics=pd.DataFrame(rows),
            report=dict(rows=rows),
            seed=0,
            dependency_lock_hash=sha(ROOT / "uv.lock"),
            data_hash=spec["opening_sha"],
            scenario_hash=spec["scenario_hash"],
            command=" ".join(__import__("sys").argv),
            status=status,
            failure_classification=failure,
        )

    publish("running")
    try:
        worker = partial(
            evaluate_offset, package=package, weights=weights, flags=flags, fixed=fixed
        )
        with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
            for result in pool.map(worker, offsets) if pool else map(worker, offsets):
                rows.extend(result)
                publish("running")
    except Exception as exc:
        publish("failed", str(exc))
        raise
    publish("success")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--openings", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--flags", nargs="+", default=[])
    p.add_argument("--offsets", nargs="+", type=int, required=True)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    evaluate(
        args.folder,
        args.openings,
        args.checkpoint,
        dict.fromkeys(args.flags, True),
        args.offsets,
        args.fixed,
        args.workers,
    )
