"""Run the repaired executor on archived train dates without a parameter update."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from envs.mixed_cloud import mixed_queue
from envs.pv_surplus_control import configure as configure_solar
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from safe_rl_v2.grid_pv_control import configure
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy
from safe_rl_v2.v63_repair import RepairController, RepairHeads
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.audit_v63_site_power import days, verify_sources
from scripts.compute_shift_meters import record_jobs
from scripts.direct_service_windows import NOISE
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT, registered
from scripts.report_v63 import comparison
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import steps
from scripts.train_v63 import PANEL
from scripts.train_v63_repair import warm_source


@lru_cache
def inputs():
    release = json.loads((ROOT / "configs/experiments/v6.0-R6.json").read_text())
    path = ROOT / "runs/model_backups/v6.0/R6"
    for name in ("registration.json", "R6.pt"):
        if sha(path / name) != release["copies"][name]["sha256"]:
            raise ValueError("R6 backup hash mismatch")
    ck = read_checkpoint(path / "R6.pt")
    if digest(json.loads((path / "registration.json").read_text())) != ck["binding"]:
        raise ValueError("R6 backup registration mismatch")
    donor = ServiceStorageWaitPolicy()
    donor.load_state_dict(ck["policy"])
    donor.metered_solar_settlement = True
    cfg = configure(registered()[2])
    cfg["research_scenario"] = "pv60_surplus"
    cfg["training"].update(pv_following_action=True, deadline_reservation="restore-aware-exact-v2")
    configure_solar(cfg)
    return donor.eval(), cfg


def replay(
    native,
    folder,
    *,
    placement,
    first,
    flip=None,
    preview=False,
    controller_factory=RepairController,
    **controller_options,
):
    if first not in (0, 1) or (first == 0 and native[0]["origin"] != days("v63", 0)[0]["origin"]):
        raise ValueError("full replay requires the registered offset-zero opening")
    donor, cfg = inputs()
    ctrl = controller_factory(
        donor,
        warm_source()[1],
        RepairHeads(),
        NOISE,
        placement=placement,
        preview=preview,
        flip=flip,
        **controller_options,
    )
    opening = native[0]["next_task_queue"] if first else mixed_queue(native[0]["origin"])
    energy = native[0]["inventory"]["final_energy_kwh"] if first else 50.0
    with torch.no_grad(), record_jobs(), forbid_online_optimization():
        head, _, energy, queue = sequence(
            ctrl,
            cfg,
            torch.Generator().manual_seed(NOISE),
            [d["origin"] for d in native[first:4]],
            folder,
            "repair",
            energy=energy,
            queue=opening,
            persist=False,
        )
        tail, _, _, _ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            [d["origin"] for d in native[4:]],
            folder,
            "tail",
            energy=energy,
            queue=queue,
            persist=False,
        )
    return [*native[:first], *head, *tail]


def summary(native, peer, trial):
    row = dict(
        vs_v63=comparison(native, trial),
        vs_v62=comparison(peer, trial),
        site_saved_kwh=sum(
            a["idc_kwh"] - b["idc_kwh"] for a, b in zip(steps(native), steps(trial), strict=True)
        ),
        end_kwh=[trial[i]["inventory"]["final_energy_kwh"] for i in (3, 5)],
    )
    if not row["vs_v63"]["matched"] or any(abs(e - 50.0) > 1e-6 for e in row["end_kwh"]):
        raise ValueError("changed task delivery or terminal SOC")
    return row


def intervention(native, base, folder, i, key, index):
    origin = steps(base)[i]
    trial = replay(native, folder, placement=True, first=1, flip=(origin["task_step"], key, index))
    left, right = steps(base), steps(trial)
    if any(
        (a["raw"], a["served"], a["end_kwh"]) != (b["raw"], b["served"], b["end_kwh"])
        for a, b in zip(left[:i], right[:i], strict=True)
    ):
        raise ValueError("directed intervention changed its prefix")
    branch = right[i]
    if key == "battery":
        if (
            origin["reference_controller"]["battery"]["law"]
            != branch["reference_controller"]["battery"]["law"]
        ):
            raise ValueError("battery law differs at the intervention")
        chosen = branch["reference_controller"]["battery"]["a_raw"]
    else:
        old = next(r for r in origin["task_decision"]["decisions"] if r["id"] == key)
        new = next(r for r in branch["task_decision"]["decisions"] if r["id"] == key)
        if old["options"] != new["options"] or old["law"] != new["law"]:
            raise ValueError("task options differ at the intervention")
        chosen = new["a_raw"]
    if chosen != index:
        raise ValueError("wrong intervention action")
    row = comparison(base, trial)
    peak_slot = max(i, 3 * 48 + 40)
    delta_charge = sum(
        b["charge_kwh"] - a["charge_kwh"]
        for a, b in zip(left[i:peak_slot], right[i:peak_slot], strict=True)
    )
    delta_discharge = sum(
        b["discharge_kwh"] - a["discharge_kwh"]
        for a, b in zip(left[i:peak_slot], right[i:peak_slot], strict=True)
    )
    opening_change = (
        right[peak_slot]["bounds"]["start_kwh"] - left[peak_slot]["bounds"]["start_kwh"]
    )
    if abs(0.95 * delta_charge - delta_discharge / 0.95 - opening_change) > 1e-7:
        raise ValueError("peak inventory change does not reconcile with AC flows")
    return dict(
        slot=i,
        key=key,
        action=index,
        matched=row["matched"],
        bill_saved=row["bill"],
        wear_bill_saved=row["wear_bill"],
        work=branch["served"].get(key, 0.0) if key != "battery" else None,
        charge=branch["charge_kwh"],
        discharge=branch["discharge_kwh"],
        peak_open_kwh=right[peak_slot]["bounds"]["start_kwh"],
        peak_open_change_kwh=opening_change,
        interval_extra_charge_kwh=delta_charge,
        interval_extra_discharge_kwh=delta_discharge,
    )


def task_strata(native, base, folder):
    meters = readings(base)
    pools = {}
    for i, s in enumerate(steps(base)):
        if not 48 <= i < 192:
            continue
        if meters["spill"][i] > 1e-7:
            kind = "spill"
        elif meters["grid"][i] > 1e-7:
            kind = "cheap_grid" if meters["low"][i] else "other_grid"
        else:
            continue
        for r in s["task_decision"]["decisions"]:
            if len(r["options"]) != 3 or r["options"][-1] - r["options"][0] <= 1e-6:
                continue
            pools.setdefault(kind, []).append(
                (r["options"][-1] - r["options"][0], i, r["id"], r["a_raw"])
            )
    out = {}
    for kind, pool in pools.items():
        _, i, key, actual = max(pool)
        arms = [intervention(native, base, folder, i, key, j) for j in range(3)]
        out[kind] = dict(eligible=len(pool), actual=actual, arms=arms)
    return out


def audit():
    verify_sources()
    torch.set_num_threads(1)
    result = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for off in PANEL:
            native, peer = days("v63", off), days("v62_seed2", off)
            identity = replay(native, folder, placement=False, first=1)
            error = max(
                abs(a[k] - b[k])
                for a, b in zip(steps(native), steps(identity), strict=True)
                for k in ("end_kwh", "completed_work", "purchase_sgd", "idc_kwh")
            )
            if error > 1e-7:
                raise ValueError(f"zero-update identity failed for offset {off}: {error}")
            base = replay(native, folder, placement=True, first=1)
            result[off] = dict(
                identity_max_error=error, sealed_first_day=summary(native, peer, base)
            )
            if off == 0:
                full = replay(native, folder, placement=True, first=0, preview=True)
                result[off]["four_days"] = summary(native, peer, full)
            if off in (92, 138):
                i = 3 * 48 + (43 if off == 92 else 21)
                support = inputs()[0].battery_support.tolist()
                actions = (0.0, 0.5, 1.0) if off == 92 else (-1.0, -0.5, 0.0)
                result[off]["battery_interventions"] = [
                    intervention(native, base, folder, i, "battery", support.index(action))
                    for action in actions
                ]
            if off == 92:
                # Largest three-way opportunity in the controlled interval, before seeing bills.
                options = [
                    (r["options"][-1] - r["options"][0], i, r["id"])
                    for i, s in enumerate(steps(base))
                    if 48 <= i < 192
                    for r in s["task_decision"]["decisions"]
                    if len(r.get("options", [])) == 3
                ]
                _, i, key = max(options)
                result[off]["task_interventions"] = [
                    intervention(native, base, folder, i, key, j) for j in range(3)
                ]
                result[off]["task_by_supply"] = task_strata(native, base, folder)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.errstate(invalid="raise"):
        report = audit()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False, default=lambda v: v.item())
