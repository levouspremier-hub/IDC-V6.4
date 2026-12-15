"""Reproduce the task checkpoint and isolate settlement versus service previews on fixed slots."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from envs.pv_surplus_control import PRICE_REFERENCE
from evaluation.solar_accounting import readings
from safe_rl_v2.booked_task_dispatch import SCHEMA, BookedTaskDispatch
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.audit_task_energy_dispatch import load_retained
from scripts.check_metered_task_solar import signature, slot_audit
from scripts.fit_booked_task_dispatch import PARENT
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.train_compute_only_dispatch import Archive
from scripts.train_task_energy_dispatch import pair
from scripts.train_task_opportunity_head import steps
from scripts.train_task_timing_value import CHECK, EPS, rollout
from scripts.v6_task_value import opening, registered


def load_candidate(folder, *, fitted=False):
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    report = json.loads((folder / "report.json").read_text())
    if json.loads((folder / "manifest.json").read_text())["status"] != "success":
        raise ValueError("unfinished fit")
    for filename, expected in report["hashes"].items():
        if sha(folder / filename) != expected:
            raise ValueError("altered task fit")
    name = "retained.pt" if "retained.pt" in report["hashes"] else "candidate.pt"
    if name == "retained.pt" and not report["target"]:
        raise ValueError("unqualified retained task policy")
    ck = read_checkpoint(folder / name)
    if ck["schema"] != SCHEMA or cfg["schema"] != SCHEMA or ck["binding"] != digest(cfg):
        raise ValueError("incompatible task fit")
    model = BookedTaskDispatch()
    model.load_state_dict(ck["policy"])
    frozen = {k: v for k, v in model.state_dict().items() if k != "booked_setting"}
    if (
        model.booked_setting.tolist() != report["selected"]
        or policy_state_hash(frozen) != report["parent_hash"]
        or sha(PARENT / "retained.pt") != cfg["parent"]
        or report["parent_hash"] != policy_state_hash(load_retained(PARENT).state_dict())
    ):
        raise ValueError("parent task or battery weights differ")
    if fitted:
        setting = json.loads((folder / "fit.json").read_text())["selected"]
        if report.get("fitted", setting) != setting:
            raise ValueError("fitted setting differs from the locked fit")
        model.booked_setting.copy_(torch.tensor(setting))
    model.precise_terminal_meter = cfg.get("precise_terminal_meter", False)
    return model.requires_grad_(False).eval()


def ablation(key, cfg):
    off, seed = key
    src, reg, _ = registered("R6")
    dates, queue = opening(src, reg, off)
    model = load_retained(PARENT)
    original = model.schedule_task

    def previous_preview(*args):
        with patch.object(model, "metered_solar_settlement", False):
            return original(*args)

    with patch.object(model, "schedule_task", previous_preview), TemporaryDirectory() as tmp:
        bridge = rollout(model, cfg, dates, queue, seed, Path(tmp), "bridge")
    if bridge is None:
        raise ValueError("incomplete physical-only bridge")
    slot_audit(bridge, True)
    old = read_days(PARENT.parent / "task_energy40_s0", f"policy_2_3_{off}_{seed}")
    new = read_days(PARENT, f"metered_{off}_{seed}")
    old_m, bridge_m, new_m = map(readings, (old, bridge, new))
    high = (old_m["price"] >= PRICE_REFERENCE) & (old_m["grid"] > EPS)
    solar = old_m["spill"] > EPS
    still_solar = new_m["spill"] > EPS
    result = dict(
        offset=off,
        seed=seed,
        matched=pair(old, bridge, off, seed)["matched"] and pair(bridge, new, off, seed)["matched"],
    )
    for name, a, b in (
        ("settlement", old_m, bridge_m),
        ("preview", bridge_m, new_m),
        ("joint", old_m, new_m),
    ):
        work = b["work"] - a["work"]
        result[name] = dict(
            high_out=float(-work[high].sum()),
            pv_in_old=float(work[solar].sum()),
            pv_in_new=float(work[still_solar].sum()),
        )
    return result


def task_forks(folder, model, cfg):
    """First two dates with each metered opportunity. Only the current compute request changes."""
    setting = model.booked_setting.tolist()
    result = {"high": [], "spill": []}
    src, reg, _ = registered("R6")
    for off in CHECK:
        for seed in (202741, 202742):
            label = f"dispatch_{setting[0]}_{setting[1]}_{off}_{seed}"
            if not (folder / (label + "_tail.json.gz")).exists():
                continue
            after = read_days(folder, label)
            trace = steps(after[:4])
            m = readings(after)
            for name, proofs in result.items():
                if len(proofs) >= 2 or any(p["offset"] == off for p in proofs):
                    continue

                def opportunity(i, slot, name=name, m=m):
                    flexible = any(
                        w > EPS and key not in slot["bounds"]["deadline_work"]
                        for key, w in slot["bounds"]["reserved_future_work"].items()
                    )
                    if name == "high":
                        return (
                            flexible
                            and m["price"][i] >= PRICE_REFERENCE
                            and m["grid"][i] > EPS
                            and slot["raw"][0] == 0
                        )
                    return (
                        flexible
                        and m["spill"][i] > EPS
                        and slot["raw"][0] > 0
                        and slot["bounds"]["start_kwh"] >= 80
                    )

                i = next((i for i, st in enumerate(trace) if opportunity(i, st)), None)
                if i is None:
                    continue
                dates, q = opening(src, reg, off)
                original = model.act
                index = -1

                def fork(state, rng, *, original=original, i=i, name=name, **kwargs):
                    nonlocal index
                    index += 1
                    raw, order, lp, value = original(state, rng, **kwargs)
                    if index == i:
                        raw = raw.clone()
                        raw[:-1] = 1.0 if name == "high" else 0.0
                        lp = model.evaluate(state, raw, order)[0]
                    return raw, order, lp, value

                with patch.object(model, "act", fork), TemporaryDirectory() as tmp, torch.no_grad():
                    before = rollout(model, cfg, dates, q, seed, Path(tmp), "opposite")
                record = dict(offset=off, seed=seed, slot=i, matched=False)
                proofs.append(record)
                if before is None:
                    continue
                b = steps(before)
                for j in range(i):
                    if digest(
                        [trace[j][k] for k in ("raw", "mapped", "served", "end_kwh")]
                    ) != digest([b[j][k] for k in ("raw", "mapped", "served", "end_kwh")]):
                        raise ValueError("different prefix at task fork")
                if (
                    trace[i]["raw"][-1] != b[i]["raw"][-1]
                    or tuple(trace[i]["order"]) != tuple(b[i]["order"])
                    or trace[i]["bounds"]["start_kwh"] != b[i]["bounds"]["start_kwh"]
                ):
                    raise ValueError("fork changed incoming state, battery request or rank")
                old = readings(before)
                row = pair(before, after, off, seed)
                delta = float(m["work"][i] - old["work"][i])
                record.update(
                    matched=row["matched"],
                    work_now=delta,
                    request=[b[i]["raw"][0], trace[i]["raw"][0]],
                    spill_saved_now=float(old["spill"][i] - m["spill"][i]),
                    later_grid_saved=float((old["grid"][i + 1 :] - m["grid"][i + 1 :]).sum()),
                    bill=row["bill"],
                    cost=row["cost"],
                    carbon=row["carbon"],
                )
                record["credited"] = bool(
                    row["matched"]
                    and (delta < -EPS if name == "high" else delta > EPS)
                    and min(row["bill"], row["cost"], row["carbon"]) > EPS
                    and (
                        name == "high"
                        or min(record["spill_saved_now"], record["later_grid_saved"]) > EPS
                    )
                )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--folder", type=Path)
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--forks", action="store_true")
    a = p.parse_args()
    cfg = Archive(a.source).spec["config"]
    result = {}
    if a.ablation:
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows = list(
                pool.map(
                    partial(ablation, cfg=cfg), [(o, s) for o in CHECK for s in (202741, 202742)]
                )
            )
        if not all(r["matched"] for r in rows):
            raise ValueError("different deliveries in bridge")
        result["bridge"] = rows
        result["totals"] = {
            arm: {k: sum(r[arm][k] for r in rows) for k in rows[0][arm]}
            for arm in ("settlement", "preview", "joint")
        }
    if a.folder:
        model = load_candidate(a.folder)
        if a.forks:
            result["task_forks"] = task_forks(a.folder, model, cfg)
        v = model.booked_setting.tolist()
        off, n = CHECK[0], 202741
        src, reg, _ = registered("R6")
        dates, queue = opening(src, reg, off)
        with TemporaryDirectory() as tmp:
            fresh = rollout(model, cfg, dates, queue, n, Path(tmp), "reloaded")
        expected = read_days(a.folder, f"dispatch_{v[0]}_{v[1]}_{off}_{n}")
        if fresh is None or signature(fresh) != signature(expected):
            raise ValueError("checkpoint replay differs")
        cfg_run = yaml.safe_load((a.folder / "config.yaml").read_text())
        totals = dict(slots=0, avoidable=0.0, unused=0.0)
        peak = 0.0
        for _label, calendar in (
            ("history", [(o, s) for o in cfg_run["history"] for s in cfg_run["history_seeds"]]),
            ("fresh", [(o, cfg_run["fresh_seed"]) for o in cfg_run["fresh"]]),
        ):
            for o, s in calendar:
                days = read_days(a.folder, f"dispatch_{v[0]}_{v[1]}_{o}_{s}")
                audit = slot_audit(days, True)
                for k in totals:
                    totals[k] += audit[k]
                peak = max(peak, max(t["grid_kw"] for t in steps(days)))
        result.update(
            control_all=totals,
            max_grid_kw=peak,
            reproduced=signature(fresh),
            slots=len(readings(fresh)["grid"]),
            control=slot_audit(fresh, True),
        )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
