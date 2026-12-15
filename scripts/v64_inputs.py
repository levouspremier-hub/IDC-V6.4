"""Freeze queue-only training openings and a separate V6.3 behaviour benchmark."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.research_dispatch import ResearchReference
from evaluation.solar_accounting import readings
from scripts.audit_grid_pv_training import delivered
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import NOISE, controlled_rollout
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT, registered
from scripts.train_economic_repair import summarize
from scripts.train_grid_pv_control import sequence

HOLD = (0, 36, 78, 115, 165, 202)
DATA = ROOT / "runs/v64_inputs58"


def load(name):
    return json.loads(gzip.decompress((DATA / (name + ".json.gz")).read_bytes()))


def save(name, data):
    (DATA / (name + ".json.gz")).write_bytes(
        gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )


def signature(days):
    s = summarize(days)
    return dict(work=delivered(days), pending=s["pending"], due=s["due"], on_time=s["on_time"])


def same_jobs(ref, days):
    actual = signature(days)
    return (
        ref["pending"] == actual["pending"]
        and ref["due"] == ref["on_time"] == actual["due"] == actual["on_time"]
        and all(
            abs(ref["work"].get(k, 0) - actual["work"].get(k, 0)) <= 1e-7
            for k in ref["work"].keys() | actual["work"].keys()
        )
    )


def bands(days):
    m = readings(days)
    price = m["price"].reshape(-1, 48)
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, np.argsort(price, kind="stable", axis=1)[:, -12:], True, axis=1)
    return (high.ravel() & (m["grid"] > 1e-7)).tolist(), (m["spill"] > 1e-7).tolist()


def behavior(days, masks):
    stats = totals(days)
    m = readings(days)
    high, surplus = map(np.asarray, masks)
    slots = [s for d in days for s in d["action_trace"]]
    stats.update(
        work_in_reference_peak=float(m["work"][high].sum()),
        work_in_reference_spill=float(m["work"][surplus].sum()),
        discharge_in_reference_peak=float(
            sum(s["discharge_kwh"] for s, h in zip(slots, high, strict=True) if h)
        ),
        opening_at_first_day_slot18=slots[17]["bounds"]["start_kwh"],
        grid_at_first_day_slot18=float(m["grid"][17]),
        low_price_grid_charge=float(m["grid_charge"][m["low"]].sum()),
    )
    return stats


def main():
    from scripts.evaluate_task54 import opening
    from scripts.load_v63_peak_reserve import load_v63_peak_reserve
    from scripts.report_task55_100k import OPENING_DIGEST

    torch.set_num_threads(1)
    package = json.loads(
        gzip.decompress((ROOT / "runs/task54_inputs/verified_openings_last.json.gz").read_bytes())
    )
    if digest(package) != OPENING_DIGEST:
        raise ValueError("opening package hash mismatch")
    cfg = package["scenario"]
    calendar = registered()[0]
    fit = [i for i in range(len(calendar) - 5) if all(abs(i - h) >= 6 for h in HOLD)]
    DATA.mkdir(exist_ok=False)
    with TemporaryDirectory() as temp:
        path = Path(temp)
        reference = pd.read_parquet(ROOT / "runs/v63_peak_reserve57_procurement/metrics.parquet")
        held = {}
        for off in HOLD:
            dates, q = opening(off, package, path)
            ds = controlled_rollout(load_v63_peak_reserve(), cfg, dates, q, NOISE, path, "ref")
            masks = bands(ds)
            b = behavior(ds, masks)
            stored = reference[(reference.offset == off) & (reference.arm == "repaired")].iloc[0]
            if any(abs(b[k] - stored[k]) > 1e-7 for k in totals(ds)):
                raise ValueError(f"V6.3 meter mismatch at {off}")
            held[off] = dict(
                dates=dates, queue=q, reference=b, signature=signature(ds), masks=masks
            )
        save("benchmark", held)
        # Use one common fixed-policy history for training openings. Carry every job across
        # day boundaries; the actual plant must close the SOC before the next block.
        q = mixed_queue(calendar[0])
        windows = {}
        for off in range(0, len(calendar) - 5, 6):
            days, _, _, _ = sequence(
                ResearchReference("fixed"),
                cfg,
                None,
                calendar[off : off + 6],
                path,
                "fixed",
                queue=q,
                persist=False,
            )
            for j, d in enumerate(days):
                k = off + j
                if k in fit:
                    windows[k] = dict(dates=calendar[k : k + 6], queue=q)
                q = d["next_task_queue"]
        if set(fit) != windows.keys():
            raise ValueError("missing train-only queue")
        save("train", dict(scenario=cfg, windows=windows, hold=HOLD))
        print(f"Verified {len(held)} V6.3 reference windows and {len(windows)} fit openings")


if __name__ == "__main__":
    main()
