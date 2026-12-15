"""Same-job and same-calendar comparison of the registered R6, V6.2 and retained V6.3."""

import argparse
import gzip
import json
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from evaluation.solar_accounting import readings
from runs.writer import run_path, write_run
from scripts.audit_grid_pv_training import sha
from scripts.audit_v63_repair import days, inputs, verify_sources
from scripts.direct_service_windows import NOISE, controlled_rollout, strict
from scripts.evaluate_task54 import opening
from scripts.load_v63_task54 import load_task54
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT
from scripts.replay_v63_site_power import controller
from scripts.report_task54 import GROUPS
from scripts.report_task55_100k import OPENING_DIGEST
from scripts.report_v63 import comparison
from scripts.train_task_opportunity_head import outcome, steps, trajectory
from scripts.train_v63 import PANEL


def totals(ds):
    m = readings(ds)
    s = outcome(ds)
    price = m["price"].reshape(-1, 48)
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, np.argsort(price, axis=1, kind="stable")[:, -12:], True, axis=1)
    direct = m["direct"]
    if not np.allclose(m["pv"], direct + m["solar_charge"] + m["spill"], rtol=0, atol=1e-7):
        raise ValueError("PV accounting mismatch")
    if any(abs(ds[i]["inventory"]["final_energy_kwh"] - 50) > 1e-6 for i in (3, 5)):
        raise ValueError("SOC boundary changed")
    row = {k: float(s[k]) for k in ("bill", "wear_bill", "carbon")}
    row.update(due=int(s["due"]), missed=int(s["missed"]), direct=float(direct.sum()))
    row.update(
        {k: float(m[k].sum()) for k in ("site", "pv", "grid", "spill", "solar_charge", "work")}
    )
    for label, mask in (
        ("high", high.ravel()),
        ("low", m["low"]),
        ("middle", ~(high.ravel() | m["low"])),
    ):
        row[label] = float(m["work"][mask].sum())
        row[label + "_grid"] = float(m["grid"][mask].sum())
        row[label + "_bill"] = float((m["grid"] * m["price"])[mask].sum())
    return row


def measure(off, *, package, reference):
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        dates, q = opening(off, package, scratch)
        cfg = package["scenario"]
        # Use the SHA-verified local copy of the native R6 from the historical protocol.
        r6 = deepcopy(inputs()[0])
        r6.precise_terminal_meter = True
        ds = trajectory(r6, cfg, dates, q, NOISE, scratch, "r6")
        if off in PANEL:
            old = days("r6", off)
            for a, b in zip(steps(old), steps(ds), strict=True):
                if (
                    a["raw"] != b["raw"]
                    or a["served"] != b["served"]
                    or abs(a["end_kwh"] - b["end_kwh"]) > 1e-7
                ):
                    raise ValueError(f"native R6 differs from archived R6 at {off}")
            v62 = days("v62_seed2", off)
        else:
            v62 = trajectory(
                controller("v62_seed2", "native", None), cfg, dates, q, NOISE, scratch, "v62"
            )
        cur = controlled_rollout(load_task54(), cfg, dates, q, NOISE, scratch, "retained")
        rows = []
        for name, model in (("R6", ds), ("V6.2", v62), ("V6.3", cur)):
            row = totals(model)
            row.update(
                model=name,
                offset=off,
                first_day=dates[0],
                group=next(k for k, v in GROUPS.items() if off in v),
                queue_sha=digest(q),
                matched=strict(model, cur),
            )
            if name != "V6.3":
                paireval = comparison(model, cur)
                for k in ("high_to_low", "low_to_high", "high_grid_to_spill"):
                    row[k] = paireval[k]
            rows.append(row)
        a, b = rows[1:]
        anchor = reference[off]
        for r, expected in (
            (b["bill"], anchor["ref_bill"] - anchor["bill"]),
            (a["bill"] - b["bill"], anchor["v62_bill"]),
            (b["low"] - a["low"], anchor["v62_low"]),
            (b["high"] - a["high"], anchor["v62_high"]),
            (a["spill"] - b["spill"], anchor["v62_spill"]),
        ):
            if abs(r - expected) > 1e-6:
                raise ValueError(f"registered V6.2/V6.3 replay mismatch at {off}")
        return rows


def main(name, workers):
    verify_sources()
    folder = run_path(name, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    path = ROOT / "runs/task54_inputs/verified_openings_last.json.gz"
    pkg = json.loads(gzip.decompress(path.read_bytes()))
    if digest(pkg) != OPENING_DIGEST:
        raise ValueError("opening archive changed")
    reference = {
        r["offset"]: r
        for src in ("task54_solar_final", "task54_solar_last")
        for r in json.loads((ROOT / "runs" / src / "report.json").read_text())["rows"]
        if r["arm"] == "untrained_solar"
    }
    offsets = sorted(i for g in GROUPS.values() for i in g)
    if sorted(reference) != offsets or len(set(offsets)) != 24:
        raise ValueError("reference calendar mismatch")
    config = dict(
        offsets=offsets,
        registration_sha=sha(ROOT / "configs/experiments/v63-task54.json"),
        opening_sha=sha(path),
        execution_noise=NOISE,
        groups=GROUPS,
        r6_sha=sha(ROOT / "runs/model_backups/v6.0/R6/R6.pt"),
        v62_sha=sha(ROOT / "runs/r62_replica_s2_final/final.pt"),
    )
    rows = []

    def publish(status, failure=None):
        write_run(
            folder.name,
            base_dir=folder.parent,
            config=config,
            metrics=pd.DataFrame(rows),
            report=dict(rows=rows),
            seed=0,
            command=shlex.join(sys.argv),
            dependency_lock_hash=sha(ROOT / "uv.lock"),
            data_hash=sha(path),
            scenario_hash=digest(pkg["scenario"]),
            status=status,
            failure_classification=failure,
        )

    publish("running")
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(partial(measure, package=pkg, reference=reference), offsets):
                rows.extend(result)
                print(result[0]["offset"], [r["matched"] for r in result], flush=True)
                publish("running")
    except Exception as exc:
        publish("failed", str(exc))
        raise
    publish("success")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    main(args.run, args.workers)
