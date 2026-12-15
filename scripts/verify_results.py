"""Recompute the V6.4 comparison table using only Python's standard library."""

import csv
import hashlib
import json
from math import fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/2026-12-07-v64-paper-audit"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_weights():
    spec = json.loads((ROOT / "configs/experiments/v64-three-seed-test.json").read_bytes())
    for seed in spec["seeds"]:
        folder = ROOT / "runs" / f"v64_fresh_joint_s{seed}_1m"
        for step, key in [(0, "zero_sha256"), (1000128, "checkpoint_sha256")]:
            path = folder / f"stage_{step}.pt"
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec[key][str(seed)]:
                raise ValueError(f"Unexpected checkpoint: {path.name}, seed {seed}")


def reduction(panel, candidate, reference, column):
    cost = fsum(float(window[candidate][column]) for window in panel.values())
    base = fsum(float(window[reference][column]) for window in panel.values())
    return 100 * (1 - cost / base)


def main():
    verify_weights()
    rows = read_rows(DATA / "逐窗供电与实付电表.csv")
    annual = read_rows(DATA / "等时域年度对照.csv")
    original = read_rows(ROOT / "docs/research/2026-12-05-v64-joint-milp/分年汇总.csv")
    expected = {(r["year"], r["seed"]): float(r["saved_pct"]) for r in annual}
    battery = {
        (r["year"], r["seed"]): float(r["wear_bill_pct"])
        for r in original if r["scope"] == "all" and r["comparison"] == "battery"
    }
    if len(rows) != 360:
        raise ValueError("Expected 24 windows and 15 trajectories per window")
    print("Year  Seed  Windows  Bill vs rule (6 h)  Cost incl. wear vs battery-only")
    for year, count in [("2024", 15), ("2025", 9)]:
        panel = {}
        for row in rows:
            if row["year"] != year:
                continue
            window = panel.setdefault(row["date"], {})
            if row["arm"] in window or int(row["slots"]) != 288:
                raise ValueError("Duplicate trajectory or incomplete window")
            if int(row["missed"]) or not 0 <= float(row["residual_kw"]) <= 1e-7:
                raise ValueError("Missed deadline or inconsistent meter")
            window[row["arm"]] = row
        if len(panel) != count or any(len(window) != 15 for window in panel.values()):
            raise ValueError(f"Incomplete {year} calendar")
        for seed in ("0", "1", "2"):
            bill = reduction(panel, "short" + seed, "rule12", "bill")
            wear = reduction(panel, "joint" + seed, "battery" + seed, "wear_bill")
            for actual, table in [(bill, expected), (wear, battery)]:
                if not isclose(actual, table[year, seed], abs_tol=1e-7):
                    raise ValueError(f"Cost reduction mismatch: {year}, seed {seed}")
            print(f"{year}  {seed:>4}  {count:>7}  {bill:>16.2f}%  {wear:>28.2f}%")
    print("Verified 6 checkpoints, 360 trajectories and 12 cost reductions.")


if __name__ == "__main__":
    main()
