"""Summarize the four requested revisions from verified six-day window receipts."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from runs.writer import write_run
from scripts.audit_grid_pv_training import sha
from scripts.audit_v64_paper_windows import ARMS, TOL
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT
from scripts.v64_inputs import load

DEST = ROOT / "docs/research/2026-12-07-v64-paper-audit"
BANDS = ("低", "高")


def generate(source):
    rows, pairs, conditions, regs = [], [], [], {}
    for year, n in [(2024, 15), (2025, 9)]:
        reg = json.loads((source / f"registration-{year}.json").read_text())
        regs[str(year)] = reg
        assert len(reg["starts"]) == n and len(reg["checkpoints"]) == 3
        for s in reg["starts"]:
            p = json.loads((source / f"{year}-{s:02}.json").read_text())
            assert (
                p["start"] == s
                and p["year"] == year
                and {r["arm"] for r in p["results"]} == set(ARMS)
            )
            assert len(p["results"]) == len(ARMS) and len(p["pairs"]) == 3
            rows.extend(p["results"])
            pairs.extend(p["pairs"])
            conditions.append(dict(year=year, date=p["date"], **p["condition"]))
    out = DEST
    out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    pair = pd.DataFrame(pairs)
    cond = pd.DataFrame(conditions)

    def save(df, name):
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.12g")

    # Negative near-zero residuals are not shortages. Keep the unrounded absolute residual.
    data["gap_kw"] = data.gap_kw.clip(lower=0)
    save(data, "逐窗供电与实付电表")
    supply = (
        data.groupby(["year", "arm"])
        .agg(
            windows=("date", "size"),
            slots=("slots", "sum"),
            max_gap_kw=("gap_kw", "max"),
            max_residual_kw=("residual_kw", "max"),
            raw_unserved_kwh=("unserved_kwh", "sum"),
            max_task_error=("group_work_error", "max"),
            windows_within_tolerance=("passed_supply", "sum"),
        )
        .reset_index()
    )
    save(supply, "分方法逐槽核验汇总")
    save(pair, "等时域逐项交付核对")
    (out / "运行登记.json").write_text(json.dumps(regs, ensure_ascii=False, indent=2) + "\n")
    eq, energy, groups, thresholds, bywindow = [], [], [], [], []
    for year, d in data.groupby("year"):
        d = d.set_index(["arm", "date"]).sort_index()
        c = cond[cond.year == year].copy().set_index("date").sort_index()
        for k, label in [("forecast_spare_kwh", "sun"), ("flexible_work", "work")]:
            med = float(c[k].median())
            c[label] = np.where(c[k] <= med, "低", "高")
            thresholds.append(dict(year=year, variable=k, median=med))
        work = []
        for s in range(3):
            joint, battery, rule, short, r12 = (
                d.loc[x].sort_index()
                for x in (f"joint{s}", f"battery{s}", "joint_rule", f"short{s}", "rule12")
            )
            assert joint.index.equals(c.index) and short.index.equals(r12.index)
            signed = pair[(pair.year == year) & (pair.arm == f"short{s}")]
            strict_dates = signed.loc[signed.matched, "date"].tolist()
            pct = 100 * (1 - short.bill.sum() / r12.bill.sum())
            draws = np.random.default_rng(20261207 + int(year)).integers(0, len(c), (20000, len(c)))
            ci = np.quantile(
                100
                * (
                    1
                    - short.bill.to_numpy()[draws].sum(axis=1)
                    / r12.bill.to_numpy()[draws].sum(axis=1)
                ),
                [0.025, 0.975],
            )
            eq.append(
                dict(
                    year=year,
                    seed=s,
                    n=len(c),
                    strict=int(signed.matched.sum()),
                    wins=int((short.bill < r12.bill).sum()),
                    strict_saved_pct=100
                    * (
                        1
                        - short.loc[strict_dates, "bill"].sum()
                        / r12.loc[strict_dates, "bill"].sum()
                    )
                    if strict_dates
                    else None,
                    rule_bill=r12.bill.sum(),
                    short_bill=short.bill.sum(),
                    saved_pct=pct,
                    wear_saved_pct=100 * (1 - short.wear_bill.sum() / r12.wear_bill.sum()),
                    spill_saved_kwh=(r12.spill - short.spill).sum(),
                    carbon_saved_kg=(r12.carbon - short.carbon).sum(),
                    lo=ci[0],
                    hi=ci[1],
                    short_missed=int(short.missed.sum()),
                    rule_missed=int(r12.missed.sum()),
                )
            )
            meters = ["grid", "spill", "site", "charge_kwh", "discharge_kwh"]
            delta = (rule[meters] - joint[meters]).sum()
            lost = delta["charge_kwh"] - delta["discharge_kwh"]
            error = delta["grid"] - (delta["spill"] + delta["site"] + lost)
            if abs(error) > 1e-6:
                raise ValueError(("energy-identity", year, s, error))
            energy.append(
                dict(
                    year=year,
                    seed=s,
                    grid_saved_kwh=delta["grid"],
                    spill_avoided_kwh=delta["spill"],
                    site_saved_kwh=delta["site"],
                    storage_loss_saved_kwh=lost,
                    balance_error_kwh=error,
                )
            )
            w = pd.DataFrame(
                dict(
                    bill=battery.bill - joint.bill,
                    wear=battery.wear_bill - joint.wear_bill,
                    spill=battery.spill - joint.spill,
                    direct=joint.direct - battery.direct,
                    throughput=battery.charge_kwh
                    + battery.discharge_kwh
                    - joint.charge_kwh
                    - joint.discharge_kwh,
                )
            )
            work.append(w)
        date_means = pd.concat(work).groupby(level=0).mean()
        c = c.join(date_means, validate="one_to_one")
        assert c.notna().all().all()
        bywindow.append(c.reset_index())
        for sun in BANDS:
            for w in BANDS:
                g = c[(c.sun == sun) & (c.work == w)]
                groups.append(
                    dict(
                        year=year,
                        sun=sun,
                        work=w,
                        n=len(g),
                        **{
                            k: g[k].mean()
                            for k in ("bill", "wear", "spill", "direct", "throughput")
                        },
                    )
                )
    for x, n in (
        (eq, "等时域年度对照"),
        (energy, "购电量差分解"),
        (groups, "任务择时分组结果"),
        (thresholds, "分组阈值"),
    ):
        save(pd.DataFrame(x), n)
    save(pd.concat(bywindow), "任务择时逐窗收益与开局条件")
    originals = data[~data.arm.str.startswith("short") & (data.arm != "rule12")]
    milp = originals[originals.arm == "milp"]
    reference_policies = originals[originals.arm != "milp"]
    milp_differences = (milp.bill - milp.archived_bill).abs()
    if any(r["original_scenario"] != digest(load("train")["scenario"]) for r in regs.values()):
        raise ValueError("Local scenario differs from archived configuration")
    if not data.passed_supply.all():
        raise ValueError("Inspect per-window deficits before drawing manuscript conclusions")
    stats = dict(
        tolerance=TOL,
        n=len(data),
        originals=len(originals),
        slots=int(data.slots.sum()),
        original_slots=int(originals.slots.sum()),
        max_residual=float(data.residual_kw.max()),
        max_work_error=float(data.group_work_error.max()),
        total_unserved=float(data.unserved_kwh.sum()),
        max_window_unserved=float(data.unserved_kwh.max()),
        originals_matching=int(originals.matched_archive.eq(True).sum()),
        policies_matching=int(reference_policies.matched_archive.eq(True).sum()),
        milp_meter_differences=int(milp.matched_archive.eq(False).sum()),
        milp_bill_differences=int((milp_differences > 1e-8).sum()),
        max_milp_bill_diff=float(milp_differences.max()),
    )
    (out / "核验摘要.json").write_text(json.dumps(stats, indent=2) + "\n")
    with ZipFile(out / "原始窗口回执.zip", "w", compression=ZIP_DEFLATED) as archive:
        for y, reg in regs.items():
            files = [f"registration-{y}.json", *(f"{y}-{s:02}.json" for s in reg["starts"])]
            for name in files:
                archive.write(source / name, name)
    run = "v64_paper_audit_20261207"
    if not (ROOT / "runs" / run / "manifest.json").exists():
        write_run(
            run,
            config=regs,
            metrics=data.drop(columns=["end_kwh"]),
            report=stats,
            status="success",
            data_hash=digest({y: r["input_provenance"] for y, r in regs.items()}),
            scenario_hash=regs["2024"]["original_scenario"],
            dependency_lock_hash=sha(ROOT / "uv.lock"),
            seed=202646,
            command="python -m scripts.report_v64_paper_windows <window-directory>",
        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(generate(parser.parse_args().source))
