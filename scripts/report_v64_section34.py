"""Produce the manuscript's paired ablation table, forecast curves and date-level audit data."""

import json

import numpy as np
import pandas as pd

from scripts.evaluate_v64_section34 import DES, ROOT, scenarios
from scripts.plot_v64_paper import BLUE, RUST, SLATE, WIDTH, grid, plt, save, style

OUT = ROOT / "docs/research/2026-12-05-v64-section34"
METRICS = ("bill", "wear_bill", "spill", "carbon", "missed")


def gather():
    meters, pairs, error = [], [], []
    for phase in ("forecast", "ablation"):
        for year, windows in ((2024, 15), (2025, 9)):
            folder = ROOT / "runs" / f"v64_section34_{phase}_{year}"
            spec = json.loads((folder / "registration.json").read_text())
            if (
                json.loads((folder / "manifest.json").read_text())["status"] != "success"
                or spec["design"] != DES
            ):
                raise ValueError(f"Not a completed registered run: {folder}")
            for i in range(windows):
                start = 1 + 6 * i
                for level, rep in scenarios(phase):
                    packet = json.loads((folder / f"{start:02}_{level}_{rep}.json").read_text())
                    key = dict(year=year, start=start, level=level, repeat=rep)
                    if any(packet[k] != v for k, v in key.items()) or {
                        r["arm"] for r in packet["records"]
                    } != set(spec["arms"]):
                        raise ValueError("Missing or mismatched trajectory")
                    if any(
                        abs(e - 50) > 1e-6 for r in packet["records"] for e in r["terminal_kwh"]
                    ):
                        raise ValueError("Terminal inventory mismatch")
                    expected_pairs = 3 if phase == "ablation" else 6
                    if len(packet["pairs"]) != expected_pairs:
                        raise ValueError("Missing delivery comparison")
                    meters.extend({**r, **key} for r in packet["records"])
                    pairs.extend({**p, **key} for p in packet["pairs"])
                    error.append({**key, **packet["forecast_errors"]})
    return pd.DataFrame(meters), pd.DataFrame(pairs), pd.DataFrame(error)


def estimates(candidate, reference, boot):
    """Positive percentages indicate savings. Dates are the sampling unit."""
    a, b = np.asarray(candidate), np.asarray(reference)
    savings = 100 * (b.sum() - a.sum()) / b.sum()
    rb = b[boot].sum(axis=1)
    lo, hi = np.percentile(100 * (rb - a[boot].sum(axis=1)) / rb, [2.5, 97.5])
    return savings, lo, hi


def summarize(rows, paired, errors):
    curves, table, margins = [], [], []
    for year, annual in rows.groupby("year"):
        n = annual.start.nunique()
        boot = np.random.default_rng(3426 + year).integers(0, n, (20000, n))
        a = annual[annual.level == "ablation"].sort_values("start")
        for s in DES["seeds"]:
            left = a[a.arm == f"joint{s}"]
            right = a[a.arm == f"abl{s}"]
            registered = len(left)
            match = paired[
                (paired.year == year) & (paired.level == "ablation") & (paired.seed == s)
            ].matched
            for arm, label in [(left, "完整"), (right, "去弃光折价")]:
                table.append(
                    dict(
                        year=year,
                        seed=s,
                        method=label,
                        n=registered,
                        matched=int(match.sum()),
                        **{
                            k: float(arm[k].sum() if k == "missed" else arm[k].mean())
                            for k in METRICS
                        },
                    )
                )
            for metric in METRICS:
                delta = right[metric].to_numpy() - left[metric].to_numpy()
                ci = np.percentile(delta[boot].mean(axis=1), [2.5, 97.5])
                margins.append(
                    dict(
                        year=year,
                        seed=s,
                        metric=metric,
                        reference_minus_full_mean=delta.mean(),
                        lo=ci[0],
                        hi=ci[1],
                        n=n,
                        matched=int(match.sum()),
                    )
                )
        for level, g in annual[annual.level != "ablation"].groupby("level"):
            err = errors[(errors.year == year) & (errors.level == level)].sum(numeric_only=True)
            by_date = g.groupby(["arm", "start"])[list(METRICS)].mean()
            for ref in ["joint_rule", "milp"]:
                for seed in DES["seeds"]:
                    candidate = by_date.loc[f"joint{seed}"]
                    reference = by_date.loc[ref]
                    pct, lo, hi = estimates(candidate.bill, reference.bill, boot)
                    p = paired[
                        (paired.year == year)
                        & (paired.level == level)
                        & (paired.reference == ref)
                        & (paired.seed == seed)
                    ]
                    curves.append(
                        dict(
                            year=year,
                            level=level,
                            seed=seed,
                            reference=ref,
                            windows=n,
                            draws=g.repeat.nunique(),
                            strict=int(p.matched.sum()),
                            pairs=len(p),
                            bill_saved_pct=pct,
                            lo=lo,
                            hi=hi,
                            pv_nmae=100 * err.pv_abs_kw / err.slots / 60,
                            daylight_nmae=100 * err.daylight_abs_kw / err.light_slots / 60,
                            price_nmae=100 * err.price_abs / err.slots / 0.188,
                            spill_difference_kwh=(reference.spill - candidate.spill).mean(),
                            carbon_difference_kg=(reference.carbon - candidate.carbon).mean(),
                            missed=int(g[g.arm == f"joint{seed}"].missed.sum()),
                            ref_missed=int(g[g.arm == ref].missed.sum()),
                        )
                    )
    return pd.DataFrame(table), pd.DataFrame(margins), pd.DataFrame(curves)


def figure(curves, target=OUT):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15))
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.21, top=0.84, wspace=0.35)
    for ax, x, conditions, title in zip(
        axes,
        ["pv_nmae", "price_nmae"],
        [["base", "pv05", "pv15", "pv30"], ["base", "price10", "price25"]],
        ["(a)  光伏预测误差", "(b)  电价预测误差"],
        strict=True,
    ):
        for year, color, mark in [(2024, BLUE, "o"), (2025, RUST, "s")]:
            selected = curves[(curves.reference == "joint_rule") & (curves.year == year)]
            part = (
                selected.groupby("level")
                .agg(
                    x=(x, "first"),
                    y=("bill_saved_pct", "mean"),
                    low=("bill_saved_pct", "min"),
                    high=("bill_saved_pct", "max"),
                )
                .loc[conditions]
            )
            ax.plot(part.x, part.y, color=color, marker=mark, ms=4, label=f"{year} 年")
            ax.fill_between(
                part.x.to_numpy(),
                part.low.to_numpy(),
                part.high.to_numpy(),
                alpha=0.18,
                color=color,
            )
        ax.axhline(0, ls="--", lw=0.8, color=SLATE)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("实际归一化平均绝对误差 / %")
        ax.set_ylabel("相对联合规则节费率 / %")
        ax.legend(fontsize=8)
        grid(ax)
    save(fig, "图7_预测误差与联合调度节费率", folder=target)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, paired, errors = gather()
    table, delta, curves = summarize(rows, paired, errors)
    for name, d in [
        ("表3_完整与消融", table),
        ("消融逐种子配对差", delta),
        ("预测误差与收益", curves),
        ("逐窗电表", rows),
        ("交付核对", paired),
        ("逐窗预测误差", errors),
    ]:
        d.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    figure(curves)
    print(f"{len(rows)} trajectories, {len(paired)} delivery comparisons")


if __name__ == "__main__":
    main()
