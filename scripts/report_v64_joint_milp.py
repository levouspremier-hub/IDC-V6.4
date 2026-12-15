"""Rebuild full-calendar and strictly paired comparisons from the published window receipts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_grid_pv_training import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research/2026-12-05-v64-joint-milp"
OLD = ROOT / "docs/research/2026-12-05-v64-three-seed/逐窗配对.csv"
ARCHIVE = OUT / "滚动优化回放凭据.json.gz"
KEYS = ("bill", "wear_bill", "objective", "grid", "spill", "carbon", "high", "low")
NAMES = dict(rule="强联合规则", milp="联合滚动 MILP", battery="仅调电池", zero="零步策略")


def pack(runs):
    data = {}
    for year in (2024, 2025):
        directory = runs / f"v64_joint_milp_{year}_dec05a"

        def read(name, folder=directory):
            return json.loads((folder / name).read_text())

        registration = read("registration.json")
        if registration["solver_source"] != sha(
            ROOT / "evaluation/joint_rolling_milp.py"
        ) or registration["runner_source"] != sha(ROOT / "scripts/evaluate_v64_joint_milp.py"):
            raise ValueError("Frozen code differs from evaluated code")
        data[year] = dict(
            manifest=read("manifest.json"),
            registration=registration,
            report=read("report.json"),
            windows=[read(f"window_{start:02}.json") for start in registration["start_days"]],
        )
    ARCHIVE.write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


def inputs():
    original = pd.read_csv(OLD)
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    rows, time_rows, solver = [], [], []
    for year in (2024, 2025):
        panel = data[str(year)]
        expected = 15 if year == 2024 else 9
        if len(panel["windows"]) != expected or panel["report"]["expected"] != expected * 4:
            raise ValueError("Incomplete calendar")
        if panel["report"]["failures"] or panel["report"]["completed"] != expected * 4:
            raise ValueError("Trajectory failure: inspect all attempted windows before reporting")
        for win in panel["windows"]:
            meters = {r["arm"]: r for r in win["records"]}
            if (
                len(meters) != 4
                or len(win["pairs"]) != 3
                or len({a["queue_sha"] for a in meters.values()}) != 1
            ):
                raise ValueError("Incomplete paired replay")
            for name, times in win["decision_ms"].items():
                if len(times) != 192 or not np.isfinite(times).all() or min(times) <= 0:
                    raise ValueError("Timing ledger failed")
                time_rows.extend((year, name, t) for t in times)
            for status, count in win["status"]:
                solver.append(dict(year=year, date=win["date"], status=status, count=count))
            if sum(n for _, n in win["status"]) != 192:
                raise ValueError("Missing half-hour solve")
            for comp in win["pairs"]:
                seed = comp["seed"]
                a, b = meters["milp"], meters[f"joint{seed}"]
                for m in (a, b):
                    if max(abs(x - 50) for x in m["terminal_kwh"]) > 1e-6:
                        raise ValueError("Unequal terminal inventory")
                anchor = original[
                    (original.date == win["date"])
                    & (original.seed == seed)
                    & (original.comparison == "rule")
                ].iloc[0]
                if (
                    anchor.opening_sha != b["queue_sha"]
                    or abs(anchor.candidate_bill - b["bill"]) > 1e-9
                ):
                    raise ValueError("Archived candidate differs from original comparison")
                row = dict(
                    year=year,
                    date=win["date"],
                    seed=seed,
                    comparison="milp",
                    reference="milp",
                    candidate=f"joint{seed}",
                    opening_sha=a["queue_sha"],
                    matched=comp["matched"],
                    mismatch=json.dumps(comp.get("mismatch", {}), sort_keys=True),
                    reference_due=a["due"],
                    candidate_due=b["due"],
                    reference_missed=a["missed"],
                    candidate_missed=b["missed"],
                )
                for k in KEYS:
                    if k != "objective":
                        row.update(
                            {
                                f"reference_{k}": a[k],
                                f"candidate_{k}": b[k],
                                f"saved_{k}": a[k] - b[k],
                            }
                        )
                rows.append(row)
    joined = pd.concat([original, pd.DataFrame(rows)], ignore_index=True)
    for prefix in ("reference", "candidate", "saved"):
        joined[prefix + "_objective"] = (
            joined[prefix + "_wear_bill"] + 0.188 * joined[prefix + "_spill"]
        )
    if len(joined) != 288 or joined.duplicated(["date", "seed", "comparison"]).any():
        raise ValueError("Unexpected number of dates or duplications")
    time = pd.DataFrame(time_rows, columns=["year", "arm", "ms"])
    clock = (
        time.groupby(["year", "arm"])
        .ms.agg(n="count", mean="mean", median="median", p95=lambda x: x.quantile(0.95), max="max")
        .reset_index()
    )
    return joined, clock, pd.DataFrame(solver)


def summary(group):
    group = group.sort_values("date")
    n = len(group)
    stats = dict(
        n=n,
        bill_wins=int((group.saved_bill > 0).sum()),
        ties=int((group.saved_bill == 0).sum()),
        bill_losses=int((group.saved_bill < 0).sum()),
        strict=int(group.matched.sum()),
        reference_due=int(group.reference_due.sum()),
        candidate_due=int(group.candidate_due.sum()),
        reference_missed=int(group.reference_missed.sum()),
        candidate_missed=int(group.candidate_missed.sum()),
    )
    if not n:
        return stats
    ix = np.random.default_rng(20261205).integers(n, size=(20000, n))
    for k in KEYS:
        a, diff = group["reference_" + k].to_numpy(), group["saved_" + k].to_numpy()
        lo, hi = np.percentile(100 * diff[ix].sum(axis=1) / a[ix].sum(axis=1), [2.5, 97.5])
        stats.update(
            {
                k + "_pct": 100 * diff.sum() / a.sum(),
                k + "_saved": diff.sum(),
                k + "_lo": lo,
                k + "_hi": hi,
            }
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-runs", type=Path)
    args = parser.parse_args()
    if args.pack_runs:
        pack(args.pack_runs)
    rows, timing, status = inputs()
    rows = rows.sort_values(["year", "date", "seed", "comparison"])
    stats = []
    for (y, kind, s), group in rows.groupby(["year", "comparison", "seed"]):
        for scope, g in (("all", group), ("strict", group[group.matched])):
            stats.append(
                dict(
                    year=y,
                    comparison=kind,
                    seed=s,
                    scope=scope,
                    registered=len(group),
                    **summary(g),
                )
            )
    stats = pd.DataFrame(stats)
    for df, path in [(rows, "逐窗结果.csv"), (stats, "分年汇总.csv"), (timing, "决策耗时.csv")]:
        df.to_csv(OUT / path, index=False, encoding="utf-8-sig")
    lines = [
        "# V6.4 与联合滚动优化的同日期比较",
        "",
        "正值表示 V6.4 较对照节省，负值表示对照费用较低。"
        "每个种子单独计算，每年以六日窗口为单位比较。括号为 95% 配对日期重抽区间。",
        "",
        "| 年份 | 种子 | 口径 | 窗数 | V6.4 节费窗 | 购电费降幅 / % |"
        " 含磨损费用降幅 / % | 经济目标降幅 / % | 少弃光 / kWh | 购电减排 / kg |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stats[stats.comparison == "milp"].itertuples():
        scope = "全部" if r.scope == "all" else "严格配对"
        lines.append(
            f"| {r.year} | {r.seed} | {scope} | {r.n}/{r.registered} | {r.bill_wins}/{r.n} | "
            f"{r.bill_pct:.2f} [{r.bill_lo:.2f}, {r.bill_hi:.2f}] | {r.wear_bill_pct:.2f} | "
            f"{r.objective_pct:.2f} | {r.spill_saved:.2f} | {r.carbon_saved:.2f} |"
        )
    lines += [
        "",
        "## 窗口筛选与求解状态",
        "",
        "| 年份 | 对照 | 种子 | 严格/登记 | 全窗购电费降幅 / % |"
        " 严格配对降幅 / % | 双方逾期数（对照／V6.4） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (year, kind, s), g in stats.groupby(["year", "comparison", "seed"]):
        a, b = [g[g.scope == key].iloc[0] for key in ("all", "strict")]
        lines.append(
            f"| {year} | {NAMES[kind]} | {s} | {b.n}/{a.n} | {a.bill_pct:.2f} | {b.bill_pct:.2f} | "
            f"{a.reference_missed}/{a.candidate_missed} |"
        )
    for year, group in status.groupby("year"):
        lines.append(
            f"\n{year} 年求解状态及次数（状态 0 表示在设定容差内完成）为 "
            f"{group.groupby('status')['count'].sum().to_dict()}。"
        )
    if rows[["reference_missed", "candidate_missed"]].to_numpy().max() == 0:
        lines.append(
            "\n所有登记比较双方的逾期任务数均为零。按每项逾期统一加收任意非负金额，结算费用和胜负均保持表中数值。"
        )
    lines += [
        "",
        "## 在线决策时间",
        "",
        "| 年份 | 策略 | 决策数 | 中位数 / ms | P95 / ms |",
        "|---|---|---:|---:|---:|",
    ]
    for r in timing.itertuples():
        lines.append(f"| {r.year} | {r.arm} | {r.n} | {r.median:.2f} | {r.p95:.2f} |")
    lines += [
        "",
        "可用 python -m scripts.report_v64_joint_milp 从随附的回放凭据重建三张数据表。"
        "登记配置、原始毫秒计时、状态和每窗两次库存检查点均在压缩凭据中。"
        "对照组的共同物理、电价和负荷假设详见[实验设计](实验设计.md)。",
        "",
    ]
    (OUT / "对照结果.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
