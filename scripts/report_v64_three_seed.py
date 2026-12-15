"""Verify trajectory anchors and summarize the three frozen comparisons by paired date."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research/2026-12-05-v64-three-seed"
PANELS = {2024: "v64_test_frozen_s01_20261204", 2025: "v64_test_blind_2025_s01"}
GROUP = {"rule": "强联合规则", "battery": "同种子仅调电池", "zero": "同种子零步"}
METERS = ("bill", "wear_bill", "spill", "carbon", "grid", "high", "low")


def read(path):
    return json.loads(path.read_text())


def by_arm(rows):
    return {row["arm"]: row for row in rows}


def comparisons(year, original):
    old = ROOT / "runs" / original
    new = ROOT / "runs" / f"v64_three_seed_{year}_20261205"
    if read(old / "registration.json")["input_provenance"] != read(new / "registration.json")["input_provenance"]:
        raise ValueError(f"{year}: per-day provenance differs")
    for key in ("data_hash", "scenario_hash", "dependency_lock_hash", "seed"):
        if read(old / "manifest.json")[key] != read(new / "manifest.json")[key]:
            raise ValueError(f"{year}: {key} differs")
    for folder in (old, new):
        rep = read(folder / "report.json")
        if rep["failures"] or rep["expected"] != rep["completed"]:
            raise ValueError(f"Incomplete run {folder.name}")
    starts = read(new / "registration.json")["start_days"]
    result = []
    for start in starts:
        filename = f"window_{start:02}.json"
        archived, replayed = (read(folder / filename) for folder in (old, new))
        a, b = by_arm(archived["records"]), by_arm(replayed["records"])
        if len(b) != 8 or len(a) != 6:
            raise ValueError(f"{year}, {start}: an arm is missing")
        for arm in ("joint0", "joint1", "joint_rule"):
            if a[arm] != b[arm]:
                raise ValueError(f"{year}, {start}, {arm}: archived meter or opening changed")
        records = a | b
        pairs = {(p["seed"], p["reference"]): p for p in archived["pairs"]}
        for p in replayed["pairs"]:
            key = (p["seed"], p["reference"])
            # The 2024 archive predates the additional mismatch-detail field.
            if key in pairs:
                comparison = p.copy()
                if "mismatch" not in pairs[key]:
                    comparison.pop("mismatch")
                if comparison != pairs[key]:
                    raise ValueError(f"{year}, {start}: old paired receipt changed")
            pairs[key] = p
        for seed in (0, 1, 2):
            candidate = records[f"joint{seed}"]
            for group, ref in (("rule", "joint_rule"), ("battery", f"battery{seed}"),
                               ("zero", f"zero{seed}")):
                base = records[ref]
                receipt = pairs[seed, ref]
                if base["queue_sha"] != candidate["queue_sha"] or base["date"] != candidate["date"]:
                    raise ValueError("Different initial conditions")
                row = dict(year=year, date=base["date"], seed=seed, comparison=group,
                           reference=ref, candidate=f"joint{seed}", matched=receipt["matched"],
                           mismatch=json.dumps(receipt.get("mismatch", {}), sort_keys=True),
                           opening_sha=base["queue_sha"], reference_due=base["due"],
                           candidate_due=candidate["due"], reference_missed=base["missed"],
                           candidate_missed=candidate["missed"])
                for key in METERS:
                    row["reference_" + key] = base[key]
                    row["candidate_" + key] = candidate[key]
                    row["saved_" + key] = base[key] - candidate[key]
                result.append(row)
    return result


def describe(group):
    matched = group[group.matched].sort_values("date")
    n = len(matched)
    summary = dict(total=len(group), matched=n, bill_wins=int((matched.saved_bill > 0).sum()),
                   wear_bill_wins=int((matched.saved_wear_bill > 0).sum()),
                   two_way_shift=int(((matched.saved_high > 0) & (matched.saved_low < 0)).sum()),
                   reference_due=int(group.reference_due.sum()),
                   candidate_due=int(group.candidate_due.sum()),
                   reference_missed=int(group.reference_missed.sum()),
                   candidate_missed=int(group.candidate_missed.sum()))
    if not n:
        raise ValueError("No matched dates for interval estimate")
    ix = np.random.default_rng(20261205).integers(n, size=(20000, n))
    for k in METERS:
        ref = matched["reference_" + k].to_numpy()
        saved = matched["saved_" + k].to_numpy()
        boot = 100 * saved[ix].sum(axis=1) / ref[ix].sum(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        summary.update({f"{k}_saved": saved.sum(), f"{k}_pct": 100 * saved.sum() / ref.sum(),
                        f"{k}_lo": lo, f"{k}_hi": hi})
    return summary


def main():
    rows = pd.DataFrame([r for year, old in PANELS.items() for r in comparisons(year, old)])
    stats = []
    for (year, kind, seed), panel in rows.groupby(["year", "comparison", "seed"], sort=False):
        stats.append(dict(year=year, comparison=kind, seed=seed, **describe(panel)))
    OUT.mkdir(exist_ok=True)
    rows.to_csv(OUT / "逐窗配对.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stats).to_csv(OUT / "分年分种子统计.csv", index=False, encoding="utf-8-sig")
    lines = ["# V6.4 三种子冻结评测", "",
             "各种子均取 1,000,128 步终局。2024 年为 15 个测试窗，该季度曾用于历史模型确认。"
             "2025 年为原跨年盲测登记的 9 个窗口；本次沿用已公布的日期补测 seed2 与零步。"
             "两个年份分别汇总，每个窗口含四天自主调度、两天共同结算。", ""]
    for year, calendar in rows.groupby("year"):
        candidate = calendar[(calendar["seed"] == 2) & (calendar["comparison"] == "zero")]
        misses = int(calendar[["reference_missed", "candidate_missed"]].to_numpy().max())
        lines.append(f"- {year} 年覆盖 {calendar.date.nunique()} 个六日窗，各控制器对同一批作业分别回放。"
                     f"seed2 终局累计到期 {int(candidate.candidate_due.sum()):,} 项，"
                     f"所有参与对照的策略单窗最多逾期 {misses} 项。")
    lines.append("")
    for kind, label in GROUP.items():
        lines.extend([f"## 终局联合策略相对{label}", "",
                      "购电费及含磨损运行费按同交付窗口的合计金额计算相对降幅。方括号内为百分比的 95% 配对区间。"
                      "弃光和购电碳排用同一批窗口的累计差，正值表示减少。", "",
                      "| 年份 | seed | 同交付/全部 | 购电节费窗 | 购电费降幅 % [区间] | 含磨损费用降幅 % [区间] | 少弃光 kWh | 购电减排 kg |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in sorted((s for s in stats if s["comparison"] == kind),
                        key=lambda s: (s["year"], s["seed"])):
            def interval(k):
                return f"{r[k+'_pct']:.2f} [{r[k+'_lo']:.2f}, {r[k+'_hi']:.2f}]"
            lines.append(f"| {r['year']} | {r['seed']} | {r['matched']}/{r['total']} | "
                         f"{r['bill_wins']}/{r['matched']} | {interval('bill')} | {interval('wear_bill')} | "
                         f"{r['spill_saved']:.2f} | {r['carbon_saved']:.2f} |")
        lines.append("")
    lines.extend(["## 开放任务择时对执行时段及实际购电的影响", "",
                  "相对于同种子只调电池组，工作量只计可调任务。两个价格组分别为每日最低和最高的 12 个半小时。"
                  "表中正数分别表示低价多做、高价少做、购电量下降和节费；时段变化按工作单位计。", "",
                  "| 年份 | seed | 同窗低多高少/匹配窗 | 低价多做 | 高价少做 | 少购电 kWh | 节省购电费 SGD | 节省含磨损费用 SGD |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in stats:
        if r["comparison"] == "battery":
            lines.append(f"| {r['year']} | {r['seed']} | {r['two_way_shift']}/{r['matched']} | "
                         f"{-r['low_saved']:.2f} | {r['high_saved']:.2f} | {r['grid_saved']:.2f} | "
                         f"{r['bill_saved']:.2f} | {r['wear_bill_saved']:.2f} |")
    lines.extend(["", "## 评价口径与复核", "",
                  "- 每窗初始队列、执行噪声与输入相同。第 4 天和第 6 天末电量分别核验为 50 kWh。"
                  "按原登记要求核对逐任务交付、期末待办和零逾期。所有未匹配窗的原始电表与差异原因保存在逐窗表。",
                  "- 只调电池组沿用同种子终局电池策略，以最早截止优先、满算力和最高合法任务档执行。"
                  "开放任务调度的增量包含电池随负荷变化的闭环响应。零步组则与终局共用最终修订的执行器，"
                  "反映算力、逐任务和电池三个策略头联合训练的整体增量。seed0 训练至 29,184 步后启用截止预约修复，seed1、seed2 全程使用。",
                  "- 每年每个种子在严格配对窗内，将六日窗整体有放回重抽 20,000 次，重算总节省额除以基准总费用的比率，"
                  "取 2.5% 和 97.5% 分位数。区间反映该种子对日期抽样的敏感性，相邻日期可能相关；三个种子共用测试日，不作为三倍独立样本。",
                  "- 复算 seed0/1 终局、联合规则时，逐窗核对原始队列哈希、全部电表及既有规则配对记录。"
                  "逐项一致后合并原有只调电池对照。冻结评测不更新策略。", "",
                  "[逐窗交付、全部电表及未匹配原因](逐窗配对.csv) · [配对区间、节费与移峰窗口数](分年分种子统计.csv)", ""])
    (OUT / "三组对照.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
