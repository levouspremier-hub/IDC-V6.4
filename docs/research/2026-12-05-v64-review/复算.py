"""Run from either the manuscript repository or the extracted companion archive."""
import csv
from math import fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    meters = records(RESEARCH / "论文图表/V6.4/滚动优化对照/六日逐槽电表.csv")
    day = [r for r in meters if r["time"].startswith("2025-02-02")]
    arms = sorted({r["arm"] for r in day})
    assert len(arms) == 4
    series = {arm: {r["time"]: float(r["pv_kw"]) for r in day if r["arm"] == arm} for arm in arms}
    assert all(len(v) == 48 and v == series["joint0"] for v in series.values())
    pv = series["joint0"].values()
    print(f"图 2  光伏 {fsum(pv)/2:.2f} kWh，固定负荷下余量 {fsum(max(p-24.51,0) for p in pv)/2:.2f} kWh")
    learned = [r for r in day if r["arm"] == "joint0"]
    flow = {k: fsum(float(r[k]) for r in learned)/2 for k in ("pv_kw","direct_kw","solar_charge_kw","spill_kw")}
    assert abs(flow["pv_kw"]-flow["direct_kw"]-flow["solar_charge_kw"]-flow["spill_kw"]) < 1e-7
    print("3.3 首日直供、余光充电、弃光、余光充电折合入库 (kWh)",
          *(f"{v:.2f}" for v in [flow["direct_kw"],flow["solar_charge_kw"],flow["spill_kw"],.95*flow["solar_charge_kw"]]))
    batches = records(HERE / "逐批训练计时.csv")
    published = records(HERE / "训练计时汇总.csv")
    for target in published:
        rows = [r for r in batches if r["seed"] == target["seed"]]
        steps = [int(r["steps"]) for r in rows]
        assert len(steps) == int(target["batches"]) == 653 and steps == sorted(set(steps))
        assert steps[-1] == int(target["steps"]) == 1000128
        seconds = fsum(float(r["seconds"]) for r in rows)
        result = (f"{seconds/3600:.2f}", f"{1000*seconds/steps[-1]:.2f}")
        assert result == (target["hours"], target["ms_per_step"])
        print(f"表 A3  种子 {target['seed']}，{result[0]} h，{result[1]} ms/主步")
    for row in records(RESEARCH / "2026-12-05-v64-joint-milp/决策耗时.csv"):
        assert int(row["n"]) == (2880 if row["year"] == "2024" else 1728)
        print(f"{row['year']} {row['arm']}  {float(row['median']):.2f} / {float(row['p95']):.2f} ms")


if __name__ == "__main__":
    main()
