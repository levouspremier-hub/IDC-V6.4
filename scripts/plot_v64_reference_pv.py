"""Draw the scenario-only PV and battery characteristics used in section 1.3."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.plot_v64_paper import RUST, SLATE, TEAL, WIDTH, grid, plt, save, style

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/论文图表/V6.4/滚动优化对照/六日逐槽电表.csv"
OUT = ROOT / "docs/research/2026-12-05-v64-review"
NAME = "图2_固定工况光伏余量与储能功率边界"


def main():
    data = pd.read_csv(DATA)
    day = data.loc[data.time.str.startswith("2025-02-02")]
    pv_by_arm = day.pivot(index="time", columns="arm", values="pv_kw")
    assert pv_by_arm.shape == (48, 4) and (pv_by_arm.nunique(axis=1) == 1).all()
    pv = pv_by_arm.iloc[:, 0].to_numpy()
    demand = 24.51  # Fixed reference in Fig. 1, thermal condition 30 °C.
    print(f"PV {pv.sum() / 2:.4f} kWh; reference surplus {np.maximum(pv - demand, 0).sum() / 2:.4f} kWh")
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.15))
    fig.subplots_adjust(left=.082, right=.985, bottom=.19, top=.87, wspace=.36)
    edges = np.arange(49) / 2
    a.fill_between(edges, demand, np.maximum(demand, np.r_[pv, pv[-1]]),
                   step="post", color="#B5D8C9", label="固定负荷下的光伏余量")
    a.stairs(pv, edges, baseline=None, label="可用光伏", color=TEAL, lw=1.65)
    a.axhline(demand, color=SLATE, ls="--", lw=1.25, label="参考负荷 24.51 kW")
    a.set(xlim=(0, 24), ylim=(0, 49), xticks=[0, 6, 12, 18, 24],
          xlabel="当地时间 / h", ylabel="交流侧功率 / kW")
    a.set_title("(a)  固定机房负荷下的光伏余量", fontsize=10)
    a.legend(fontsize=7.8, loc="upper left", labelspacing=.14, handlelength=1.65)
    soc = np.linspace(10, 90, 801)
    up = np.minimum(20, (90 - soc) / (.5 * .95))
    down = -np.minimum(20, (soc - 10) * .95 / .5)
    b.fill_between(soc, down, up, color="#E6F1ED")
    b.plot(soc, up, color=TEAL, lw=1.6, label="充电上界")
    b.plot(soc, down, color=RUST, ls="--", lw=1.6, label="放电下界")
    b.axhline(0, color=SLATE, lw=.55)
    for x, y, label, offset in [(10 + 10 / .95, -20, "20.53%", (6, 5)),
                                (90 - 10 * .95, 20, "80.50%", (-32, -13))]:
        b.plot(x, y, "o", color=SLATE, ms=3)
        b.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                   fontsize=8, color=SLATE)
    b.set(xlim=(7, 93), ylim=(-24, 24), xticks=[10, 30, 50, 70, 90],
          xlabel="时段初荷电状态 / %", ylabel="净充电功率 / kW")
    b.set_title("(b)  半小时内可行的电池功率", fontsize=10)
    b.legend(loc="lower center", bbox_to_anchor=(.52, .19), fontsize=8, ncol=2,
             columnspacing=1.0, handlelength=1.6)
    for ax in (a, b):
        grid(ax)
    b.set_yticks([-20, -10, 0, 10, 20])
    save(fig, NAME, folder=OUT)


if __name__ == "__main__":
    main()
