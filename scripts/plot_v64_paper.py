"""Matplotlib source for manuscript figures 2, 4, 5 and 6."""
import argparse
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, patches, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research/论文图表/V6.4"
WIDTH = 7.55
INK, BLUE, TEAL, RUST, SLATE = "#233744", "#205779", "#087B75", "#A24C26", "#596A77"
GRAY = "#D9E1E4"
ARMS = ("joint0", "joint_rule", "battery0")
LABELS = ("V6.4 联合调度", "强联合规则", "同种子只调电池")
COLORS = (BLUE, RUST, TEAL)
LINES = ("-", (0, (4, 2)), (0, (1.4, 1.6)))
STEPS = (0, 3072, 12288, 50112, 100032, 250176, 500160, 750144, 1000128)


def style():
    path = os.environ.get("IDC_CJK_FONT", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    font_manager.fontManager.addfont(path)
    mpl.rcParams.update({"font.family":font_manager.FontProperties(fname=path).get_name(),
                         "font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":SLATE, "axes.labelcolor":INK, "text.color":INK,
                         "xtick.color":INK, "ytick.color":INK, "xtick.labelsize":9,
                         "ytick.labelsize":9, "axes.linewidth":.65, "legend.frameon":False,
                         "xtick.major.size":3, "ytick.major.size":3, "axes.unicode_minus":False,
                         "mathtext.fontset":"stix", "svg.fonttype":"path", "pdf.fonttype":42,
                         "svg.hashsalt":"V64-PV60", "savefig.facecolor":"white"})


def save(fig, name, folder=OUT):
    for ext in ("svg", "pdf", "png"):
        path = folder / f"{name}.{ext}"
        fig.savefig(path, dpi=350)
        if ext == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY, lw=.55)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def fig2(series):
    fig, (a,b) = plt.subplots(1,2,figsize=(WIDTH,3.15))
    fig.subplots_adjust(left=.088,right=.984,bottom=.18,top=.84,wspace=.37)
    d=series["joint0"].iloc[:48]
    edges=np.arange(49)/2
    def extend(x):
        return np.r_[x, x.iloc[-1]]
    a.fill_between(edges,extend(d.site_kw),extend(np.maximum(d.site_kw,d.pv_kw)),step="post",
                   color="#C6E0D6",label="机房用电后的余量")
    a.stairs(d.pv_kw,edges,baseline=None,label="可用光伏",color=TEAL,lw=1.6)
    a.stairs(d.site_kw,edges,baseline=None,label="V6.4 机房负荷",color=SLATE,ls="--",lw=1.25)
    a.set(xlim=(0,24),ylim=(0,45),xticks=[0,6,12,18,24],xlabel="当地时间 / h",ylabel="交流侧功率 / kW")
    a.set_title("(a)  2 月 2 日站内光伏与负荷",fontsize=10)
    a.legend(fontsize=8,loc="upper left",labelspacing=.12,handlelength=1.6)
    soc=np.linspace(10,90,801)  # 100 kWh nominal capacity
    up=np.minimum(20,(90-soc)/(.5*.95)); down=-np.minimum(20,(soc-10)*.95/.5)
    d=series["joint0"]
    assert np.all(d.net_charge_kw.values<=np.minimum(20,(90-d.start_kwh)/(.5*.95))+2e-5)
    assert np.all(d.net_charge_kw.values>=-np.minimum(20,(d.start_kwh-10)*.95/.5)-2e-5)
    b.fill_between(soc,down,up,color="#EAF3F0")
    b.plot(soc,up,color=TEAL,lw=1.5,label="充电上界")
    b.plot(soc,down,color=RUST,ls="--",lw=1.5,label="放电下界")
    b.scatter(d.start_kwh,d.net_charge_kw,s=13,facecolor="none",edgecolor=BLUE,lw=.65,label="回放运行点",zorder=4)
    b.axhline(0,color=SLATE,lw=.5)
    b.set_title("(b)  储能功率边界与两日运行点",fontsize=10)
    b.set(xlim=(7,93),ylim=(-24,24),xticks=[10,30,50,70,90],xlabel="时段初荷电状态 / %",ylabel="净充电功率 / kW")
    b.legend(loc="center",fontsize=7.8,frameon=True,facecolor="white",edgecolor="none",framealpha=.85, labelspacing=.15)
    grid(a);grid(b);b.set_yticks([-20,-10,0,10,20])
    save(fig,"图2_光伏出力与储能调节边界")


def fig4():
    fig=plt.figure(figsize=(WIDTH,4.34))
    a=fig.add_axes([.015,.02,.97,.96],xlim=(0,1),ylim=(0,1)); a.axis("off")
    def box(x,y,w,h,title,note,fc):
        a.add_patch(patches.FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.006,rounding_size=0.012",
                                           facecolor=fc,edgecolor=SLATE,lw=.9))
        a.text(x,y+.023,title,ha="center",va="center",fontsize=11,color=INK)
        a.text(x,y-.036,note,ha="center",va="center",fontsize=8.6,color=SLATE)
    def link(x,y,X,Y):
        a.annotate("",(X,Y),(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.15,color=SLATE,shrinkA=0,shrinkB=0))
    box(.50,.875,.73,.14,"时段观测  "+r"$o_t$","已到达作业及截止时间、电池库存、可见电价与光伏预测","#F1F5F6")
    link(.50,.795,.50,.715)
    box(.50,.64,.43,.133,"公共算力请求  "+r"$m_t$","抽取 0、半档或满档","#E2F1EC")
    a.plot([.28,.17],[.64,.64],color=SLATE,lw=1.15);link(.17,.64,.17,.495)
    box(.17,.421,.305,.133,"条件电池指令  "+r"$b_t$","给定算力档位选择充放电指令","#E2F1EC")
    link(.5,.563,.5,.495)
    box(.50,.421,.303,.133,"预留与可行服务量","按截止期、优先级依次处理","#F7EEE3")
    link(.33,.42,.342,.42)
    link(.66,.42,.675,.42)
    box(.835,.421,.298,.133,"逐任务档位  "+r"$u_{i,t}$","在当前任务可行档位中抽样","#E2F1EC")
    a.plot([.835,.835,.50],[.346,.282,.282],color=SLATE,lw=1.15);link(.5,.28,.5,.238)
    box(.5,.159,.79,.142,"执行与状态更新","实供算力及机房功率 → 光伏利用、储能与购电结算 → 新队列与库存","#F1F5F6")
    save(fig,"图4_联合调度的单时段决策过程")


def stages():
    rows=[]
    for seed in range(3):
        for step in STEPS:
            file=ROOT/f"runs/v64_fresh_joint_s{seed}_1m/replay_{step}.json"
            packet=json.loads(file.read_text())
            assert {row["offset"] for row in packet["rows"]} == {0,36,78,115,165,202}
            assert all(r["matched"] for r in packet["rows"])
            totals=packet["summary"]["totals"]
            rows.append(dict(seed=seed,step=step,**{k:totals[k] for k in ("bill","carbon","high","due","missed")}))
    df=pd.DataFrame(rows)
    for k in ("bill","carbon","high"):
        df[k+"_pct"]=100*(1-df[k]/df.groupby("seed")[k].transform("first"))
    df.to_csv(OUT/"九阶段三种子.csv",index=False)
    return df


def fig5(df):
    fig,axes=plt.subplots(3,1,figsize=(WIDTH,4.4),sharex=True)
    fig.subplots_adjust(left=.105,right=.98,bottom=.15,top=.88,hspace=.40)
    for a,key,label in zip(axes,("bill","carbon","high"),("购电费降幅","购电碳排降幅","高价可调工作量降幅")):
        for seed,marker in enumerate(("o","s","^")):
            d=df[df.seed==seed]
            a.plot(np.arange(len(d)),d[key+"_pct"],color=COLORS[seed],ms=4.5,marker=marker,
                   markerfacecolor="none",ls=LINES[seed],lw=1.25,label=f"seed {seed}")
        grid(a);a.axhline(0,lw=.55,color=SLATE)
        a.set_ylabel("%",rotation=0,labelpad=7)
        a.set_title(f"({chr(97+list(axes).index(a))})  {label}",loc="left",fontsize=9,pad=1)
    axes[-1].set(xticks=np.arange(9),xticklabels=["0","0.31","1.23","5.01","10.00","25.02","50.02","75.01","100.01"],
                 xlabel="训练检查点 / 万步（按阶段等距排列）")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",bbox_to_anchor=(.59,1.008),fontsize=9)
    save(fig,"图5_三种子训练阶段表现")


def fig6(data, *, include_milp=False):
    arms = (*ARMS, "milp") if include_milp else ARMS
    labels = ("V6.4 联合调度", "强联合规则", "仅调电池", "滚动 MILP") if include_milp else LABELS
    colors = (*COLORS, "#795098") if include_milp else COLORS
    lines = (*LINES, (0, (6, 2, 1.3, 2))) if include_milp else LINES
    folder = OUT / "滚动优化对照" if include_milp else OUT

    fig=plt.figure(figsize=(WIDTH,8.75))
    gs=fig.add_gridspec(7,1,left=.145,right=.98,top=.95 if include_milp else .955,bottom=.092,
                        height_ratios=([.69,.92,1,1,.91,.87,2.04] if include_milp else [.70,.84,1,1,.91,.87,1.65]),hspace=.30)
    axes=[fig.add_subplot(gs[i]) for i in range(7)]
    ed=np.arange(97)*.5; d=data["joint0"]
    for i,a in enumerate(axes[:6]):
        grid(a);a.set_xlim(0,48)
        a.axvspan(12,12.5,color="#F6DC9F",alpha=.7)
        a.axvline(24,lw=.65,color=SLATE)
        a.text(-.157,.86,f"({chr(97+i)})",transform=a.transAxes,fontsize=9)
        a.set_xticks(np.arange(0,49,6))
        if i<5:a.tick_params(labelbottom=False)
    axes[0].stairs(d.price,ed,color="#5A5779",lw=1.15,baseline=None)
    if include_milp:
        axes[1].stairs(d.pv_kw, ed, fill=True, color="#E1EDE0", label="可用光伏")
        axes[1].stairs(d.site_kw, ed, color=colors[0], ls=lines[0], lw=1.15,
                      baseline=None, label="V6.4 机房")
        axes[1].stairs(data["milp"].site_kw, ed, color=colors[-1], ls=lines[-1], lw=1.15,
                      baseline=None, label="MILP 机房")
        axes[1].legend(fontsize=7.7, loc="upper left", ncol=3, columnspacing=.8, handlelength=1.6)
    else:
        axes[1].stairs(d.pv_kw,ed,color=TEAL,lw=1.3,baseline=None,label="可用光伏")
        axes[1].stairs(d.site_kw,ed,color=SLATE,ls="--",lw=1.1,baseline=None,label="V6.4 机房负荷")
        axes[1].legend(fontsize=8,loc="upper left",ncol=1,handlelength=1.4)
    for i in ((1, 2, 0, 3) if include_milp else (1, 2, 0)):
        d=data[arms[i]]
        for a,field in [(axes[2],"work"),(axes[3],"net_charge_kw"),(axes[5],"grid_kw")]:
            a.stairs(d[field],ed,color=colors[i],ls=lines[i],lw=1.15,baseline=None)
        axes[4].plot(ed,np.r_[d.start_kwh.iloc[0],d.end_kwh],color=colors[i],ls=lines[i],lw=1.2)
    for a,label in zip(axes,["电价\nSGD/kWh","功率\nkW","可调工作量\n单位/时段","净充电功率\nkW","荷电状态\n%","购电功率\nkW"]):
        a.set_ylabel(label,fontsize=9)
    axes[3].axhline(0,color=SLATE,lw=.6)
    axes[5].axhline(18,color=SLATE,lw=.8,ls=":")
    axes[5].set_xticklabels(["02-02\n00:00","06:00","12:00","18:00","02-03\n00:00","06:00","12:00","18:00","02-04\n00:00"],fontsize=8)
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=1.5,label=n) for c,ls,n in zip(colors,lines,labels)],
               ncol=len(arms),fontsize=9,loc="upper center",bbox_to_anchor=(.55 if include_milp else .56,1))
    a=axes[-1]
    pos=a.get_position(); a.set_position([pos.x0,pos.y0,pos.width,pos.height*(.76 if include_milp else .64)])
    a.set_title("(g)  2 月 2 日 12:00 的站内功率平衡",fontsize=10,loc="left",pad=4)
    for i,arm in enumerate(arms):
        r=data[arm].iloc[24];y=len(arms)-1-i
        for yy,values,cols in [(y+.175,(r.pv_kw-r.spill_kw,r.grid_kw,r.discharge_kw),(TEAL,"#95A4B1",RUST)),
                               (y-.175,(r.site_kw,r.charge_kw),(BLUE,"#DBAA53"))]:
            left=0
            for value,color in zip(values,cols):
                a.barh(yy,value,left=left,color=color,height=.29);left+=value
    a.set(yticks=list(reversed(range(len(arms)))),yticklabels=labels,xlabel="交流侧功率 / kW",ylim=(-.55,len(arms)-.45))
    legend = [(TEAL,"光伏利用"),("#95A4B1","购电"),(BLUE,"机房用电"),("#DBAA53","充电")]
    if any(data[arm].iloc[24].discharge_kw > 1e-7 for arm in arms):
        legend.insert(2,(RUST,"放电"))
    fig.legend(handles=[patches.Patch(color=c,label=l) for c,l in legend],
             ncol=len(legend),fontsize=8,loc="lower center",bbox_to_anchor=(.55,.007),columnspacing=1.3)
    save(fig,"图6_四种策略两日调度时序" if include_milp else "图6_典型两日联合调度时序", folder)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-stages", action="store_true", help="rebuild stage CSV from frozen replays")
    parser.add_argument("--comparison-figure", action="store_true", help="draw the four-policy figure from the verified comparison ledger")
    args=parser.parse_args()
    style()
    if args.comparison_figure:
        ledger = pd.read_csv(OUT / "滚动优化对照/六日逐槽电表.csv")
        traces = {}
        for arm in (*ARMS, "milp"):
            block = ledger[ledger.arm == arm].reset_index(drop=True)
            expected = pd.date_range("2025-02-02", periods=288, freq="30min", tz="Asia/Singapore")
            if len(block) != len(expected) or not np.array_equal(pd.to_datetime(block.time), expected):
                raise ValueError(f"Wrong replay calendar for {arm}")
            traces[arm] = block.iloc[:96]
        fig6(traces, include_milp=True)
        raise SystemExit(0)
    frame=pd.read_csv(OUT/"六日逐槽电表.csv")
    data={arm:frame[frame.arm==arm].iloc[:96].reset_index(drop=True) for arm in ARMS}
    training = stages() if args.refresh_stages else pd.read_csv(OUT/"九阶段三种子.csv")
    fig2(data);fig4();fig5(training);fig6(data)
