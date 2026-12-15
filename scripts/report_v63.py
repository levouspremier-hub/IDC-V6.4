"""Same-calendar V6.3 learning curve, native R6 and final V6.2 seed2 bills."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evaluation.solar_accounting import readings
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_r62_task_share import final_models
from scripts.direct_service_windows import NOISE, paired, rollout, setup
from scripts.ranked_experiment import atomic_json, digest
from scripts.train_marginal_task_service import samples
from scripts.train_task_opportunity_head import outcome, trajectory
from scripts.v6_task_value import opening


def baseline(job):
    offset, folder, source = job
    src, reg, cfg, _ = setup()
    dates, queue = opening(src, reg, offset)
    old, replica = final_models(source)
    hashes = {}
    for name, model in [("r6", old), ("v62_seed2", replica)]:
        tag = f"{name}_{offset}"
        trajectory(model, cfg, dates, queue, NOISE, folder, tag)
        for suffix in ("", "_tail"):
            path = folder / (tag + suffix + ".json.gz")
            hashes[path.name] = sha(path)
    return hashes


def comparison(ref, new):
    row, _ = paired(ref, new)
    a, b = readings(ref), readings(new)
    row.update(
        spill_saved=float((a["spill"] - b["spill"]).sum()),
        grid_saved=float((a["grid"] - b["grid"]).sum()),
        ref_bill=float(outcome(ref)["bill"]),
    )
    return row


def evaluate_offset(job):
    off, folder, spec = job
    refs = {}
    for name in ("r6", "v62_seed2"):
        tag = f"{name}_{off}"
        refs[name] = traces(folder / (tag + ".json.gz")) + traces(folder / (tag + "_tail.json.gz"))
    result = []
    for cursor in spec["stage_windows"]:
        steps = spec["steps_per_window"] * cursor
        ck = read_checkpoint(folder / f"stage_{steps}.pt")
        if ck["cursor"] != cursor or ck["binding"] != digest(spec):
            raise ValueError("stage binding differs from training")
        days = rollout(
            spec["mode"],
            ck["policy"],
            off,
            NOISE,
            folder,
            f"v63_{off}",
            persist=cursor == spec["stage_windows"][-1],
        )
        if cursor == 0:
            refs["untrained"] = days
        hist = np.bincount(
            [r["a_raw"] for _, r in samples(days) if len(r["law"]) == 3], minlength=3
        )
        m = outcome(days)
        result.append(
            dict(
                offset=off,
                steps=steps,
                actions=hist.tolist(),
                due=int(m["due"]),
                missed=int(m["missed"]),
                bill=float(m["bill"]),
                carbon=float(m["carbon"]),
                comparisons={k: comparison(v, days) for k, v in refs.items()},
            )
        )
    return result


def totals(rows, arm):
    chosen = [r for r in rows if r["comparisons"][arm]["matched"]]
    cs = [r["comparisons"][arm] for r in chosen]
    delta = {
        k: sum(float(r[k]) for r in cs)
        for k in (
            "bill",
            "carbon",
            "spill_saved",
            "grid_saved",
            "low",
            "high",
            "wear_bill",
            "ref_bill",
        )
    }
    return dict(
        matched=len(cs),
        attempted=len(rows),
        **delta,
        percent=100 * delta["bill"] / delta["ref_bill"] if delta["ref_bill"] else None,
        both=sum(r["low"] > 1e-7 and r["high"] < -1e-7 for r in cs),
    )


def evaluate(folder, spec):
    import json

    from scripts.train_v63 import PANEL

    sealed = json.loads((folder / "baseline_hashes.json").read_text())
    if any(sha(folder / name) != v for name, v in sealed.items()):
        raise ValueError("sealed comparison trace changed")
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as pool:
        rows = [
            r
            for window in pool.map(evaluate_offset, [(off, folder, spec) for off in PANEL])
            for r in window
        ]
    curves = {}
    for group, offsets in [
        ("primary", spec["primary_offsets"]),
        ("additional", spec["additional_offsets"]),
        ("all", PANEL),
    ]:
        curves[group] = {}
        for cursor in spec["stage_windows"]:
            steps = cursor * spec["steps_per_window"]
            subset = [r for r in rows if r["offset"] in offsets and r["steps"] == steps]
            curves[group][str(steps)] = {
                a: totals(subset, a) for a in ("r6", "v62_seed2", "untrained")
            }
    final = [r for r in rows if r["steps"] == spec["stage_windows"][-1] * spec["steps_per_window"]]
    lines = [
        "# V6.3 seed0 训练终局",
        "",
        f"完成 {final[0]['steps']:,} 主步，九个训练期留出窗口"
        f"共有 {sum(r['due'] for r in final):,} 项任务到期，"
        f"逾期 {sum(r['missed'] for r in final)} 项。",
        "",
        "正节费、正少弃光表示 V6.3 改善。低价和高价工作列为 V6.3 减对照，"
        "按每日最低和最高各 12 个半小时统计。"
        "各对照只汇总逐任务交付及电池库存匹配、零逾期的窗口。",
        "",
        "|窗口|步数|对照|可比窗|节费（新元）|节费率|低价工作变化|高价工作变化|少弃光（度）|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, series in curves.items():
        for steps, by_arm in series.items():
            for name, val in by_arm.items():
                pct = "—" if val["percent"] is None else f"{val['percent']:.3f}%"
                lines.append(
                    f"|{group}|{steps}|{name}|{val['matched']}/{val['attempted']}|"
                    f"{val['bill']:+.3f}|{pct}|{val['low']:+.2f}|{val['high']:+.2f}|"
                    f"{val['spill_saved']:+.3f}|"
                )
    lines += [
        "",
        "R6 和 V6.2 seed2 均使用各自完整的已登记策略。"
        "相对未训练 V6.3 的结果用于判断相同执行器下的学习增益。",
    ]
    path = folder / "对照报告.md"
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(path)
    atomic_json(folder / "panel.json", rows)
    return dict(curves=curves, windows=rows, comparison_report_sha=sha(path))
