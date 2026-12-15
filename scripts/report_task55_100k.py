"""Measure frozen task checkpoints on the 24 registered training-calendar windows."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from runs.writer import run_path
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.audit_v63_repair import days, verify_sources
from scripts.evaluate_task54 import metrics, opening, run_arm
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.report_task54 import GROUPS
from scripts.report_v63 import comparison
from scripts.train_direct_task_service import publish
from scripts.train_task54 import SCHEMA, schedule
from scripts.train_v63 import PANEL
from scripts.train_v63_repair import warm_source

OPENING_DIGEST = "93afcc45fdfe00273ef9b9bcf4efe6e294e741eacc1aab4093d9ba097b4a58f8"


def source_states(folder, first):
    registration = json.loads((folder / "registration.json").read_text())
    dates, noise, held, sizes, batches = schedule(True)
    if (
        registration["fit"] != dates
        or registration["noise"] != noise
        or registration["held"] != held
        or registration["batch_windows"] != sizes
        or registration["stage_batches"] != batches
        or registration["actor"] != sha(warm_source()[0] / "boundary.pt")
        or registration["head"] != "solar-budget"
        or registration["primary_steps"] != 100032
        or registration["retained_sha"] != sha(ROOT / "configs/experiments/v63-task54.json")
        or registration["schema"] != SCHEMA
    ):
        raise ValueError("unregistered training problem")
    if first:
        # The first batch's receipt may be copied while the main run continues.
        history = json.loads((folder / "first_receipt.json").read_text())
        batches = batches[:1]
    else:
        receipt = json.loads((folder / "report.json").read_text())
        path = folder / "boundary.pt"
        final = read_checkpoint(path)
        if (
            json.loads((folder / "manifest.json").read_text())["status"] != "success"
            or sha(path) != receipt["checkpoint_sha"]
            or final["binding"] != digest(registration)
            or final["batch"] != len(sizes)
            or final["history"] != receipt["history"]
        ):
            raise ValueError("incomplete final checkpoint")
        history = receipt["history"]
    for number, r in enumerate(history, 1):
        if (
            r["batch"] != number
            or r["steps"] != sum(sizes[:number]) * 192
            or sha(folder / r["journal"]) != r["sha"]
        ):
            raise ValueError("training batch evidence mismatch")
    states, hashes = {}, {}
    for batch in batches:
        r = history[batch - 1]
        path = folder / r["stage"]
        ck = read_checkpoint(path)
        if (
            sha(path) != r["stage_sha"]
            or ck["schema"] != SCHEMA
            or ck["binding"] != digest(registration)
            or ck["batch"] != batch
            or ck["policy"]["battery"].count_nonzero()
            or set(ck["policy"]) != {"solar_bid", "battery"}
            or not torch.isfinite(ck["policy"]["solar_bid"]).all()
        ):
            raise ValueError("damaged stage or frozen battery changed")
        states[r["steps"]], hashes[r["steps"]] = ck["policy"], r["stage_sha"]
    if not first and any(not torch.equal(states[100032][k], v) for k, v in final["policy"].items()):
        raise ValueError("last snapshot differs from terminal checkpoint")
    return registration, states, hashes


def measure(off, *, package, states, prior):
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        dates, queue = opening(off, package, scratch)
        args = (dates, queue, package["scenario"], scratch)
        baseline = run_arm(off, "untrained_solar", *args, None, {})
        ref = prior[off]
        r6 = days("r6", off) if off in PANEL else None
        rows = []
        for n, weights in states.items():
            trial = run_arm(off, "ppo", *args, weights, {})
            m = metrics(baseline, trial)
            if (
                abs(m["ref_bill"] - (ref["ref_bill"] - ref["bill"])) > 1e-6
                or m["due"] != ref["due"]
            ):
                raise ValueError("retained baseline does not reproduce")
            m.update(
                steps=n,
                offset=off,
                v62_bill=ref["v62_bill"] + m["bill"],
                v62_low=ref["v62_low"] + m["low"],
                v62_high=ref["v62_high"] + m["high"],
            )
            if r6 is not None:
                r = comparison(r6, trial)
                if not r["matched"]:
                    raise ValueError("R6 delivery mismatch")
                m["r6_bill"] = r["bill"]
            rows.append(m)
        return rows


def aggregate(rows):
    keys = [
        "ref_bill",
        "bill",
        "wear_bill",
        "spill_saved",
        "grid_saved",
        "direct_pv_delta",
        "low",
        "high",
        "missed",
        "due",
        "v62_bill",
        "carbon",
    ]
    stat = {k: sum(float(r[k]) for r in rows) for k in keys}
    for k in ("due", "missed"):
        stat[k] = sum(int(r[k]) for r in rows)
    stat.update(
        windows=len(rows),
        bill_wins=sum(1 for r in rows if r["bill"] > 1e-7),
        both_shift=sum(1 for r in rows if r["low"] > 1e-7 and r["high"] < -1e-7),
        grades={
            side: [sum(int(r[side + "_three_grade_counts"][i]) for r in rows) for i in range(3)]
            for side in ("base", "candidate")
        },
    )
    ref = [r["r6_bill"] for r in rows if "r6_bill" in r]
    if ref:
        stat.update(r6_windows=len(ref), r6_bill=sum(map(float, ref)))
    return stat


def summarize(rows):
    grouped = {}
    for n in sorted({r["steps"] for r in rows}):
        stage = [r for r in rows if r["steps"] == n]
        grouped[n] = {"all": aggregate(stage)}
        for name, offsets in GROUPS.items():
            subset = [r for r in stage if r["offset"] in offsets]
            if sorted(r["offset"] for r in subset) != sorted(offsets):
                raise ValueError("incomplete stage panels")
            grouped[n][name] = aggregate(subset)
    return grouped


def markdown(stages):
    lines = [
        "# V6.3 任务侧 PPO 训练效果",
        "",
        "24 个训练期留出窗使用同一批任务、同一电池策略和同一派工。"
        "正值表示较训练前余光预约策略节省。分时工作量按训练后减训练前计算。",
        "",
        "| 环境步 | 节费（新元） | 少弃光（度） | 机房直接多用光（度） | 少购网电（度）"
        " | 低价工作变化 | 高价工作变化 | 电费下降窗口 | 逾期任务 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, groups in stages.items():
        r = groups["all"]
        lines.append(
            f"| {n:,} | {r['bill']:+.3f} | {r['spill_saved']:+.3f} | "
            f"{r['direct_pv_delta']:+.3f} | {r['grid_saved']:+.3f} | {r['low']:+.2f} | "
            f"{r['high']:+.2f} | {r['bill_wins']}/24 | {r['missed']} |"
        )
    last = stages[max(stages)]
    r = last["all"]
    lines += [
        "",
        f"最后一个已核验检查点交付 {r['due']:,} 项到期任务。"
        f"最低、半档、满档次数从 {r['grades']['base']} 变为 {r['grades']['candidate']}，"
        "仅计三个可选档且工作量存在差异的决策。"
        f"与 V6.2 seed2 相比，24 窗合计节费 {r['v62_bill']:.3f} 新元。"
        f"与历史 R6 相比，原九窗合计节费 {last['original9']['r6_bill']:.3f} 新元。"
        "本结果来自 seed0 和训练期日历。",
        "",
    ]
    return "\n".join(lines)


def report(source, first=False, workers=6):
    verify_sources()
    spec, states, hashes = source_states(source, first)
    pkg_path = ROOT / "runs/task54_inputs/verified_openings_last.json.gz"
    package = json.loads(gzip.decompress(pkg_path.read_bytes()))
    if digest(package) != OPENING_DIGEST or digest(package["scenario"]) != spec["scenario_hash"]:
        raise ValueError("changed opening queues or scenario")
    prior = {}
    for name in ("task54_solar_final", "task54_solar_last"):
        for r in json.loads((ROOT / "runs" / name / "report.json").read_text())["rows"]:
            if r["arm"] == "untrained_solar":
                prior[r["offset"]] = r
    if sorted(prior) != spec["held"]:
        raise ValueError("retained policy calendar mismatch")
    folder = source.with_name(source.name + ("_initial" if first else "_audit"))
    folder.mkdir(exist_ok=True)
    inputs = dict(
        seed=0,
        scenario_hash=spec["scenario_hash"],
        train_binding=digest(spec),
        stages=hashes,
        opening_sha=sha(pkg_path),
        offsets=spec["held"],
    )
    binding = digest(inputs)
    mark = folder / "manifest.json"
    if mark.exists() and json.loads(mark.read_text())["status"] == "success":
        if json.loads((folder / "report.json").read_text())["binding"] != binding:
            raise ValueError("published audit bound to other model")
        return
    cache = folder / "windows"
    cache.mkdir(exist_ok=True)
    rows = []
    pending = []
    for off in spec["held"]:
        path = cache / f"{off}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            if (
                rec["binding"] != binding
                or digest(rec["rows"]) != rec["rows_sha"]
                or any(r["offset"] != off for r in rec["rows"])
            ):
                raise ValueError("cached window mismatch")
            rows.extend(rec["rows"])
        else:
            pending.append(off)
    publish(
        folder, inputs, "running", dict(binding=binding, windows=len(rows) // len(states)), rows
    )
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for off, measured in zip(
                pending,
                pool.map(partial(measure, package=package, states=states, prior=prior), pending),
                strict=True,
            ):
                atomic_json(
                    cache / f"{off}.json",
                    dict(binding=binding, rows_sha=digest(measured), rows=measured),
                )
                rows.extend(measured)
        rows.sort(key=lambda r: (r["steps"], r["offset"]))
        stages = summarize(rows)
        (folder / "训练效果.md").write_text(markdown(stages))
        publish(folder, inputs, "success", dict(binding=binding, stages=stages), rows)
    except Exception as exc:
        publish(folder, inputs, "failed", dict(binding=binding, failure=str(exc)), rows)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--initial", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    report(run_path(a.run, ROOT / "runs"), a.initial, a.workers)
