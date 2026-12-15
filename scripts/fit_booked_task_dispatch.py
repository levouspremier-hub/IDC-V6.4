"""Paired six-day fit and confirmation against R6 with the same battery settlement."""

import argparse
import json
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
import torch

from runs.writer import run_path, write_run
from safe_rl_v2.booked_task_dispatch import SCHEMA, BookedTaskDispatch
from scripts.audit_grid_pv_training import sha
from scripts.audit_task_energy_dispatch import load_retained
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_compute_only_dispatch import Archive
from scripts.train_task_energy_dispatch import METERS, pair, summary
from scripts.train_task_timing_value import CHECK, FIT, rollout
from scripts.v6_task_value import checkpoint, opening, registered

PARENT = ROOT / "runs/task_solar_meter41_final_s0"
SHARED = ROOT / "runs/task_solar_meter41_shared_r6"
FRESH = (12, 42, 66, 96, 132, 186)
BASE, PACK, R6 = (0, 0), (1, 0), (-1, 0)


def policy(setting):
    if setting == R6:
        model = checkpoint("R6", "boundary")
        model.metered_solar_settlement = True
    else:
        model = BookedTaskDispatch()
        model.load_state_dict(
            dict(load_retained(PARENT).state_dict(), booked_setting=torch.tensor(setting))
        )
    return model.requires_grad_(False).eval()


def sample(job, *, folder, cfg, precise=False):
    setting, off, seed = job
    if not precise and off in CHECK and seed in (202741, 202742) and setting in (BASE, R6):
        loc, prefix = (PARENT, "metered") if setting == BASE else (SHARED, "r6_metered")
        tag = f"{prefix}_{off}_{seed}"
        return (loc, tag) if (loc / (tag + "_tail.json.gz")).exists() else None
    model = policy(setting)
    model.precise_terminal_meter = precise
    src, reg, _ = registered("R6")
    dates, queue = opening(src, reg, off)
    tag = f"dispatch_{setting[0]}_{setting[1]}_{off}_{seed}"
    ok = rollout(model, cfg, dates, queue, seed, folder, tag)
    return (folder, tag) if ok else None


def experiment(folder, archive, spec):
    fit = [(o, spec["fit_seed"]) for o in FIT]
    check = [(o, s) for o in CHECK for s in (202741, 202742)]
    fresh = [(o, spec["fresh_seed"]) for o in spec["fresh"]]
    cache, comps = {}, {}
    with ProcessPoolExecutor(max_workers=6) as pool:

        def run(settings, calendar):
            jobs = [
                (v, o, n)
                for v in dict.fromkeys(settings)
                for o, n in calendar
                if (v, o, n) not in cache
            ]
            cache.update(
                zip(
                    jobs,
                    pool.map(
                        partial(
                            sample,
                            folder=folder,
                            cfg=archive.spec["config"],
                            precise=spec.get("precise_terminal_meter", False),
                        ),
                        jobs,
                    ),
                    strict=True,
                )
            )

        def measure(label, base, arm, calendar):
            rows = []
            for o, n in calendar:
                a, b = cache[base, o, n], cache[arm, o, n]
                rows.append(
                    pair(read_days(*a), read_days(*b), o, n)
                    if a and b
                    else dict(offset=o, seed=n, matched=False)
                )
            result = summary(rows, site=False)
            valid = [r for r in rows if r["matched"]]
            result["percent"] = (
                {
                    k: 100 * result["totals"][k] / sum(r["parent"][k] for r in valid)
                    for k in ("bill", "carbon")
                }
                if valid
                else {}
            )
            comps[label] = dict(base=base, arm=arm, rows=rows, result=result)
            print(label, result["matched"], result["percent"], result["totals"], flush=True)
            return result

        if spec.get("round", 1) >= 2:
            placements = [(n, 0) for n in spec["placements"]]
            run([BASE, *placements], fit)
            qualified = []
            for arm in placements:
                result = measure(f"fit_place_{arm[0]}", BASE, arm, fit)
                if result["passed"] and (
                    spec.get("round") != 5 or result["totals"]["spill"] >= -2.0
                ):
                    pct = result["percent"]
                    qualified.append((min(pct["bill"] / 3, pct["carbon"]), arm))
            best = max(qualified)[1] if qualified else BASE
            if spec.get("round") == 5 and not qualified:
                best = max(
                    (comps[f"fit_place_{v[0]}"]["result"]["percent"]["carbon"], v)
                    for v in placements
                    if comps[f"fit_place_{v[0]}"]["result"]["passed"]
                )[1]
            modes = [(best[0], t) for t in spec["modes"]]
            run(modes, fit)
        else:
            modes = [(1, 1), (1, 2), (0, 1), (0, 2)]
            run([BASE, PACK, *modes], fit)
            packing = measure("fit_pack", BASE, PACK, fit)
            best = PACK if packing["passed"] else BASE
        candidates = []
        for v in modes:
            if spec.get("round", 1) == 1 and v[0] and not packing["passed"]:
                continue
            timing = measure(f"fit_time_{v}", (v[0], 0), v, fit)
            joint = measure(f"fit_joint_{v}", BASE, v, fit)
            if (
                timing["passed"]
                and joint["passed"]
                and timing["totals"]["high_out"] > 0
                and timing["totals"]["pv_in"] >= -1e-6
            ):
                candidates.append(
                    (min(joint["percent"]["bill"] / 3, joint["percent"]["carbon"]), v)
                )
        if candidates:
            best = max(candidates)[1]
        atomic_json(folder / "fit.json", dict(selected=best, comparisons=comps))
        for label, calendar in (("history", check), ("fresh", fresh)):
            run([BASE, (best[0], 0), best, R6], calendar)
            measure(label + "_parent", BASE, best, calendar)
            measure(label + "_timing", (best[0], 0), best, calendar)
            measure(label + "_r6_parent", R6, BASE, calendar)
            measure(label + "_r6", R6, best, calendar)
            if label == "history" and spec.get("precise_terminal_meter"):
                old = json.loads(
                    (ROOT / "docs/research/2026-11-21-metered-task-solar.json").read_text()
                )
                common = [
                    (r["offset"], r["seed"])
                    for r in old["audit"]["shared_r6"]["rows"]
                    if r["matched"]
                ]
                if len(common) != 11:
                    raise ValueError("historical comparison set changed")
                measure("original_eleven_r6", R6, best, common)

        fitted = best
        if spec.get("round") == 6 and best[1]:

            def timing_passed(label):
                score = comps[label + "_timing"]["result"]
                return (
                    score["passed"]
                    and score["totals"]["high_out"] > 0
                    and score["totals"]["pv_in"] >= -1e-6
                )

            if not all(timing_passed(label) for label in ("history", "fresh")):
                best = (best[0], 0)
                for label, calendar in (("history", check), ("fresh", fresh)):
                    for suffix, base in (("parent", BASE), ("timing", best), ("r6", R6)):
                        name = label + "_" + suffix
                        comps["fitted_" + name] = comps[name]
                        measure(name, base, best, calendar)
                comps["fitted_original_eleven_r6"] = comps["original_eleven_r6"]
                measure("original_eleven_r6", R6, best, common)

    def same(rows):
        return {(r["offset"], r["seed"]) for r in rows if r["matched"]}

    target = True
    for label in ("history", "fresh"):
        shared = comps[label + "_r6"]
        pct = shared["result"]["percent"]
        target &= (
            same(comps[label + "_r6_parent"]["rows"]) == same(shared["rows"])
            and pct.get("bill", 0) >= 3
            and pct.get("carbon", 0) >= 1
            and comps[label + "_parent"]["result"]["passed"]
        )
    if spec.get("precise_terminal_meter"):
        eleven = comps["original_eleven_r6"]["result"]
        target &= (
            eleven["matched"] == 11
            and eleven["percent"].get("bill", 0) >= 3
            and eleven["percent"].get("carbon", 0) >= 1
        )
    atomic_json(folder / "windows.json", comps)
    model = policy(best)
    save_checkpoint(
        folder / "candidate.pt",
        dict(schema=SCHEMA, binding=digest(spec), policy=model.state_dict()),
    )
    if spec.get("round") == 6 and target:
        save_checkpoint(
            folder / "retained.pt",
            dict(schema=SCHEMA, binding=digest(spec), policy=model.state_dict()),
        )
    flat = [
        dict(comparison=k, **{f: r.get(f) for f in ("offset", "seed", "matched", *METERS)})
        for k, v in comps.items()
        for r in v["rows"]
    ]
    return dict(
        selected=best,
        fitted=fitted,
        target=target,
        parent_hash=policy_state_hash(load_retained(PARENT).state_dict()),
        hashes={
            f: sha(folder / f)
            for f in ("candidate.pt", "retained.pt", "fit.json", "windows.json")
            if (folder / f).is_file()
        },
        summaries={k: v["result"] for k, v in comps.items()},
    ), pd.DataFrame(flat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--round", type=int, choices=(1, 2, 3, 4, 5, 6), default=1)
    args = p.parse_args()
    archive = Archive(args.source)
    manifest = json.loads((PARENT / "manifest.json").read_text())
    if archive.spec["scenario_hash"] != manifest["scenario_hash"]:
        raise ValueError("archive scenario differs")
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    spec = dict(
        schema=SCHEMA,
        split="train",
        parent=sha(PARENT / "retained.pt"),
        fit=FIT,
        fit_seed=202740,
        history=CHECK,
        history_seeds=[202741, 202742],
        fresh=FRESH,
        fresh_seed=202752,
        modes=[0, 1, 2],
    )
    if args.round == 2:
        spec.update(
            round=2,
            fresh=(36, 48, 90, 114, 158, 196),
            fresh_seed=202762,
            placements=[1, 2, 3],
            modes=[3, 4],
        )
    if args.round == 3:
        spec.update(
            round=3,
            fresh=(18, 78, 102, 120, 144, 177),
            fresh_seed=202772,
            placements=[1, 4, 5, 6],
            modes=[5, 6, 7],
        )
    if args.round == 4:
        spec.update(
            round=4,
            fresh=(20, 39, 64, 94, 163, 194),
            fresh_seed=202782,
            placements=[1, 3, 5, 6],
            modes=[3, 5, 6, 7, 8, 9],
            precise_terminal_meter=True,
        )
    if args.round == 5:
        spec.update(
            round=5,
            fresh=(14, 44, 80, 104, 146, 182),
            fresh_seed=202792,
            placements=[3, 7],
            modes=[10, 11, 12, 13, 14, 15],
            precise_terminal_meter=True,
        )
    if args.round == 6:
        spec.update(
            round=6,
            fresh=(14, 44, 80, 104, 146, 182),
            fresh_seed=202792,
            placements=[7],
            modes=[16, 17, 18, 19],
            precise_terminal_meter=True,
        )
    common = dict(
        config=spec,
        command=shlex.join(
            [sys.executable, "-m", "scripts.fit_booked_task_dispatch", *sys.argv[1:]]
        ),
        base_dir=str(ROOT / "runs"),
        seed=0,
        data_hash=MODEL_SHA,
        scenario_hash=manifest["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )
    write_run(args.run, report={}, metrics=pd.DataFrame(), status="running", **common)
    try:
        report, metrics = experiment(folder, archive, spec)
        write_run(args.run, report=report, metrics=metrics, **common)
    except Exception as exc:
        write_run(
            args.run,
            report=dict(error=str(exc)),
            metrics=pd.DataFrame(),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
