"""Frozen same-state decisions and new-date, closed-loop storage and task checks."""

import json
from contextlib import contextmanager
from statistics import mean
from unittest.mock import patch

import torch

from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.ranked_policy import State
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces, compare
from scripts.compute_shift_meters import bands, relative
from scripts.compute_shift_source import registered_start, window
from scripts.ranked_experiment import Episode, atomic_json
from scripts.storage_wait_study import (
    ARCHIVE,
    CHECK_SEED,
    FIT,
    FRESH,
    FRESH_SEED,
    capture,
    feature,
    grid,
    label,
    load_stage,
    meters,
    old_events,
    parallel,
    parents,
    replace_action,
    replay,
    steps,
    write,
)
from scripts.train_economic_repair import summarize


def read(folder, key):
    return json.loads((folder / key).read_text())


@contextmanager
def switch_at(model, offset, i):
    choose = Episode.choose

    def select(env, obs):
        if offset * 48 + i <= env.task_step < (offset + 4) * 48 and not hasattr(
            env.policy, "act_env"
        ):
            env.policy = model
        return choose(env, obs)

    with patch.object(Episode, "choose", select):
        yield


def replay_event(job, *, model_loader=load_stage, stages=("parent", "old", "final")):
    folder, fit, e = job
    seed, off, i = e["seed"], e["offset"], 48 * e["day"] + e["slot"]
    parent, _, reg = parents(seed)
    with torch.serialization.safe_globals([State]):
        point = read_checkpoint(fit / f"points_{seed}_{off}.pt")["points"][i]
    state, rng_state, raw, order = point
    old_days = traces(ARCHIVE / f"B{seed}_12_{off}.json.gz") + traces(
        ARCHIVE / f"B{seed}_12_{off}_tail.json.gz"
    )
    orig = steps(old_days)
    records = {}
    for stage in stages:
        model = parent if stage == "parent" else model_loader(fit, stage, seed)
        rng = torch.Generator().set_state(rng_state)
        action, ranking, lp, _ = model.act(state, rng, rank=True)
        assert torch.equal(action[:-1], raw[:-1]) and ranking == order
        assert torch.equal(lp, model.evaluate(state, action, ranking)[0])
        if stage == "parent":
            assert torch.equal(raw, action)
            continue
        records[stage] = dict(action=float(action[-1]), raw_logp=float(lp))
        if stage == "final":
            tag = f"oldcase_{seed}_{off}_{i}"
            with switch_at(model, off, i):
                days = replay(folder, reg, parent, off, CHECK_SEED, tag)
            rows = steps(days)
            assert all(
                t["raw"] == u["raw"] and t["served"] == u["served"] and t["end_kwh"] == u["end_kwh"]
                for t, u in zip(orig[:i], rows[:i], strict=True)
            )
            assert rows[i]["raw"] == action.tolist() and list(rows[i]["order"]) == orig[i]["order"]
            records[stage].update(
                extra_grid=grid(rows[i])[1],
                vs_parent=compare(old_days, days),
                missed=meters(days)["missed"],
                end=meters(days)["end"],
            )
    return dict(
        seed=seed,
        offset=off,
        slot=i,
        original_voluntary=e["extra"],
        original_action=float(raw[-1]),
        wait_misses=e["hold_misses"],
        matched_wait=e["hold_vs_chosen"]["matched"],
        wait_saves=e["hold_vs_chosen"]["bill_delta"] < 0,
        stages=records,
    )


def challenges(
    folder, reg, model, off, seed, base, log, *, execution=FRESH_SEED, near_reserve=False
):
    # Probe the most service-sensitive headroom, an expensive well-stocked slot, and
    # a cheaper low-stock opportunity, without looking at any later realized outcome.
    rows = steps(base)
    best = {}
    for i, t in enumerate(rows):
        b = t["bounds"]
        if (
            b["energy_interval_kwh"][1] - b["start_kwh"] < 1.0
            or b["supply_kw"] * 0.5 - t["idc_kwh"] < 0.5
        ):
            continue
        high = t["price_sgd_per_kwh"] >= 0.188
        low_soc = b["start_kwh"] <= 18.0
        if not high and not low_soc:
            continue
        key = ("high_low_soc" if low_soc else "high_room") if high else "cheaper_low_soc"
        f = feature(log[i])
        risk = float(f[6] + f[7])
        score = risk if low_soc else t["price_sgd_per_kwh"]
        if near_reserve:
            if not low_soc:
                continue
            state, _, raw, _ = log[i]
            _, promote = model.transfers(state)
            score = float(promote[round(2 * float(raw[0]))].sum())
        if key not in best or score > best[key][0]:
            best[key] = (score, i)
    result = []
    for key, (_, i) in best.items():
        chosen = rows[i]["raw"][-1]
        fixed = chosen if chosen in (-1.0, -0.5) else -1.0

        def fork(a, tag):
            if a == chosen:
                return base
            with replace_action(off, i, a):
                return replay(
                    folder, reg, model, off, execution, f"challenge_{seed}_{off}_{i}_{tag}"
                )

        wait, charge = fork(0.0, "wait"), fork(fixed, "charge")
        tw, tc = steps(wait)[i], steps(charge)[i]
        assert list(tw["order"]) == list(tc["order"]) and tw["raw"][:-1] == tc["raw"][:-1]
        wh, ch = summarize(wait), summarize(charge)
        extra = grid(tc)[1] - grid(tw)[1]
        result.append(
            dict(
                group=key,
                slot=i,
                price=rows[i]["price_sgd_per_kwh"],
                chosen=chosen,
                chosen_extra=grid(rows[i])[1],
                target=label(wait, charge, extra),
                extra=extra,
                wait_missed=wh["due"] - wh["on_time"],
                charge_missed=ch["due"] - ch["on_time"],
                charge_vs_wait=compare(wait, charge),
            )
        )
    return result


def fresh(job):
    folder, fit, off = job
    anchor, reg, _ = registered_start()
    fixed = replay(folder, reg, ResearchReference("fixed"), off, FRESH_SEED, f"fixed_{off}")
    band = bands(fixed)
    reference = replay(folder, reg, anchor, off, FRESH_SEED, f"compute_initial_{off}")
    results = []
    for s in (0, 1):
        parent, _, _ = parents(s)
        original = replay(folder, reg, parent, off, FRESH_SEED, f"parent_{s}_{off}")
        for stage in ("parent", "old", "final"):
            if stage == "parent":
                days = original
            else:
                model = load_stage(fit, stage, s)
                log = {}
                with capture(off, log):
                    days = replay(folder, reg, model, off, FRESH_SEED, f"{stage}_{s}_{off}")
            result = dict(
                seed=s,
                stage=stage,
                meters=meters(days),
                vs_compute_initial=relative(reference, days, band),
                vs_parent=relative(original, days, band),
            )
            if stage == "final":
                result["challenges"] = challenges(folder, reg, model, off, s, days, log)
            results.append(result)
    return dict(offset=off, dates=window(reg, off)[0], results=results)


def aggregate(cases, seed, stage):
    rows = [r for c in cases for r in c["results"] if r["seed"] == seed and r["stage"] == stage]

    def sums(k):
        return sum(r["meters"][k] for r in rows)

    m = [r["vs_compute_initial"] for r in rows if r["vs_compute_initial"]["matched"]]
    matched = [r["vs_parent"] for r in rows if r["vs_parent"]["matched"]]
    low = sum(x["shift"]["low"] for x in m)
    high = sum(x["shift"]["high"] for x in m)
    net = sum(x["same_jobs_high_to_low"] - x["same_jobs_low_to_high"] for x in m)
    both = sum(x["shift"]["low"] > 1e-7 and x["shift"]["high"] < -1e-7 for x in m)
    return dict(
        seed=seed,
        stage=stage,
        total=sums("total"),
        voluntary=sums("voluntary"),
        required=sums("total") - sums("voluntary"),
        stored=sums("stored"),
        available=sums("available"),
        capture=sums("stored") / sums("available"),
        due=sums("due"),
        missed=sums("missed"),
        matched_anchor=len(m),
        both=both,
        low=low,
        high=high,
        net=net,
        shift_pass=len(m) >= 4 and both * 2 > len(m) and low > 0 and high < 0 and net > 0,
        matched_parent=len(matched),
        bill=mean(r["bill_delta"] for r in matched) if matched else None,
        carbon=mean(r["carbon_delta"] for r in matched) if matched else None,
        endpoints=all(abs(r["meters"]["end"] - 50) < 1e-6 for r in rows),
    )


def check(folder, fit):
    spec = dict(
        fit_source=str(fit),
        fit_sha=sha(fit / "report.json"),
        offsets=FRESH,
        execution_seed=FRESH_SEED,
    )
    atomic_json(folder / "registration.json", spec)
    assert read(fit, "manifest.json")["status"] == "success"
    source = read(fit, "report.json")
    for name, h in source["sha256"].items():
        assert sha(fit / name) == h
    historic = old_events()
    fit_offsets = set(FIT) | {e["offset"] for e in historic}
    assert not {o + i for o in FRESH for i in range(6)}.intersection(
        o + i for o in fit_offsets for i in range(6)
    )
    for s in (0, 1):
        old, _, _ = parents(s)
        candidate = load_stage(fit, "final", s)
        assert all(torch.equal(v, candidate.state_dict()[k]) for k, v in old.state_dict().items())
    old = parallel(replay_event, [(folder, fit, e) for e in historic])
    cases = parallel(fresh, [(folder, fit, o) for o in FRESH])
    summary = [aggregate(cases, s, stage) for s in (0, 1) for stage in ("parent", "old", "final")]
    for s in (0, 1):
        parent = next(r for r in summary if r["seed"] == s and r["stage"] == "parent")
        for r in (r for r in summary if r["seed"] == s):
            r["pv_pass"] = (
                r["stored"] >= 0.99 * parent["stored"] and r["capture"] >= parent["capture"] - 0.01
            )
            r["costly_pass"] = r["voluntary"] < parent["voluntary"] - 1e-7
            r["joint_pass"] = (
                r["pv_pass"]
                and r["costly_pass"]
                and r["shift_pass"]
                and r["missed"] == 0
                and r["endpoints"]
            )
    write(folder, spec, dict(old=old, cases=cases, summary=summary), "check")
