"""Reconcile V6.3 facility meters and compare spatial schedules at identical service."""

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np

from envs.mixed_cloud import mixed_queue, tasks_for_day
from scenario.research_grid_pv import transform_input
from scripts.audit_grid_pv_training import sha, traces
from scripts.ranked_experiment import make_day_env
from scripts.ranked_train_inputs import ROOT, load_input
from scripts.train_v63 import PANEL

RUN = ROOT / "runs/v63_seed0_200k"
EVIDENCE = ROOT / "docs/research/2026-11-24-v63-task-economics.json"
SCENARIO = "pv60_surplus"


def days(method, off):
    return [
        day for suffix in ("", "_tail") for day in traces(RUN / f"{method}_{off}{suffix}.json.gz")
    ]


def verify_sources():
    expected = json.loads(EVIDENCE.read_text())["scope"]["raw_input_digests"]
    for name, digest in expected.items():
        if sha(RUN / name) != digest:
            raise ValueError(f"Archived input changed: {name}")


@lru_cache
def registered_day(origin):
    return transform_input(load_input(origin), SCENARIO, split="train")


def physical_ledger(env, day):
    trace = day["action_trace"]
    injection = registered_day(day["origin"])
    if injection.provenance_hash != day["source_scenario_hash"]:
        raise ValueError("Unmatched temperature or scenario")
    temp = np.asarray(injection.temperature_deg_c)
    action = np.asarray([s["actual"][:-1] for s in trace])
    cap = env._group_capacity_per_step()
    load = env.base_load + action * env.max_task_load_per_server
    work = action * env.max_task_load_per_server * cap
    useful = np.array([fsum(s["served"].values()) for s in trace])
    restore = np.array([s["restore_work"] for s in trace])
    np.testing.assert_allclose(work.sum(axis=1), useful + restore, atol=1e-7, rtol=0)
    model = env.model
    scale = env.delta_t_hours / 1000
    facility, it, _, _, cooling = model.calc_pue_and_total_power(load, temp)
    measured = np.array([s["idc_kwh"] for s in trace])
    np.testing.assert_allclose(facility * scale, measured, rtol=0, atol=1e-7)

    def uniform(amount):
        rate = env.base_load + amount / cap.sum()
        return model.calc_pue_and_total_power(np.broadcast_to(rate[:, None], load.shape), temp)

    ref_uniform, ref_it, _, ref_cop, _ = uniform(work.sum(axis=1))
    ref_useful = uniform(useful)[0]
    fixed_temp = np.full(len(temp), model.T_target)
    design_facility = model.calc_pue_and_total_power(load, fixed_temp)[0]
    equal_useful = np.broadcast_to((env.base_load + useful / cap.sum())[:, None], load.shape)
    design_useful = model.calc_pue_and_total_power(equal_useful, fixed_temp)[0]
    # Expand facility power around the equal-utilization reference. The first-order
    # term is the group mix at that common utilization. The residual contains curvature.
    avg = env.base_load + work.sum(axis=1) / cap.sum()
    slope = (model.P_max - model.P_idle) * (2 - model.k * avg[:, None] ** (model.k - 1))
    gradient = (1 + 1 / ref_cop[:, None]) * slope
    gradient -= (ref_it * model.beta / (len(cap) * ref_cop**2))[:, None]
    linear = (gradient * (load - avg[:, None])).sum(axis=1)
    efficient = np.argsort((model.P_max - model.P_idle) / cap)[:5]
    return dict(
        site=float(measured.sum()),
        it=float(it.sum() * scale),
        cooling=float(cooling.sum() * scale),
        fixed=float(model.P_others * len(trace) * scale),
        useful=float(useful.sum()),
        restore=float(restore.sum()),
        occupied=float(work.sum()),
        slots=len(trace),
        at_design_temperature=float(design_facility.sum() * scale),
        uniform_useful_at_design_temperature=float(design_useful.sum() * scale),
        uniform_useful=float(ref_useful.sum() * scale),
        restore_uniform=float((ref_uniform - ref_useful).sum() * scale),
        placement=float((facility - ref_uniform).sum() * scale),
        linear_mix=float(linear.sum() * scale),
        curvature=float((facility - ref_uniform - linear).sum() * scale),
        top5_work=float(work[:, efficient].sum()),
        active_group_slots=int((work > 1e-6).sum()),
        max_meter_error=float(np.max(np.abs(facility * scale - measured))),
    )


def group_limits(env, slot, temp):
    """Rebuild the original electrical projection of the mapped group requests."""
    bounds = slot["bounds"]
    action = np.asarray(slot["mapped"])
    start = bounds["start_kwh"]
    battery = np.clip(20 * action[-1], -(90 - start) / (0.5 * 0.95), (start - 10) * 0.95 / 0.5)
    if battery < 0:
        battery = -min(-battery, max(0.0, bounds["supply_kw"] - bounds["base_kw"]))
    budget = bounds["supply_kw"] + battery
    loads = env.max_task_load_per_server * action[:-1]

    def watts(fraction):
        return env._idc_power_kw(env.base_load + fraction * loads, temp)

    scale = 1.0
    if watts(1.0) > budget:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if watts(mid) <= budget:
                lo = mid
            else:
                hi = mid
        scale = lo
    return (loads * env.model.C_server) * env.delta_t_hours * scale, budget


@lru_cache
def parallel_job_types(origin):
    return {str(t.task_id): t.parallelizable for t in tasks_for_day(registered_day(origin))}


def pack_jobs(env, slot, temp, capacity, initial_parallel):
    """Keep each chosen quantum. Bisect only jobs explicitly permitted to run in parallel."""
    from envs.purchased_power_placement import pack_rows

    jobs = []
    for row in slot["task_decision"]["decisions"]:
        key = row["id"]
        if row["requested"] <= 0:
            continue
        origin = ((int(key) - 1) // 4 // 48) * 48
        parallel = initial_parallel if key == "0" else parallel_job_types(origin)[key]
        efficiency = 0.9 if row["restore"] else 1.0
        assert abs(row["requested"] * efficiency - slot["served"].get(key, 0.0)) < 1e-7
        jobs.append((key, row["requested"], parallel, efficiency))
    result = pack_rows(env, jobs, capacity, temp)
    return None if result is None else result[1:]


def frozen_service(env, original, keep_group_limits, initial_parallel):
    saved_site = saved_grid = saved_bill = 0.0
    eligible = feasible = adopted = 0
    best = None
    accepted = {}
    continuous_screen = 0.0
    nameplate = env._group_capacity_per_step() * env.max_task_load_per_server
    for day in original[:4]:
        injection = registered_day(day["origin"])
        for i, s in enumerate(day["action_trace"]):
            temp = injection.temperature_deg_c[i]
            pv = 0.5 * (s["bounds"]["supply_kw"] - env.access_limit_kw)
            np.testing.assert_allclose(pv, 0.5 * injection.local_pv_kw[i], atol=1e-7, rtol=0)
            # Act only when the site itself still buys grid power after PV and storage.
            remaining_supply = pv + s["discharge_kwh"]
            if s["idc_kwh"] <= remaining_supply + 1e-8:
                continue
            eligible += 1
            old = np.asarray(s["actual"][:-1]) * nameplate
            cap, power_budget = group_limits(env, s, temp)
            assert np.all(old <= cap + 1e-7)
            allocation = pack_jobs(
                env, s, temp, cap if keep_group_limits else nameplate, initial_parallel
            )
            if allocation is None:
                continue
            new, exact = allocation
            trial = env.delta_t_hours * env._idc_power_kw(
                env.base_load + new / env._group_capacity_per_step(), temp
            )
            if remaining_supply + 1e-8 <= trial < s["idc_kwh"] - 1e-9:
                continuous_screen += s["idc_kwh"] - trial
            if not keep_group_limits:
                # Issue real float32 group ceilings. Include rounding headroom in both
                # the original aggregate admission budget and the measured power envelope.
                gate = (new / nameplate).astype(np.float32)
                limits = (
                    gate.astype(float) * env.max_task_load_per_server * env.model.C_server
                ) * env.delta_t_hours
                under = np.array(
                    [
                        Fraction(limit) < required
                        for limit, required in zip(limits, exact, strict=True)
                    ]
                )
                gate[under] = np.nextafter(gate[under], np.float32(1.0))
                limits = (
                    gate.astype(float) * env.max_task_load_per_server * env.model.C_server
                ) * env.delta_t_hours
                if (
                    any(
                        Fraction(limit) < required
                        for limit, required in zip(limits, exact, strict=True)
                    )
                    or np.any(gate > 1.0)
                    or limits.sum() > cap.sum()
                    or env._idc_power_kw(
                        env.base_load + gate.astype(float) * env.max_task_load_per_server, temp
                    )
                    > power_budget
                ):
                    continue
            feasible += 1
            assert abs(new.sum() - old.sum()) < 1e-7 and new.sum() <= cap.sum() + 1e-7
            assert np.all(new <= nameplate + 1e-10)
            # Keep the original SOC path and solar split feasible. Untouched slots retain
            # their original certified allocation, including the entire common two-day tail.
            if trial >= s["idc_kwh"] - 1e-9 or trial < remaining_supply + 1e-8:
                continue
            grid = trial - pv + s["charge_kwh"] - s["discharge_kwh"]
            saving = s["idc_kwh"] - trial
            assert 0 <= grid <= env.delta_t_hours * env.access_limit_kw + 1e-7
            assert abs(s["grid_kw"] * 0.5 - grid - saving) < 1e-7
            accepted[(day["origin"], i)] = (saving, saving * s["price_sgd_per_kwh"])
            adopted += 1
            saved_site += saving
            saved_grid += 0.5 * s["grid_kw"] - grid
            saved_bill += saving * s["price_sgd_per_kwh"]
            if best is None or saving > best["kwh"]:
                best = dict(
                    origin=day["origin"],
                    slot=i,
                    kwh=saving,
                    old_kwh=s["idc_kwh"],
                    new_kwh=trial,
                    work=s["completed_work"],
                    old_groups=int((old > 1e-6).sum()),
                    new_groups=int((new > 1e-6).sum()),
                )
    return dict(
        eligible=eligible,
        feasible=feasible,
        adopted=adopted,
        site_kwh=saved_site,
        grid_kwh=saved_grid,
        bill_sgd=saved_bill,
        example=best,
        before_encoding_site_kwh=continuous_screen,
    ), accepted


def audit():
    verify_sources()
    env = make_day_env(48, 50.0, mixed_queue(48), research_scenario=SCENARIO)
    env.reset(seed=0)
    try:
        initial_parallel = next(
            t.parallelizable for t in env.tasks if t.profile_key == "initial_backlog"
        )
        results = {}
        for off in PANEL:
            native = {arm: days(arm, off) for arm in ("v63", "v62_seed2", "r6")}
            original, fixed = frozen_service(env, native["v63"], True, initial_parallel)
            reissued, moved = frozen_service(env, native["v63"], False, initial_parallel)
            # Both proposals use current-slot inputs; retain the cheaper feasible placement.
            chosen = [
                max(fixed.get(k, (0.0, 0.0)), moved.get(k, (0.0, 0.0)))
                for k in fixed.keys() | moved.keys()
            ]
            closing_delta = sum(
                t["remaining_work"] for t in native["v63"][3]["next_task_queue"]["tasks"]
            ) - sum(t["remaining_work"] for t in native["v62_seed2"][3]["next_task_queue"]["tasks"])
            results[off] = dict(
                meters={
                    arm: [physical_ledger(env, d) for d in arm_days]
                    for arm, arm_days in native.items()
                },
                original_limits=original,
                reissued_limits=reissued,
                control_end_pending_work_delta=closing_delta,
                best_feasible=dict(
                    adopted=len(chosen),
                    site_kwh=fsum(v[0] for v in chosen),
                    grid_kwh=fsum(v[0] for v in chosen),
                    bill_sgd=fsum(v[1] for v in chosen),
                ),
            )
        return results
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    results = audit()
    with output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
