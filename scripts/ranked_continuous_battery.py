"""v5.2 sequential battery protocol. Daily service retains the frozen day ledger."""

import json
import math

import pandas as pd
import torch

from envs import mixed_cloud
from envs.overnight_tasks import initial_queue
from runs.writer import write_run
from safe_rl_v2.ranked_policy import observe
from scripts.calibrate_training_config import start_for_origin
from scripts.ranked_experiment import atomic_json, episode, make_day_env
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, load_input
from scripts.ranked_v3_short import sha

PROTOCOL = "continuous-10-90-v1"
INITIAL_KWH = 50.0


@torch.no_grad()
def bootstrap_day(policy, next_origin, energy, task_queue=None, *, research_scenario=None):
    # At the actual midnight transition the next day's opening observation is available.
    env = make_day_env(next_origin, energy, task_queue, research_scenario=research_scenario)
    try:
        env.economic_learning = getattr(policy, "economic_learning", False)
        env.reset(seed=0)
        return policy.parameters_for(
            observe(env, v3=True, dispatch=True, service_mode=policy.service_mode)
        )[1]
    finally:
        env.close()


def evaluate_sequence(stage, policy, rng, cfg, binding, folder):
    energy = INITIAL_KWH
    fixed = set(binding["evaluation"])
    dates = binding["train"]
    if not fixed.issubset(dates) or any(
        b - a != 48 for a, b in zip(dates[:-1], dates[1:], strict=True)
    ):
        raise ValueError("battery evaluation requires consecutive registered 48-step dates")
    queue = initial_queue(dates[0]) if binding.get("task_protocol") else None
    if binding.get("workload_protocol"):
        if binding["workload_protocol"] != mixed_cloud.PROTOCOL:
            raise ValueError("unknown workload protocol")
        queue = mixed_cloud.mixed_queue(dates[0])
    history = []
    for origin in dates:
        row, _ = episode(
            origin,
            "A" if stage == "neutral" else "D1",
            policy,
            rng,
            cfg,
            False,
            folder.name,
            v3=True,
            dispatch=True,
            price_dispatch=True,
            start_kwh=energy,
            safe_wait=binding.get("safe_wait", False),
            task_queue=queue,
            closing_kwh=binding.get("sequence_target_kwh") if origin == dates[-1] else None,
        )
        if (
            "workload_hashes" in binding
            and row["workload_hash"] != binding["workload_hashes"][str(origin)]
        ):
            raise ValueError("evaluation workload differs from registration")
        if queue is not None:
            queue = row["next_task_queue"]
        rec, inv = row["record"], row["inventory"]
        energy = inv["final_energy_kwh"]
        values = [s["end_kwh"] for s in row["action_trace"]]
        bounded = len(values) == 48 and 10.0 <= min(values) and max(values) <= 90.0
        if not bounded:
            raise ValueError("battery trajectory outside physical interval")
        history.append(
            dict(
                stage=stage,
                origin=origin,
                scenario_hash=row["scenario_hash"],
                **row.get("task_flow", {}),
                **{
                    f"{kind}_{field}": value
                    for kind, counters in row.get("service_by_class", {}).items()
                    for field, value in counters.items()
                },
                service=rec["service_qualified"] is True,
                battery=bounded,
                start_kwh=inv["initial_energy_kwh"],
                end_kwh=energy,
                min_kwh=min(values),
                max_kwh=max(values),
                cost_sgd=rec["purchase_cost_sgd"],
                wear_sgd=rec["bess_degradation_cost_sgd"],
                carbon_kg=rec["carbon_kg_co2e"],
                charge_kwh=sum(t["charge_kwh"] for t in row["action_trace"]),
                discharge_kwh=sum(t["discharge_kwh"] for t in row["action_trace"]),
                grid_kwh=rec["grid_energy_kwh"],
                completed_work=rec["completed_work"],
                peak_kw=rec["grid_peak_kw"],
            )
        )
        if origin in fixed:
            atomic_json(folder / f"{stage}_{origin:05}.json", row)
    atomic_json(folder / f"{stage}_sequence.json", history)
    if queue is not None:
        atomic_json(folder / f"{stage}_closing_tasks.json", queue)


def deferrable_band_work(trace, slots):
    return sum(trace[i]["served_deferrable_work"] for i in slots)


def publish_sequence(binding, cursor, elapsed, chain, folder, totals):
    from scripts.ranked_dispatch_2h import matched_price_shift

    fixed = set(binding["evaluation"])
    report = dict(
        version=binding["version"],
        batches_added=cursor,
        active_seconds=elapsed,
        journal=chain,
        training=totals,
        checkpoint_sha256=sha(folder / "boundary.pt"),
        comparison_basis="equal opening inventory, actual bills, separate closing inventory",
    )
    frames = []
    hashes = {}
    if binding.get("version") == "v5.4":
        hashes.update({name: sha(folder / name) for name in
                       ("initialization.json", "initialization.pt")})
    for stage in ("neutral", "initial", "final"):
        path = folder / f"{stage}_sequence.json"
        hashes[path.name] = sha(path)
        df = pd.DataFrame(json.loads(path.read_text()))
        if df.origin.tolist() != binding["train"] or df.start_kwh.iloc[0] != INITIAL_KWH:
            raise ValueError("incomplete sequence or unequal opening inventory")
        if any(
            not math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
            for a, b in zip(df.end_kwh.iloc[:-1], df.start_kwh.iloc[1:], strict=True)
        ):
            raise ValueError("overnight inventory mismatch")
        if "sequence_target_kwh" in binding and not math.isclose(
            df.end_kwh.iloc[-1], df.start_kwh.iloc[0], rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError("opening and closing battery inventories differ")
        if binding.get("task_protocol"):
            pending = folder / f"{stage}_closing_tasks.json"
            hashes[pending.name] = sha(pending)
            if df.closing_work.iloc[:-1].tolist() != df.opening_work.iloc[1:].tolist():
                raise ValueError("overnight task inventory mismatch")
        df["selected"] = df.origin.isin(fixed)
        subset = df[df.selected]
        report[stage] = dict(
            days=len(df),
            opening_kwh=INITIAL_KWH,
            closing_kwh=float(df.end_kwh.iloc[-1]),
            full_service_days=int(df.service.sum()),
            selected_service_days=int(subset.service.sum()),
            battery_days=int(df.battery.sum()),
            full_cost_sgd=float(df.cost_sgd.sum()),
            full_wear_sgd=float(df.wear_sgd.sum()),
            full_bill_plus_wear_sgd=float((df.cost_sgd + df.wear_sgd).sum()),
            full_charge_kwh=float(df.charge_kwh.sum()),
            charge_before_final_day_kwh=float(df.charge_kwh.iloc[:-1].sum()),
            full_carbon_kg=float(df.carbon_kg.sum()),
            full_grid_kwh=float(df.grid_kwh.sum()),
        )
        if "sequence_target_kwh" in binding:
            report[stage]["sequence_endpoint_met"] = True
            report[stage]["sequence_end_gap_kwh"] = float(
                df.end_kwh.iloc[-1] - df.start_kwh.iloc[0]
            )
            report["comparison_basis"] = (
                "equal actual opening and closing sequence inventory, including restoration cost"
            )
        if binding.get("workload_protocol"):
            report[stage]["service_by_class"] = {}
            for kind in mixed_cloud.MIX:
                due = int(df[kind + "_due"].sum())
                work = float(df[kind + "_due_work"].sum())
                report[stage]["service_by_class"][kind] = dict(
                    due=due,
                    due_work=work,
                    task_rate=float(df[kind + "_on_time"].sum()) / due if due else None,
                    work_rate=float(df[kind + "_on_time_work"].sum()) / work if work else None,
                )
        for i, row in subset.iterrows():
            o = int(row.origin)
            path = folder / f"{stage}_{o:05}.json"
            hashes[path.name] = sha(path)
            current = json.loads(path.read_text())
            trace = current["action_trace"]
            prices = load_input(o).price_sgd_per_kwh
            slots = sorted(range(48), key=lambda k: prices[k])
            for band, idx in (("low", slots[:12]), ("high", slots[-12:]), ("day", slots)):
                if binding.get("workload_protocol"):
                    df.loc[i, band + "_deferrable_work"] = deferrable_band_work(trace, idx)
                for field in ("completed_work", "idc_kwh", "charge_kwh", "discharge_kwh"):
                    df.loc[i, band + "_" + field] = sum(trace[k][field] for k in idx)
                df.loc[i, band + "_grid_kwh"] = sum(trace[k]["grid_kw"] * 0.5 for k in idx)
            if stage == "final":
                for prior in ("neutral", "initial"):
                    previous_row = json.loads((folder / f"{prior}_{o:05}.json").read_text())
                    previous = previous_row["action_trace"]
                    if binding.get("workload_protocol"):
                        for k, v in matched_cloud_day(previous_row, current).items():
                            df.loc[i, prior + "_" + k] = v
                    for k, v in matched_price_shift(previous, trace, prices).items():
                        df.loc[i, prior + "_" + k] = v
        if binding.get("workload_protocol"):
            selected = df[df.selected]
            report[stage]["fixed_dates_deferrable_work"] = {
                band: float(selected[band + "_deferrable_work"].sum())
                for band in ("low", "high", "day")
            }
        frames.append(df)
    metrics = pd.concat(frames, ignore_index=True)
    metrics["date"] = [start_for_origin(o)[:10] for o in metrics.origin]
    report["sha256"] = hashes
    for prior in ("neutral", "initial"):
        old, new = report[prior], report["final"]
        report["final_vs_" + prior] = {
            key: new[key] - old[key]
            for key in ("full_cost_sgd", "full_carbon_kg", "full_grid_kwh", "closing_kwh")
        }
        if binding.get("workload_protocol"):
            delta = {
                band: new["fixed_dates_deferrable_work"][band]
                - old["fixed_dates_deferrable_work"][band]
                for band in ("low", "high", "day")
            }
            report["final_vs_" + prior].update(
                fixed_dates_deferrable_delta=delta,
                high_down_low_up=delta["high"] < -1e-8 and delta["low"] > 1e-8,
            )
        if binding.get("workload_protocol"):
            pairs = metrics[
                (metrics.stage == "final") & metrics.selected & metrics[prior + "_matched"].eq(True)
            ]
            report["final_vs_" + prior]["matched_selected_days"] = len(pairs)
            for field in ("delta_sgd", "delta_carbon_kg", "delta_high_work", "delta_low_work"):
                report["final_vs_" + prior]["matched_" + field] = (
                    float(pairs[prior + "_" + field].sum()) if len(pairs) else None
                )
    write_run(
        folder.name,
        base_dir=folder.parent,
        config=binding,
        metrics=metrics,
        report=report,
        command=binding["command"],
        seed=0,
        data_hash=MODEL_SHA,
        scenario_hash=binding["scenarios"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


def matched_cloud_day(previous, current):
    """Compare equal delivered work on common arrivals and battery boundaries."""
    if previous["scenario_hash"] != current["scenario_hash"]:
        raise ValueError("different mixed workload scenarios")
    left, right = previous["record"], current["record"]
    matched = all(r["service_qualified"] is True for r in (left, right))
    matched &= previous["opening_task_inventory"] == current["opening_task_inventory"]
    for key in ("initial_energy_kwh", "final_energy_kwh"):
        matched &= math.isclose(
            previous["inventory"][key], current["inventory"][key], abs_tol=1e-6, rel_tol=0.0
        )

    def work_by_id(row):
        amounts = {}
        for step in row["action_trace"]:
            for key, work in step["served"].items():
                amounts[key] = amounts.get(key, 0.0) + work
        return amounts

    a, b = work_by_id(previous), work_by_id(current)
    matched &= all(
        math.isclose(a.get(k, 0.0), b.get(k, 0.0), abs_tol=1e-8, rel_tol=0.0)
        for k in a.keys() | b.keys()
    )
    for kind in mixed_cloud.MIX:
        a_class, b_class = (r["service_by_class"][kind] for r in (previous, current))
        matched &= (
            a_class["on_time"] == b_class["on_time"]
            and a_class["due"] == b_class["due"]
            and math.isclose(
                a_class["on_time_work"], b_class["on_time_work"], abs_tol=1e-8, rel_tol=0.0
            )
        )
    result = dict(
        matched=matched,
        delta_sgd=None,
        delta_carbon_kg=None,
        delta_high_work=None,
        delta_low_work=None,
    )
    if matched:
        result.update(
            delta_sgd=right["purchase_cost_sgd"] - left["purchase_cost_sgd"],
            delta_carbon_kg=right["carbon_kg_co2e"] - left["carbon_kg_co2e"],
        )
        slots = sorted(range(48), key=lambda i: current["action_trace"][i]["price_sgd_per_kwh"])
        for name, indices in (("high", slots[-12:]), ("low", slots[:12])):
            result["delta_" + name + "_work"] = sum(
                current["action_trace"][i]["completed_work"]
                - previous["action_trace"][i]["completed_work"]
                for i in indices
            )
    return result
