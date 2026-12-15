"""Independent audit of a completed PV60 factor-PPO run and its train-only checkpoints."""

import argparse
import json
import math

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from runs.writer import run_path, write_run
from safe_rl_v2.compute_shift_policy import ComputeShiftPolicy
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.grid_pv_learning import return_targets
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.v6_joint_ppo import PROTOCOL, SETTINGS, JointPPOPolicy, optimizers, update_actor
from scenario.research_grid_pv import CURRENT_SCENARIO, scenario_binding
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.r6_task_windows import energy as battery_energy
from scripts.r6_task_windows import read_days
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, registered
from scripts.report_storage_wait_million import read
from scripts.storage_wait_service import DATES, NOISE
from scripts.train_grid_pv_control import sequence
from scripts.v6_joint_stages import FixedTasksStorage, assess_stage, stage_progress
from scripts.v6_task_value import opening
from scripts.v6_task_value import registered as historical_run


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_close(actual, expected, name, atol=1e-7):
    require(math.isclose(actual, expected, abs_tol=atol, rel_tol=0.0), name)


def opening_inventory(queue):
    return digest(
        [
            (
                t["task_id"],
                t["remaining_work"],
                t["status"],
                t["start_time"] is not None,
                t["is_paused"],
                t["arrival_time"] + t["deadline"],
            )
            for t in queue["tasks"]
        ]
    )


def check_credit(credit, main):
    steps = [step for row in main for step in row["action_trace"]]
    compute, battery = (0.0, 0.5, 1.0), (-1.0, -0.5, 0.0, 0.5, 1.0, -0.75)
    require(
        credit["simulated_steps"] == sum(credit["completed_steps"].values())
        and all(
            0 <= n <= credit["attempted_steps"][group]
            for group, n in credit["completed_steps"].items()
        ),
        "invalid intervention step accounting",
    )
    for key, entry in credit["states"].items():
        slot = int(key)
        require(0 <= slot < len(steps) and slot == entry["slot"], "invalid intervention slot")
        step = steps[slot]
        c, b = entry["sampled_compute"], entry["sampled_battery"]
        conditional = entry["conditional_batteries"]
        require(
            step["raw"][0] == compute[c]
            and step["raw"][-1] == battery[b]
            and entry["order"] == step["order"]
            and len(conditional) == 3
            and conditional[c] == b,
            "intervention action or task permutation differs from on-policy sample",
        )
        require_close(
            entry["start_kwh"], step["bounds"]["start_kwh"], "intervention opening SOC differs"
        )
        require_close(
            entry["price_sgd_per_kwh"], step["price_sgd_per_kwh"], "intervention price differs"
        )
        work = entry["work_at_fixed_battery"]
        require(
            len(work) == 3
            and entry["physical_compute_opportunity"] == (max(work) - min(work) > 1e-7),
            "invalid physical compute opportunity",
        )
        for factor, actions in (
            ("compute", list(enumerate(conditional))),
            ("battery", [(c, i) for i in range(6)]),
        ):
            arms = entry[factor + "_arms"]
            if not arms and entry.get("rejection"):
                require(
                    entry[factor + "_q"] is None, "rejected intervention supplied an actor target"
                )
                continue
            require(len(arms) == len(actions), "incomplete intervention action support")
            for arm, (ci, bi) in zip(arms, actions, strict=True):
                if "first" in arm:
                    first = arm["first"]
                    require(
                        first["raw_compute"] == compute[ci] and first["raw_battery"] == battery[bi],
                        "counterfactual first action differs from planned action",
                    )
                if arm["matched"]:
                    require(
                        arm["missed"] == 0
                        and arm["pending_equal"]
                        and arm["per_task_max_work_delta"] <= 1e-7,
                        "mismatched task service used for a credit target",
                    )
                    require_close(
                        arm["closing_kwh"], 50.0, "unsettled inventory used for credit", atol=1e-6
                    )
                    require_close(
                        arm["q"],
                        -BILL_POINTS_PER_SGD * arm["wear_bill_delta_sgd"]
                        - CARBON_POINTS_PER_KG * arm["carbon_delta_kg"],
                        "incorrect economic credit",
                    )
                else:
                    require(arm["q"] is None, "unmatched intervention supplied an actor target")
            expected = [a["q"] for a in arms] if all(a["matched"] for a in arms) else None
            require(entry[factor + "_q"] == expected, "invalid full-support factor credit")


def check_rows(rows, origins, cursor, incoming, start_kwh):
    queue = incoming
    energy = start_kwh
    missed = 0
    require(len(rows) == 4, "incomplete four-day training trajectory")
    for day, row in enumerate(rows):
        day_index = 4 * (cursor - 1) + day
        require(
            row["origin"] == origins[day_index % len(origins)] == queue["next_origin"],
            "training calendar mismatch",
        )
        require(row["research_scenario"] == scenario_binding(CURRENT_SCENARIO), "scenario changed")
        require(
            row["opening_task_inventory"] == opening_inventory(queue),
            "opening task inventory mismatch",
        )
        require_close(row["inventory"]["initial_energy_kwh"], energy, "discontinuous opening SOC")
        ts = row["action_trace"]
        require(
            len(ts) == 48 and row["inventory"]["episode_complete"] and not row["failure_detail"],
            "incomplete training day",
        )
        for i, step in enumerate(ts):
            require(
                step["step"] == i and step["task_step"] == day_index * 48 + i,
                "trajectory slot mismatch",
            )
            charge, discharge = step["charge_kwh"], step["discharge_kwh"]
            require(
                0 <= charge <= 10 + 1e-6
                and 0 <= discharge <= 10 + 1e-6
                and min(charge, discharge) < 1e-8,
                "charge/discharge rating or exclusivity violated",
            )
            require_close(step["bounds"]["start_kwh"], energy, "inconsistent slot opening SOC")
            energy += 0.95 * charge - discharge / 0.95
            require_close(energy, step["end_kwh"], "energy ledger mismatch")
            require(
                10 - 1e-7 <= energy <= 90 + 1e-7 and -1e-6 <= step["grid_kw"] <= 18 + 1e-6,
                "power/SOC limit violated",
            )
            raw = step["raw"]
            require(
                len(raw) == 21
                and raw[0] in (0.0, 0.5, 1.0)
                and raw[:20] == [raw[0]] * 20
                and raw[-1] in (-1.0, -0.5, 0.0, 0.5, 1.0, -0.75),
                "invalid raw action",
            )
            require(
                step["old_raw_log_prob"] is not None
                and math.isfinite(step["old_raw_log_prob"])
                and step["raw_probability_contract"] == JointPPOPolicy.raw_probability_contract,
                "invalid raw policy record",
            )
            require(
                sorted(step["order"]) == sorted(step["active_ids"]),
                "invalid recorded task permutation",
            )
        require_close(row["inventory"]["final_energy_kwh"], energy, "inconsistent closing SOC")
        flow = row["task_flow"]
        require_close(
            flow["opening_work"] + flow["new_work"],
            sum(t["completed_work"] for t in ts) + flow["closing_work"],
            "unbalanced task work",
        )
        queue = row["next_task_queue"]
        require(
            queue["day_index"] == day_index + 1
            and queue["next_origin"] == origins[(day_index + 1) % len(origins)],
            "invalid carry queue calendar",
        )
        service = row["record"]["service"]
        require(
            0 <= service["on_time_due_tasks"] <= service["due_in_episode_tasks"],
            "invalid due service",
        )
        missed += service["due_in_episode_tasks"] - service["on_time_due_tasks"]
    require_close(energy, 50.0, "four-day inventory closure failed", atol=1e-6)
    return queue, rows[-1]["inventory"]["final_energy_kwh"], missed


def check_weak(policy, initial, fitted, receipt):
    """Reconstruct accepted table rows and compare all parameters, including unchanged rank."""
    require(
        receipt["initial_calibrated_weight"] == SETTINGS["calibrated_fraction"]
        and receipt["post_start_refresh"] is False
        and receipt["offsets"] == [0, 4, 8],
        "invalid calibration protocol",
    )
    teacher = ComputeShiftPolicy()
    teacher.load_state_dict({k: initial["policy"][k] for k in teacher.state_dict()}, strict=True)
    accepted = {}
    for arm in ("compute", "battery"):
        rows = receipt[arm]["windows"]
        valid = [r for r in rows if r["matched"]]
        eligible = len(rows) == 3 and len(valid) >= 2 and all(r["missed"] == 0 for r in rows)
        economic = [sum(r[k] for r in valid) for k in ("bill_delta", "carbon_delta")]
        eligible = eligible and max(economic) <= 1e-7 and min(economic) < -1e-7
        if arm == "battery":
            eligible = (
                eligible
                and sum(r["stored"] for r in valid) > 1e-7
                and sum(r["extra_high_grid"] for r in valid) <= 1e-7
            )
        else:
            shift = {k: sum(r["shift"][k] for r in valid) for k in ("low", "high", "solar")}
            eligible = (
                eligible
                and shift["low"] > 1e-7
                and shift["high"] < -1e-7
                and shift["solar"] >= -1e-7
                and sum(r["same_jobs_high_to_low"] - r["same_jobs_low_to_high"] for r in valid)
                > 0.0
            )
        require(
            bool(eligible) == receipt[arm]["accepted"], "incorrect calibration acceptance: " + arm
        )
        accepted[arm] = bool(eligible)
    with torch.no_grad():
        if accepted["battery"]:
            prior = teacher.storage_logits[0].double().softmax(0)
            proposal = 0.1 * prior
            proposal[-1] += 0.9
            teacher.storage_logits[0].copy_(proposal.log())
        if accepted["compute"]:
            for i, level in enumerate((2, 2, 0)):
                teacher.compute_bias[i, level] = 2.5
    policy.initialize_weak_calibration(
        teacher,
        compute_rows=(accepted["compute"],) * 3 + (False,),
        storage_rows=(accepted["battery"], False, False),
    )
    require(
        policy_state_hash(policy.state_dict()) == policy_state_hash(fitted["policy"]),
        "weak weights differ",
    )
    require(
        not fitted["actor_optimizer"]["state"] and not fitted["critic_optimizer"]["state"],
        "optimizer updated before PPO",
    )
    for key in ("rng", "shuffle"):
        require(
            torch.equal(initial[key], fitted[key]), "calibration changed on-policy sampling stream"
        )


def checkpoint(source, spec, name, cursor):
    obj = read_checkpoint(source / (name + ".pt"))
    require(
        obj["schema"] == PROTOCOL and obj["binding"] == digest(spec) and obj["cursor"] == cursor,
        "unbound or misplaced checkpoint: " + name,
    )
    model = JointPPOPolicy()
    model.load_state_dict(obj["policy"], strict=True)
    for opt, key in zip(
        optimizers(model, spec["config"]), ("actor_optimizer", "critic_optimizer"), strict=True
    ):
        opt.load_state_dict(obj[key])
        require(bool(opt.state) == (cursor > 0), "missing or premature optimizer state")
        for group_state in opt.state.values():
            require(
                all(torch.isfinite(v).all() for v in group_state.values() if torch.is_tensor(v)),
                "invalid optimizer checkpoint",
            )
    for k in ("rng", "shuffle", "torch_rng"):
        torch.Generator().set_state(obj[k])
    require(
        len(obj["average_signal"]) == 5
        and np.isfinite(obj["average_signal"]).all()
        and math.isfinite(obj["active_seconds"])
        and obj["active_seconds"] >= 0,
        "incomplete checkpoint state",
    )
    require_close(obj["next_start_kwh"], 50.0, "checkpoint SOC is not physically closed", atol=1e-6)
    require(obj["next_task_queue"]["day_index"] == 4 * cursor, "checkpoint queue day mismatch")
    return obj


def check_stage(source, name, audit_folder, ck, cfg):
    stage = source / "stages"
    receipt = read(stage / (name + ".json"))
    historical, reg, _ = historical_run("R6")
    model = JointPPOPolicy()
    model.load_state_dict(ck["policy"], strict=True)
    for row in receipt["cases"]:
        offset, noise = row["offset"], row["execution_seed"]
        dates, queue = opening(historical, reg, offset)
        require(digest(queue) == row["queue_sha256"], "stage opening queue changed")
        prefix = f"{offset}_{noise}_"
        reference_hashes = read(stage / (prefix + "references.json"))
        arms = {}
        for arm in dict.fromkeys(
            ("fixed", "joint_rule", "R6", "fitted", name, "edf_R6", "edf_" + name)
        ):
            for suffix in (".json.gz", "_tail.json.gz"):
                f = stage / (prefix + arm + suffix)
                if arm not in (name, "edf_" + name) or name == "fitted":
                    require(sha(f) == reference_hashes[f.name], "frozen stage reference changed")
            rows = read_days(stage, prefix + arm)
            require(
                [d["origin"] for d in rows] == dates
                and rows[0]["opening_task_inventory"] == opening_inventory(queue),
                "stage dates or task queue differ",
            )
            require_close(
                rows[0]["inventory"]["initial_energy_kwh"], 50.0, "stage opening SOC differs"
            )
            require_close(
                rows[-1]["inventory"]["final_energy_kwh"],
                50.0,
                "stage closing SOC differs",
                atol=1e-6,
            )
            arms[arm] = rows
            require(battery_energy(rows) == row["meters"][arm], "stage meter result differs")
        if offset == DATES[0] and noise == NOISE[0]:
            for arm, controller in (
                (name, model),
                ("edf_" + name, FixedTasksStorage(model, noise)),
            ):
                with record_jobs():
                    replay = run_trajectory(
                        controller, cfg, dates, queue, noise, audit_folder, arm + "_replay"
                    )
                for original, repeat in zip(arms[arm], replay, strict=True):
                    require(
                        digest(original["action_trace"]) == digest(repeat["action_trace"])
                        and digest(original["next_task_queue"])
                        == digest(repeat["next_task_queue"]),
                        "stage did not execute the registered frozen policy: " + arm,
                    )
        require(
            compare(arms["edf_R6"], arms["edf_" + name])["matched"]
            == row["fixed_task_battery_matched"],
            "fixed-task battery comparison differs",
        )
        band = bands(arms["fixed"])
        for arm in ("fixed", "joint_rule", "R6", "fitted"):
            delta = relative(arms[arm], arms[name], band)
            checks = dict(
                matched=delta["matched"],
                **{k: delta["shift"][k] for k in ("low", "high", "solar")},
                net=delta["same_jobs_high_to_low"] - delta["same_jobs_low_to_high"],
            )
            saved = dict(row["comparisons"][arm])
            require_close(checks.pop("net"), saved.pop("net"), "stage net task work differs")
            require(checks == saved, "stage comparison differs")
    require(
        json.loads(json.dumps(assess_stage(receipt["cases"], name))) == receipt["summary"],
        "stage verdict differs",
    )
    return receipt["summary"]


def check_calibration_ledgers(source, receipt):
    folder = source / "weak_calibration"
    for index, offset in enumerate(receipt["offsets"]):
        fixed = read_days(folder, "fixed_" + str(offset))
        parent = read_days(folder, "neutral_" + str(offset))
        band = bands(fixed)
        for name in ("battery", "compute"):
            trial = read_days(folder, name + "_" + str(offset))
            delta = relative(parent, trial, band)
            before, after = battery_energy(parent), battery_energy(trial)
            expected = dict(
                **delta,
                missed=after["missed"],
                stored=after["stored"] - before["stored"],
                extra_high_grid=after["voluntary"] - before["voluntary"],
            )
            observed = dict(receipt[name]["windows"][index])
            for key in ("same_jobs_high_to_low", "same_jobs_low_to_high"):
                require_close(expected.pop(key), observed.pop(key), "calibration task work differs")
            require(
                expected == observed,
                "calibration meters or matching differ: " + name,
            )
            if receipt[name]["accepted"]:
                parent = trial


def verify_files(source, spec, report):
    from scripts.train_v6_joint import registered_sources

    require(registered_sources() == spec["source_hashes"], "registered code set or bytes changed")
    excluded = {"manifest.json", "metrics.parquet", "report.json", "config.yaml"}
    hashes = {
        str(p.relative_to(source)): sha(p)
        for p in source.rglob("*")
        if p.is_file() and p.name not in excluded
    }
    require(hashes == report["sha256"], "artifact hashes or file inventory changed")
    for name in (
        "initialization.pt",
        "fitted.pt",
        "boundary.pt",
        "first_update.pt",
        "registration.json",
        "weak_calibration/comparisons.json",
        "initial.json.gz",
        "short_direction.json",
        "recovery_result.json",
        "progress.json",
    ):
        require(name in hashes, "missing required training artifact: " + name)
    return len(hashes)


def check_recovery(source, spec):
    from scripts.v6_recovery_probe import EPS, induce_saturation, meter

    receipt = read(source / "recovery_result.json")
    folder = source.with_name(source.name + "_recovery")
    require(receipt["run"] == folder.name, "recovery receipt names a different run")
    require(
        sha(folder / "report.json") == receipt["report_sha256"], "recovery report hash mismatch"
    )
    report = read(folder / "report.json")
    reg = read(folder / "registration.json")
    fitted_hash = sha(source / "fitted.pt")
    require(
        reg["source"] == str(source.resolve())
        and reg["source_checkpoint"] == "fitted"
        and reg["source_hash"] == fitted_hash,
        "recovery probe used a different policy",
    )
    manifest = read(folder / "manifest.json")
    require(
        manifest["status"] == "success"
        and manifest["run_id"] == folder.name
        and manifest["seed"] == reg["seed"] == 200041
        and manifest["data_hash"] == MODEL_SHA
        and manifest["dependency_lock_hash"] == sha(ROOT / "uv.lock")
        and manifest["scenario_hash"] == spec["scenario_hash"],
        "recovery manifest mismatch",
    )
    require(
        reg["offset"] == 48
        and reg["dates"] == spec["train_origins"][48:54]
        and reg["primary_steps"] == report["main_shadow_steps"] == 192
        and report["additional_settlement_and_post_steps"] == 384,
        "recovery window or budget differs",
    )
    policy = JointPPOPolicy()
    policy.load_state_dict(read_checkpoint(source / "fitted.pt")["policy"], strict=True)
    if reg["injected"]:
        induce_saturation(policy)
    require(
        policy_state_hash(policy.state_dict()) == reg["shadow_start_hash"],
        "shadow start differs from its registered fault injection",
    )
    after = read_checkpoint(folder / "shadow_after.pt")
    require(
        after["schema"] == PROTOCOL
        and after["binding"] == digest(reg)
        and after["source"] == fitted_hash
        and report["source_unchanged"] is True,
        "shadow update checkpoint is unbound",
    )
    policy.load_state_dict(after["policy"], strict=True)
    before = traces(folder / "shadow_primary.json.gz") + traces(
        folder / "before_settlement.json.gz"
    )
    post = traces(folder / "after_policy.json.gz") + traces(folder / "after_settlement.json.gz")
    credit = read(folder / "credit.json")
    require(
        credit["dates"] == reg["dates"]
        and credit["queue_sha256"] == reg["opening_sha256"]
        and sorted(map(int, credit["states"])) == report["slots_examined"]
        and credit["simulated_steps"] == report["counterfactual_steps"],
        "shadow credit binding differs",
    )
    check_credit(credit, before[:4])
    path = folder / "credit_traces"
    require(
        {p.name: sha(p) for p in path.glob("*.json.gz")} == credit["trace_sha256"]
        and bool(credit["trace_sha256"]),
        "shadow fork traces differ",
    )
    require(
        meter(before) == report["pre"]
        and meter(post) == report["post"]
        and compare(before, post) == report["common_window_comparison"],
        "shadow settlement meters differ",
    )
    entries = report["probe"]
    require(
        set(entries).issubset(credit["states"])
        and receipt["measured_opportunities"] == len(entries) == report["measured_opportunities"],
        "shadow opportunity count differs",
    )
    support = bool(entries) and all(
        r["delta_favorable_probability"] > EPS
        and r["delta_expected_metered_work_at_fixed_battery"] < -EPS
        for r in entries.values()
    )
    recovered = bool(
        support
        and report["common_window_comparison"]["matched"]
        and report["post"]["high_work"] < report["pre"]["high_work"] - EPS
    )
    require(
        report["opportunity_response"] is support
        and receipt["recovery_demonstrated"] is recovered
        and report["recovery_demonstrated"] is recovered,
        "shadow recovery result differs from its meters",
    )
    return receipt


def verify_registration(spec, manifest):
    origins, proof, _ = registered()
    expected_scenario = scenario_binding(CURRENT_SCENARIO)
    require(
        spec["training_split"] == "train"
        and spec["initialization"] == "fresh"
        and spec["protocol"] == PROTOCOL
        and spec["seed"] in (0, 1),
        "unexpected training protocol",
    )
    require(
        spec["train_origins"] == origins
        and len(set(origins)) == 212
        and spec["scenario"] == expected_scenario
        and spec["scenario_hash"] == digest([proof, expected_scenario]),
        "training calendar or physical scenario changed",
    )
    require(
        manifest["status"] == "success"
        and manifest["seed"] == spec["seed"]
        and manifest["scenario_hash"] == spec["scenario_hash"]
        and manifest["data_hash"] == MODEL_SHA
        and manifest["dependency_lock_hash"] == sha(ROOT / "uv.lock"),
        "training manifest mismatch",
    )
    require(
        spec["config"]["research_scenario"] == CURRENT_SCENARIO
        and spec["config"]["training"]["deadline_reservation"] == "restore-aware-exact-v2"
        and spec["config"]["training"]["joint_factor_ppo"] == SETTINGS
        and spec["config"]["training"]["policy"]["policy_probability"]
        == JointPPOPolicy.raw_probability_contract,
        "unexpected policy, deadline or PPO contract",
    )
    require(
        spec["post_start_calibration"] is False
        and spec["calibration_fraction"] == 0.2
        and spec["stages"] == [768, 10176, 50112, 100032]
        and spec["batches"] * 192 == 100032,
        "invalid budget or calibration plan",
    )
    from scripts.v6_task_value_decision import verify_training_decision

    decision = verify_training_decision(spec["opportunity_run"])
    disp = run_path(spec["opportunity_run"], ROOT / "runs") / "report.json"
    require(
        sha(disp) == spec["opportunity_report_sha256"]
        and decision["disposition"] == spec["opportunity_disposition"],
        "unbound opportunity disposition",
    )


def audit(folder, source):
    torch.set_num_threads(1)
    spec = read(source / "registration.json")
    report = read(source / "report.json")
    verify_registration(spec, read(source / "manifest.json"))
    artifacts = verify_files(source, spec, report)
    torch.manual_seed(spec["seed"])
    fresh = JointPPOPolicy()
    require(
        policy_state_hash(fresh.state_dict()) == spec["fresh_policy_sha256"],
        "fresh seed not reproduced",
    )
    initial = checkpoint(source, spec, "initialization", 0)
    require(
        policy_state_hash(initial["policy"]) == spec["fresh_policy_sha256"],
        "initial policy differs from fresh seed",
    )
    fitted = checkpoint(source, spec, "fitted", 0)
    opening = mixed_queue(spec["train_origins"][0])
    rng, shuffle = _generators(spec["seed"])
    require(
        initial["next_task_queue"] == fitted["next_task_queue"] == opening
        and torch.equal(rng.get_state(), initial["rng"])
        and torch.equal(shuffle.get_state(), initial["shuffle"]),
        "training streams or opening queue differ",
    )
    calibration = read(source / "weak_calibration/comparisons.json")
    require(
        all(report["calibration"][key] == val for key, val in calibration.items()),
        "calibration report differs from receipt",
    )
    check_calibration_ledgers(source, calibration)
    check_weak(fresh, initial, fitted, calibration)
    cfg = spec["config"]
    origins = spec["train_origins"]
    replay, first_batch, _, _ = sequence(
        fresh, cfg, rng, origins[:4], folder, "first_batch_replay", training=True
    )
    original = traces(source / "batch_001.json.gz")
    for left, right in zip(original, replay, strict=True):
        require(
            digest(left["action_trace"]) == digest(right["action_trace"])
            and digest(left["next_task_queue"]) == digest(right["next_task_queue"]),
            "first-batch actions, likelihoods, meters or queue failed independent replay",
        )
    records = report["value_diagnostics"]
    count = spec["batches"]
    require(
        len(records) == count == report["training"]["batches"]
        and read(source / "progress.json") == records[-1],
        "incomplete training journal",
    )
    journal = digest(spec)
    require(
        initial["journal"] == fitted["journal"] == journal
        and initial["active_seconds"] == fitted["active_seconds"] == 0.0,
        "invalid opening journal",
    )
    require(all(x == 0 for x in initial["average_signal"]), "initial signal should be zero")
    start = traces(source / "initial.json.gz")
    average = np.mean(
        [
            [
                t["ppo_reward"] - t["due_background"] - t["energy_reward"],
                0.0,
                t["carbon_kg"] - t["economic_baseline"]["carbon_kg"],
                0.0,
                t["energy_reward"] - t["economic_baseline"]["energy_points"],
            ]
            for row in start
            for t in row["action_trace"]
        ],
        axis=0,
    )
    require(
        np.array_equal(average, fitted["average_signal"]), "initial policy signal baseline differs"
    )
    snapshots = {"fitted": fitted}
    energy, elapsed, missed, fork_steps = 50.0, 0.0, 0, 0
    for cursor, stats in enumerate(records, start=1):
        prefix = f"batch_{cursor:03}"
        paths = [
            source / (prefix + ".json.gz"),
            source / f"critic_{cursor:03}_soc10.json.gz",
            source / f"critic_{cursor:03}_soc90.json.gz",
            source / (prefix + "_stats.json"),
        ]
        require(
            stats == read(paths[3])
            and stats["batch"] == cursor
            and stats["actor_steps"] == 192 * cursor
            and stats["critic_auxiliary_steps"] == 384 * cursor
            and stats["raw_likelihood_error"] == 0.0,
            "batch budget or probabilities differ",
        )
        require(
            np.array_equal(average, stats["average_signal_before"]) and stats["seconds"] > elapsed,
            "discontinuous batch",
        )
        for path, soc in zip(paths[1:3], (10.0, 90.0), strict=True):
            check_rows(traces(path), origins, cursor, opening, soc)
        main = traces(paths[0])
        credit_path = source / "credit" / (prefix + ".json")
        if cursor <= 4 or (cursor - 1) % 8 == 0:
            require(sha(credit_path) == stats["credit_sha256"], "credit receipt missing or changed")
            credit = read(credit_path)
            require(
                credit["dates"]
                == [origins[(4 * (cursor - 1) + i) % len(origins)] for i in range(6)]
                and credit["queue_sha256"] == digest(opening)
                and credit["energy"] == energy
                and credit["simulated_steps"] == stats["intervention_steps"],
                "unbound credit receipt",
            )
            check_credit(credit, main)
            fork_steps += stats["intervention_steps"]
        else:
            require(
                not credit_path.exists()
                and stats["credit_sha256"] is None
                and stats["intervention_steps"] == 0,
                "unregistered credit refresh",
            )
        opening, energy, misses = check_rows(main, origins, cursor, opening, energy)
        missed += misses
        require(
            stats["strict_misses"] == misses
            and stats["strict_misses_cumulative"] == missed
            and stats["end_kwh"] == energy,
            "task or energy counter differs",
        )
        steps = [t for day in main for t in day["action_trace"]]
        rate = cfg["training"]["economic_repair"]["average_rate"]
        # The second and fourth heads use SLA counts and an identically zero signal.
        signals = [
            [
                t["ppo_reward"] - t["due_background"] - t["energy_reward"],
                0.0,
                t["carbon_kg"] - t["economic_baseline"]["carbon_kg"],
                0.0,
                t["energy_reward"] - t["economic_baseline"]["energy_points"],
            ]
            for t in steps
        ]
        average = (1 - rate) * average + rate * np.mean(signals, axis=0)
        for k in (0, 2, 3, 4):
            require_close(
                average[k], stats["average_signal_after"][k], "incorrect signal average", atol=1e-11
            )
        average = np.array(stats["average_signal_after"])
        elapsed = stats["seconds"]
        journal = digest([journal, *[sha(p) for p in paths]])
        labels = []
        if cursor == 1:
            labels.append("first_update")
        if cursor * 192 in spec["stages"]:
            labels.append(f"actor_step_{cursor * 192}")
        if cursor == count:
            labels.append("boundary")
        for name in labels:
            ck = checkpoint(source, spec, name, cursor)
            require(
                ck["journal"] == journal
                and ck["active_seconds"] == elapsed
                and ck["next_task_queue"] == opening
                and ck["next_start_kwh"] == energy
                and np.array_equal(ck["average_signal"], average),
                "checkpoint does not match trajectory journal: " + name,
            )
            snapshots[name] = ck
    total = report["training"]
    require(
        (
            total["actor_steps"],
            total["critic_auxiliary_steps"],
            total["strict_misses"],
            total["seconds"],
            total["end_kwh"],
            total["journal"],
            total["intervention_steps"],
        )
        == (count * 192, count * 384, missed, elapsed, energy, journal, fork_steps),
        "terminal budget or journal mismatch",
    )
    require(
        policy_state_hash(snapshots["first_update"]["policy"])
        != policy_state_hash(fitted["policy"])
        and policy_state_hash(snapshots["boundary"]["policy"])
        == policy_state_hash(snapshots[f"actor_step_{count * 192}"]["policy"]),
        "invalid first/last policy update",
    )
    # Use only the accepted on-policy rows for actor replay. The first critic fit
    # cannot alter actor features or old raw likelihoods in this protocol.
    actor, _ = optimizers(fresh, cfg)
    actor.load_state_dict(fitted["actor_optimizer"])
    credit = {int(i): v for i, v in read(source / "credit/batch_001.json")["states"].items()}
    adv, _ = return_targets(first_batch, cfg, average_signal=np.array(fitted["average_signal"]))
    update_actor(first_batch, fresh, actor, shuffle, cfg, adv, credit=credit)
    first_updated = snapshots["first_update"]
    actor_params = {id(p) for group in actor.param_groups for p in group["params"]}
    for name, value in fresh.named_parameters():
        if id(value) in actor_params:
            require(
                torch.equal(value, first_updated["policy"][name]),
                "first PPO update differs: " + name,
            )
    require(
        torch.equal(rng.get_state(), first_updated["rng"])
        and torch.equal(shuffle.get_state(), first_updated["shuffle"]),
        "first PPO sampling/shuffle state differs",
    )
    changes = {}
    for factor in ("compute", "battery"):
        gains = [
            v
            for row in records[:4]
            for k, v in row["credit_expected_gain"].items()
            if k.endswith("_" + factor)
        ]
        require(any(v > 1e-9 for v in gains), "short-run learning gate failed: " + factor)
        changes[factor] = dict(
            n=len(gains), improved=sum(v > 1e-9 for v in gains), mean_gain=float(np.mean(gains))
        )
    require(changes == read(source / "short_direction.json"), "short-run decision differs")
    recovery = check_recovery(source, spec)
    stage_names = ["fitted", *(f"actor_step_{s}" for s in spec["stages"])]
    require(set(report["stages"]) == set(stage_names), "missing or extra registered stage")
    for name in stage_names:
        require(
            check_stage(source, name, folder, snapshots[name], cfg) == report["stages"][name],
            "stage verdict mismatch in terminal report",
        )
    require(
        json.loads(json.dumps(stage_progress(source, stage_names))) == report["ppo_progress"],
        "PPO trajectory comparison differs",
    )
    result = dict(
        verification_passed=True,
        source=source.name,
        protocol=PROTOCOL,
        fresh_seed_verified=spec["seed"],
        initialization="fresh",
        actor_steps=count * 192,
        critic_auxiliary_steps=count * 384,
        stages=stage_names,
        strict_misses=missed,
        intervention_steps=fork_steps,
        source_files=len(spec["source_hashes"]),
        artifacts=artifacts,
        first_batch_raw_error=0.0,
        first_batch_log_probability_error=0.0,
        recovery=recovery,
        journal=journal,
        engineering_pass=report["stages"][stage_names[-1]]["engineering_pass"],
    )
    write_run(
        folder.name,
        config={"source": source.name, "source_report_sha256": sha(source / "report.json")},
        metrics=pd.DataFrame([dict(steps=s) for s in spec["stages"]]),
        report=result,
        seed=spec["seed"],
        scenario_hash=spec["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
        command=f"python -m scripts.audit_v6_joint --source {source.name} --run {folder.name}",
    )
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    with forbid_online_optimization():
        guarded(args.run, audit, run_path(args.source, ROOT / "runs"))


if __name__ == "__main__":
    main()
