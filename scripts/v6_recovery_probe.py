"""One shadow PPO update from a near-full compute policy, using physical train returns."""

import argparse
import json
import shlex
from pathlib import Path

import pandas as pd
import torch

from evaluation.research_dispatch import ResearchReference
from runs.writer import write_run
from safe_rl_v2.compute_shift_policy import compute_context
from safe_rl_v2.grid_pv_learning import return_targets
from safe_rl_v2.ranked_policy import State
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.v6_joint_ppo import PROTOCOL, JointPPOPolicy, optimizers, update_actor
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.train_economic_repair import summarize
from scripts.train_grid_pv_control import sequence
from scripts.v6_action_credit import measure_action_credit
from scripts.v6_task_value import PROOF, opening, registered

NEAR_FULL = 0.95
EPS = 1e-7


@torch.no_grad()
def compute_law(policy, state):
    return policy.parameters_for(state)[0][:3].double().softmax(0)


@torch.no_grad()
def induce_saturation(policy):
    """Fault injection only on a shadow copy before the first real trajectory is sampled."""
    if not isinstance(policy, JointPPOPolicy):
        raise TypeError("expected a joint PPO policy")
    layer = policy.base.actor[-1]
    layer.weight[:3].zero_()
    layer.bias[:3].copy_(layer.bias.new_tensor([0.02, 0.02, 0.96]).log())
    policy.compute_bias.zero_()
    policy.compute_weights.zero_()


def archived_high_states(r6):
    expected = json.loads(PROOF.read_text())["probe_sha256"]
    states = []
    for off in (0, 8, 16):
        path = r6 / "compute_fit" / f"states_{off}.pt"
        if sha(path) != expected[path.name]:
            raise ValueError("archived common-state probe hash mismatch")
        for row in read_checkpoint(path)["probes"]:
            if row["bucket"] == "high":
                states.append(
                    State(row["obs"], row["tasks"], tuple(row["ids"]), row["past_prices"])
                )
    if not states:
        raise ValueError("missing registered high-opportunity states")
    return states


def select_slots(batch):
    # Pre-action only. Select the two largest visible flexible-work opportunities per day;
    # selection never uses later delivery, returns, or post-update probabilities.
    by_day = [[] for _ in range(4)]
    for i, item in enumerate(batch):
        regime, x = compute_context(item.state)
        if regime == 2 and x[3] > 0 and x[0] > 0:
            by_day[i // 48].append((float(x[0] * x[3]), i))
    return sorted(i for day in by_day for _, i in sorted(day, key=lambda v: (-v[0], v[1]))[:2])


def cheaper_deferral(entry, prob):
    """Choose a matched, physically effective low action before examining the PPO update."""
    if (
        prob[2] < NEAR_FULL
        or entry["sampled_compute"] != 2
        or not entry["physical_compute_opportunity"]
    ):
        return []
    arms = entry.get("compute_at_sampled_battery", [])
    if len(arms) != 3 or entry.get("compute_q") is None:
        return []
    result = []
    for index, arm in enumerate(arms[:2]):
        if not arm["matched"] or arm["q"] <= EPS or arm["wear_bill_delta_sgd"] >= -EPS:
            continue
        if entry["compute_q"][index] <= entry["compute_q"][2] + EPS:
            continue
        units = 0.0
        for shift in arm["rescheduled_tasks"].values():
            if shift["fork_work_delta"] >= -EPS:
                continue
            cheaper = sum(
                max(0.0, s["work_delta"])
                for s in shift["later"]
                if s["price_sgd_per_kwh"] < entry["price_sgd_per_kwh"] - EPS
            )
            units += min(-shift["fork_work_delta"], cheaper)
        if units > EPS:
            result.append(
                dict(
                    action=index,
                    lower_price_displaced_units=units,
                    wear_bill_saving_sgd=-arm["wear_bill_delta_sgd"],
                    carbon_saving_kg=-arm["carbon_delta_kg"],
                )
            )
    return result


def meter(days):
    summary = summarize(days)
    head = [t for d in days[:4] for t in d["action_trace"]]
    high = [t for t in head if t["price_sgd_per_kwh"] >= 0.188]
    return dict(
        purchase_sgd=summary["cost_sgd"],
        wear_bill_sgd=summary["bill_plus_wear_sgd"],
        carbon_kg=summary["carbon_kg"],
        missed=summary["due"] - summary["on_time"],
        due=summary["due"],
        end_kwh=summary["closing_kwh"],
        high_slots=len(high),
        high_work=sum(t["served_deferrable_work"] for t in high),
        high_low_requests=sum(t["raw"][0] < 1 for t in high),
    )


def result_for_slot(choice, before, after, eligible):
    actions = [v["action"] for v in eligible]
    work = before.new_tensor(choice["work_at_fixed_battery"])
    return dict(
        before=before.tolist(),
        after=after.tolist(),
        delta_favorable_probability=float((after - before)[actions].sum()),
        delta_expected_metered_work_at_fixed_battery=float((after - before) @ work),
        physical_work_by_action=work.tolist(),
        measured_deferrals=eligible,
    )


def probe(folder, args):
    source = args.source.resolve()
    if args.checkpoint not in ("fitted", "first_update", "boundary") and not (
        args.checkpoint.startswith("actor_step_") and args.checkpoint[11:].isdigit()
    ):
        raise ValueError("expected a candidate joint-PPO checkpoint")
    reg = json.loads((source / "registration.json").read_text())
    file = source / (args.checkpoint + ".pt")
    file_hash = sha(file)
    ck = read_checkpoint(file)
    if reg["protocol"] != PROTOCOL or ck["schema"] != PROTOCOL or ck["binding"] != digest(reg):
        raise ValueError("unbound candidate checkpoint")
    if json.loads((source / "manifest.json").read_text())["status"] == "success":
        if json.loads((source / "report.json").read_text())["sha256"][file.name] != file_hash:
            raise ValueError("completed source checkpoint hash mismatch")
    for name, expected in reg["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("shadow environment differs from registered code: " + name)
    cfg = reg["config"]
    policy = JointPPOPolicy()
    policy.load_state_dict(ck["policy"], strict=True)
    r6, base_reg, _ = registered("R6")
    if not 0 <= args.offset <= len(base_reg["train_origins"]) - 6:
        raise ValueError("invalid training window")
    dates, queue = opening(r6, base_reg, args.offset)
    high = archived_high_states(r6)
    pre_fraction = sum(float(compute_law(policy, state)[2]) for state in high) / len(high)
    injected = pre_fraction < NEAR_FULL
    opt, _ = optimizers(policy, cfg)
    if injected:
        induce_saturation(policy)
    else:
        opt.load_state_dict(ck["actor_optimizer"])
    stress_fraction = sum(float(compute_law(policy, state)[2]) for state in high) / len(high)
    config = dict(
        source=str(source),
        source_checkpoint=args.checkpoint,
        source_hash=file_hash,
        shadow_start_hash=policy_state_hash(policy.state_dict()),
        source_full_probability=pre_fraction,
        shadow_full_probability=stress_fraction,
        injected=injected,
        optimizer="fresh Adam for induced fault" if injected else "archived Adam",
        selection="two largest visible deferrable opportunities with cheaper time per train day",
        criteria=(
            "same-job cheaper deferral, matched six-day service, lower wear bill "
            "and higher conditional joint return"
        ),
        near_full=NEAR_FULL,
        offset=args.offset,
        opening_sha256=digest(queue),
        dates=dates,
        seed=args.seed,
        primary_steps=192,
        training_updates="one ordinary on-policy batch",
        independent_calendar_test=False,
    )
    atomic_json(folder / "registration.json", config)
    rng = torch.Generator().manual_seed(args.seed)
    rng_state = rng.get_state()
    with forbid_online_optimization():
        head, batch, energy, next_queue = sequence(
            policy, cfg, rng, dates[:4], folder, "shadow_primary", training=True, queue=queue
        )
        tail, *_ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            dates[4:],
            folder,
            "before_settlement",
            energy=energy,
            queue=next_queue,
        )
        before_days = head + tail
        adv, _ = return_targets(batch, cfg, average_signal=ck["average_signal"])
        slots = select_slots(batch)
        credit = measure_action_credit(
            policy,
            cfg,
            dates,
            queue,
            rng_state,
            folder,
            slots=slots,
            expected_batch=batch,
            fixed_battery_controls=True,
            keep_traces=True,
        )
        before = {i: compute_law(policy, batch[i].state) for i in slots}
        eligible = {i: cheaper_deferral(credit[i], before[i]) for i in slots}
        stats = update_actor(
            batch, policy, opt, torch.Generator().set_state(ck["shuffle"]), cfg, adv, credit=credit
        )
        save_checkpoint(
            folder / "shadow_after.pt",
            dict(
                source=file_hash,
                policy=policy.state_dict(),
                schema=PROTOCOL,
                binding=digest(config),
            ),
        )
        entries = {
            i: result_for_slot(credit[i], before[i], compute_law(policy, batch[i].state), g)
            for i, g in eligible.items()
            if g
        }
        after_head, _, e, q = sequence(
            policy,
            cfg,
            torch.Generator().set_state(rng_state),
            dates[:4],
            folder,
            "after_policy",
            queue=queue,
        )
        after_tail, *_ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            dates[4:],
            folder,
            "after_settlement",
            energy=e,
            queue=q,
        )
    actual = compare(before_days, after_head + after_tail)
    report = dict(
        probe=entries,
        slots_examined=slots,
        update=stats,
        measured_opportunities=len(entries),
        common_window_comparison=actual,
        pre=meter(before_days),
        post=meter(after_head + after_tail),
        main_shadow_steps=192,
        additional_settlement_and_post_steps=384,
        counterfactual_steps=json.loads((folder / "credit.json").read_text())["simulated_steps"],
    )
    support = bool(entries) and all(
        r["delta_favorable_probability"] > EPS
        and r["delta_expected_metered_work_at_fixed_battery"] < -EPS
        for r in entries.values()
    )
    report["opportunity_response"] = support
    report["recovery_demonstrated"] = bool(
        support
        and actual["matched"]
        and report["post"]["high_work"] < report["pre"]["high_work"] - EPS
    )
    report["source_unchanged"] = sha(file) == file_hash
    if not report["source_unchanged"]:
        raise ValueError("source training checkpoint changed during single-update shadow probe")
    if not entries:
        report["inconclusive_reason"] = (
            "no pre-registered near-full opening had a matched profitable deferral"
        )
    command = [
        "python",
        "-m",
        "scripts.v6_recovery_probe",
        "--run",
        args.run,
        "--source",
        str(source),
        "--seed",
        str(args.seed),
        "--offset",
        str(args.offset),
        "--checkpoint",
        args.checkpoint,
    ]
    metrics = pd.DataFrame(
        [
            dict(
                slot=i,
                probability_gain=r["delta_favorable_probability"],
                work_change=r["delta_expected_metered_work_at_fixed_battery"],
            )
            for i, r in entries.items()
        ],
        columns=["slot", "probability_gain", "work_change"],
    )
    write_run(
        folder.name,
        config=config,
        metrics=metrics,
        report=report,
        seed=args.seed,
        command=shlex.join(command),
        data_hash=MODEL_SHA,
        scenario_hash=reg["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--checkpoint", default="fitted")
    ap.add_argument("--seed", type=int, default=200041)
    ap.add_argument("--offset", type=int, default=48)
    arguments = ap.parse_args()
    guarded(arguments.run, probe, arguments)
