"""Measure six-day, train-only action returns on isolated forks of a frozen joint policy."""

import argparse
import hashlib
import json
import shlex
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from evaluation.research_dispatch import ResearchReference
from runs.writer import write_run
from safe_rl_v2.compute_shift_policy import REGIMES, compute_context
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.storage_wait_policy import SERVICE_PROTOCOL, ServiceStorageWaitPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.compute_shift_meters import record_jobs
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import Episode, atomic_json, digest
from scripts.ranked_train_inputs import MODEL_SHA, ROOT, registered
from scripts.storage_wait_study import grid, steps
from scripts.train_economic_repair import summarize
from scripts.train_grid_pv_control import sequence

COMPUTE = (0.0, 0.5, 1.0)
BATTERY = (-1.0, -0.5, 0.0, 0.5, 1.0, -0.75)
INFEASIBLE = ("incomplete R4 trajectory", "R4 periodic physical SOC closure failed")


def conditional_batteries(probabilities, compute, battery, jitter):
    """One common inverse-CDF draw conditional on the battery actually sampled at this slot."""
    if probabilities.shape != (3, 6) or not 0 <= jitter < 1:
        raise ValueError("expected three six-action battery laws and a unit variate")
    if (probabilities < 0).any() or not torch.allclose(
        probabilities.sum(1), torch.ones_like(probabilities[:, 0]), rtol=0, atol=1e-7
    ):
        raise ValueError("invalid conditional battery law")
    probs = probabilities.double()
    width = float(probs[compute, battery])
    if not width > 0:
        raise ValueError("sampled battery action has no probability")
    u = float(probs[compute, :battery].sum()) + jitter * width
    bounds = probs.cumsum(1)
    bounds[:, -1] = 1.0
    index = (bounds <= min(u, float.fromhex("0x1.fffffffffffffp-1"))).sum(1).tolist()
    index[compute] = battery
    return index


def _state_id(state):
    return digest(
        [
            state.obs.tolist(),
            state.tasks.tolist(),
            list(state.ids),
            None if state.past_prices is None else state.past_prices.tolist(),
        ]
    )


def _physical_work(env, action):
    """Instantaneous compute-only contrast, with the same task order and battery request."""
    result = []
    for level in COMPUTE:
        shadow = deepcopy(env, {id(env.policy): env.policy, id(env.trace): [], id(env.buffer): []})
        shadow._v6_instant_probe = True
        raw = action.copy()
        raw[:-1] = level
        shadow.step(raw)
        result.append(shadow.trace[-1]["served_deferrable_work"])
    return result


def _record_choice(env, action, slot, rng_state, expected_batch):
    state, raw, order, lp, _ = env.pending
    if expected_batch is not None:
        t = expected_batch[slot]
        if (
            not torch.equal(raw, t.raw)
            or order != t.order
            or not torch.equal(lp, t.old_logp)
            or _state_id(t.state) != _state_id(state)
        ):
            raise ValueError(f"fork opening differs from primary on-policy transition {slot}")
    c, b = COMPUTE.index(float(raw[0])), BATTERY.index(float(raw[-1]))
    if not torch.equal(raw[:-1], raw[0].expand(20)):
        raise ValueError("joint intervention requires a single shared compute request")
    logits = env.policy.parameters_for(state)[0].double()
    if logits.numel() != 21:
        raise ValueError(
            "joint credit requires three compute and three conditional six-way battery laws"
        )
    jitter_seed = int.from_bytes(
        hashlib.sha256(rng_state.numpy().tobytes() + b"conditional").digest()[:8], "big"
    )
    jitter = float(
        torch.rand((), generator=torch.Generator().manual_seed(jitter_seed), dtype=torch.float64)
    )
    conditional = conditional_batteries(logits[3:].reshape(3, 6).softmax(1), c, b, jitter)
    work = _physical_work(env, action)
    regime, _ = compute_context(state)
    return dict(
        slot=slot,
        sampled_compute=c,
        sampled_battery=b,
        conditional_batteries=conditional,
        state_sha256=_state_id(state),
        order=[state.ids[i] for i in order],
        regime=REGIMES[regime],
        price_sgd_per_kwh=float(state.obs[1]) * 4.5,
        start_kwh=float(env.bess_energy_kWh),
        work_at_fixed_battery=work,
        physical_compute_opportunity=max(work) - min(work) > 1e-7,
    )


def _first_action(step):
    return dict(
        raw_compute=step["raw"][0],
        raw_battery=step["raw"][-1],
        work=step["served_deferrable_work"],
        served_by_id=step["deferrable_by_id"],
        grid_kwh=step["grid_kw"] * 0.5,
        site_kwh=step["idc_kwh"],
        charge_kwh=step["charge_kwh"],
        discharge_kwh=step["discharge_kwh"],
        voluntary_grid_charge_kwh=grid(step)[1],
        end_kwh=step["end_kwh"],
    )


def _task_moves(base, days, slot):
    """Track work displaced at the fork by ID, including its two-day settlement."""
    before = [t for day in base for t in day["action_trace"]]
    after = [t for day in days for t in day["action_trace"]]
    left, right = before[slot]["deferrable_by_id"], after[slot]["deferrable_by_id"]
    moved = {}
    for job in sorted(left.keys() | right.keys()):
        delta = right.get(job, 0.0) - left.get(job, 0.0)
        if abs(delta) <= 1e-7:
            continue
        later = []
        for j, (a, b) in enumerate(
            zip(before[slot + 1 :], after[slot + 1 :], strict=True), slot + 1
        ):
            shift = b["deferrable_by_id"].get(job, 0.0) - a["deferrable_by_id"].get(job, 0.0)
            if abs(shift) > 1e-7:
                later.append(
                    dict(slot=j, work_delta=shift, price_sgd_per_kwh=b["price_sgd_per_kwh"])
                )
        moved[job] = dict(fork_work_delta=delta, later=later)
    return moved


def _outcome(base, days, slot):
    delta = compare(base, days)
    stats = summarize(days)
    point = (
        -BILL_POINTS_PER_SGD * delta["bill_delta"] - CARBON_POINTS_PER_KG * delta["carbon_delta"]
    )
    return dict(
        matched=delta["matched"],
        q=point if delta["matched"] else None,
        purchase_sgd=stats["cost_sgd"],
        wear_sgd=stats["wear_sgd"],
        wear_bill_delta_sgd=delta["bill_delta"],
        carbon_kg=stats["carbon_kg"],
        carbon_delta_kg=delta["carbon_delta"],
        due=stats["due"],
        missed=stats["due"] - stats["on_time"],
        per_task_max_work_delta=delta["per_task_max_work_delta"],
        pending_equal=delta["pending_equal"],
        service_days=stats["service_days"],
        closing_kwh=stats["closing_kwh"],
        first=_first_action(steps(days)[slot]),
        rescheduled_tasks=_task_moves(base, days, slot),
    )


def _complete_values(arms):
    if any(a.get("q") is None for a in arms):
        return None
    return [a["q"] for a in arms]


def _run_days(policy, cfg, dates, opening, energy, rng_state, directory, name, choose):
    with patch.object(Episode, "choose", choose), record_jobs():
        head, _, end_energy, end_queue = sequence(
            policy,
            cfg,
            torch.Generator().set_state(rng_state),
            dates[:4],
            directory,
            name,
            energy=energy,
            queue=opening,
        )
        tail, _, _, _ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            dates[4:],
            directory,
            name + "_settlement",
            energy=end_energy,
            queue=end_queue,
        )
    return head + tail


@torch.no_grad()
def measure_action_credit(
    policy,
    cfg,
    dates,
    opening,
    rng_state,
    folder,
    *,
    slots=None,
    tag="credit",
    expected_batch=None,
    energy=50.0,
    fixed_battery_controls=False,
    keep_traces=False,
):
    """Return separate fork measurements keyed by primary batch index; never collects PPO samples.

    Explicit slots are selected by the trainer before it looks at fork outcomes. With slots=None
    select the first effective surplus, cheap and expensive opportunity (the last needs an
    observable cheaper slot before a flexible deadline). Opening, SOC and RNG must match the
    primary trajectory. All arms, including the sampled-action reference, use independent
    per-slot substreams after the fork even when their future queue lengths diverge.
    """
    calendar = registered()[0]
    if (
        len(dates) != 6
        or len(set(dates)) != 6
        or any(d not in calendar for d in dates)
        or opening["next_origin"] != dates[0]
    ):
        raise ValueError(
            "action credit requires six registered train dates and their carried queue"
        )
    if (
        tuple(map(float, policy.battery_support)) != BATTERY
        or tuple(map(float, policy.compute_support)) != COMPUTE
    ):
        raise ValueError("unexpected joint action support")
    if slots is not None:
        slots = tuple(slots)
        if len(set(slots)) != len(slots) or any(
            type(i) is not int or not 0 <= i < 192 for i in slots
        ):
            raise ValueError("invalid four-day fork slots")
    if expected_batch is not None and len(expected_batch) != 192:
        raise ValueError("incomplete on-policy batch")
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        raise ValueError("invalid receipt name")
    folder = Path(folder)
    receipt = folder / (tag + ".json")
    if receipt.exists():
        raise FileExistsError(receipt)
    start = 48 * opening["day_index"]
    original = Episode.choose
    tape, choices, found = {}, {}, set()

    def capture(env, obs):
        if env.policy is not policy:
            return original(env, obs)
        i = env.task_step - start
        tape[i] = env.rng.get_state()
        raw = original(env, obs)
        if slots is None:
            regime, features = compute_context(env.pending[0])
            if regime in found or regime == 3 or (regime == 2 and features[3] <= 0):
                return raw
        elif i not in slots:
            return raw
        choice = _record_choice(env, raw, i, tape[i], expected_batch)
        if slots is not None or choice["physical_compute_opportunity"]:
            choices[i] = choice
            found.add(REGIMES.index(choice["regime"]))
        return raw

    def fork_choose(slot, c, b):
        # Separate streams at each future slot prevent queue-length changes from consuming
        # variates intended for the next slot. The common reference follows these same streams.
        salt = hashlib.sha256(tape[slot].numpy().tobytes() + b"v6-fork-continuation-v1").digest()

        def intervene(env, obs):
            if env.policy is not policy:
                return original(env, obs)
            i = env.task_step - start
            if i > slot:
                seed_bytes = hashlib.sha256(salt + i.to_bytes(2, "big")).digest()[:8]
                env.rng.manual_seed(int.from_bytes(seed_bytes, "big"))
            action = original(env, obs)
            if i == slot:
                state, old, order, _, values = env.pending
                if (
                    _state_id(state) != choices[i]["state_sha256"]
                    or [state.ids[j] for j in order] != choices[i]["order"]
                ):
                    raise ValueError("fork start state or task order differs from its control")
                raw = old.clone()
                raw[:-1] = COMPUTE[c]
                raw[-1] = BATTERY[b]
                lp = policy.evaluate(state, raw, order)[0]
                env.pending = (state, raw, order, lp, values)
                return raw.numpy()
            return action

        return intervene

    if keep_traces:
        archive = folder / (tag + "_traces")
        archive.mkdir(exist_ok=False)
        scratch = nullcontext(archive)
    else:
        scratch = TemporaryDirectory(dir=folder)
    actual_step = Episode.step
    attempted = dict(primary_replay=0, fork_replay=0, settlement=0, instantaneous_probe=0)
    completed = dict.fromkeys(attempted, 0)
    is_control = True

    def counted_step(env, action):
        if getattr(env, "_v6_instant_probe", False):
            group = "instantaneous_probe"
        elif env.policy is not policy:
            group = "settlement"
        else:
            group = "primary_replay" if is_control else "fork_replay"
        attempted[group] += 1
        result = actual_step(env, action)
        completed[group] += 1
        return result

    with scratch as temp, forbid_online_optimization(), patch.object(Episode, "step", counted_step):
        directory = Path(temp)
        _run_days(policy, cfg, dates, opening, energy, rng_state, directory, "control", capture)
        if set(tape) != set(range(192)) or (slots is not None and set(choices) != set(slots)):
            raise ValueError("incomplete four-day action/noise tape")
        is_control = False
        for i, choice in choices.items():
            c, b = choice["sampled_compute"], choice["sampled_battery"]
            pairs = [(j, k) for j, k in enumerate(choice["conditional_batteries"])]
            pairs.extend((c, k) for k in range(6))
            if fixed_battery_controls:
                pairs.extend((cj, b) for cj in range(3))

            def branch(ci, bi, slot=i):
                return _run_days(
                    policy,
                    cfg,
                    dates,
                    opening,
                    energy,
                    rng_state,
                    directory,
                    f"slot{slot}_c{ci}_b{bi}",
                    fork_choose(slot, ci, bi),
                )

            try:
                reference = branch(c, b)
            except ValueError as exc:
                if str(exc) not in INFEASIBLE:
                    raise
                choice.update(
                    compute_q=None,
                    battery_q=None,
                    compute_arms=[],
                    battery_arms=[],
                    rejection="common-continuation reference: " + str(exc),
                )
                continue
            outcomes = {(c, b): _outcome(reference, reference, i)}
            for ci, bi in dict.fromkeys(pairs):
                if (ci, bi) in outcomes:
                    continue
                try:
                    days = branch(ci, bi)
                except ValueError as exc:
                    if str(exc) not in INFEASIBLE:
                        raise
                    outcomes[ci, bi] = dict(matched=False, q=None, rejection=str(exc))
                    continue
                outcomes[ci, bi] = _outcome(reference, days, i)
            compute = [outcomes[cj, bj] for cj, bj in enumerate(choice["conditional_batteries"])]
            battery = [outcomes[c, bj] for bj in range(6)]
            choice.update(
                compute_q=_complete_values(compute),
                battery_q=_complete_values(battery),
                compute_arms=compute,
                battery_arms=battery,
            )
            if fixed_battery_controls:
                choice["compute_at_sampled_battery"] = [outcomes[cj, b] for cj in range(3)]
    atomic_json(
        receipt,
        dict(
            dates=list(dates),
            energy=energy,
            queue_sha256=digest(opening),
            primary_rng_sha256=hashlib.sha256(rng_state.numpy().tobytes()).hexdigest(),
            continuation="v6-fork-continuation-v1: independent per-slot, shared across all arms",
            states=choices,
            simulated_steps=sum(completed.values()),
            attempted_steps=attempted,
            completed_steps=completed,
            trace_sha256={f.name: sha(f) for f in sorted(directory.glob("*.json.gz"))}
            if keep_traces
            else {},
        ),
    )
    return choices


def archived_study(folder, args):
    source = args.source.resolve()
    reg = json.loads((source / "registration.json").read_text())
    report = json.loads((source / "report.json").read_text())
    audit = source.with_name(source.name + "_audit") / "report.json"
    if not json.loads(audit.read_text())["verification_passed"]:
        raise ValueError("archive did not pass independent verification")
    if args.checkpoint not in (
        "initialization",
        "fitted",
        "first_update",
        "boundary",
        "actor_step_100032",
        "actor_step_250176",
        "actor_step_500160",
        "actor_step_750144",
    ):
        raise ValueError("unsupported archived checkpoint")
    path = source / (args.checkpoint + ".pt")
    ck = read_checkpoint(path)
    if (
        sha(path) != report["sha256"][path.name]
        or ck["binding"] != digest(reg)
        or ck["schema"] != reg["protocol"]
    ):
        raise ValueError("checkpoint or archive registration mismatch")
    if ck["schema"] == SERVICE_PROTOCOL:
        policy = ServiceStorageWaitPolicy()
    else:
        from scripts.fit_v61_dispatch import PROTOCOL, new_policy

        if ck["schema"] != PROTOCOL:
            raise ValueError("expected archived v6.0/v6.1 protocol")
        policy = new_policy(reg["train_origins"])
    policy.load_state_dict(ck["policy"], strict=True)
    if not 0 <= args.offset <= len(reg["train_origins"]) - 6:
        raise ValueError("offset outside frozen six-day train windows")
    dates = reg["train_origins"][args.offset : args.offset + 6]
    if args.offset:
        batch, index = divmod(args.offset - 1, 4)
        queue_file = source / f"batch_{batch + 1:03}.json.gz"
        if sha(queue_file) != report["sha256"][queue_file.name]:
            raise ValueError("source queue trace hash mismatch")
        queue = traces(queue_file)[index]["next_task_queue"]
    else:
        queue = mixed_queue(dates[0])
    if queue["day_index"] != args.offset:
        raise ValueError("wrong opening queue")
    config = dict(
        source=str(source),
        checkpoint_sha256=sha(path),
        audit_sha256=sha(audit),
        opening_sha256=digest(queue),
        dates=dates,
        seed=args.seed,
        slots=args.slots,
        automatic_selection="first effective cheap, surplus, expensive-with-visible-cheaper-slot",
    )
    data = measure_action_credit(
        policy.eval(),
        reg["config"],
        dates,
        queue,
        torch.Generator().manual_seed(args.seed).get_state(),
        folder,
        slots=args.slots,
        fixed_battery_controls=True,
        keep_traces=True,
    )
    metrics = [
        dict(
            slot=i,
            regime=r["regime"],
            compute_complete=r["compute_q"] is not None,
            battery_complete=r["battery_q"] is not None,
        )
        for i, r in data.items()
    ]
    command = [
        "python",
        "-m",
        "scripts.v6_action_credit",
        "--source",
        str(source),
        "--checkpoint",
        args.checkpoint,
        "--seed",
        str(args.seed),
        "--offset",
        str(args.offset),
        "--run",
        args.run,
    ]
    if args.slots:
        command += ["--slots", *map(str, args.slots)]
    write_run(
        folder.name,
        config=config,
        metrics=pd.DataFrame(metrics),
        report=dict(states=data),
        seed=args.seed,
        command=shlex.join(command),
        data_hash=MODEL_SHA,
        scenario_hash=reg["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", default="boundary")
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--slots", type=int, nargs="+")
    parser.add_argument("--run", required=True)
    options = parser.parse_args()
    guarded(options.run, archived_study, options)
