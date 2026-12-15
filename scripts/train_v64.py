"""Campus train-only, fresh joint PPO with paired same-state six-day economic advantages."""

import argparse
import fcntl
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from safe_rl_v2.v64_joint import HEADS, SCHEMA, JointActor, JointController
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.direct_service_windows import NOISE, controlled_rollout, strict
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.train_direct_task_service import publish
from scripts.train_task_opportunity_head import outcome, steps
from scripts.v64_inputs import DATA, HOLD, behavior, load, same_jobs

SPEC = ROOT / "configs/experiments/V6.4.json"


@lru_cache
def training_data():
    return load("train")


@lru_cache
def reference():
    return load("benchmark")


def rollout(actor, window, noise, path, flip=None):
    policy = JointController(actor, noise, nameplate=60, flip=flip)
    return controlled_rollout(
        policy,
        training_data()["scenario"],
        window["dates"],
        window["queue"],
        noise,
        path,
        "v64",
        persist=False,
    )


def cost(ds):
    m = outcome(ds)
    return float(m["wear_bill"] + PRICE_REFERENCE * m["spill_kwh"])


def select(slots, rng, index):
    pools = {h: [] for h in HEADS}
    for i, s in enumerate(slots):
        info = s["reference_controller"]
        if s["bounds"]["battery_controllable"]:
            pools["battery"].append((i, info["battery"]))
        if len(s["active_ids"]):
            pools["gate"].append((i, info["gate"]))
        for r in s["task_decision"]["decisions"]:
            if "law" in r:
                pools["task"].append((i, r))

    # Rotate observable regimes. Never select on the focal action or its outcome.
    def regime(r):
        x = r["features"]
        return 0 if x[5] < 0 else 1 if x[4] > 0.15 else 2 if x[4] < -0.15 else 3

    for n, h in enumerate(HEADS):
        pool = pools[h]
        if pool:
            preferred = [item for item in pool if regime(item[1]) == (index + n) % 4]
            group = preferred or pool
            yield h, *group[int(rng.integers(len(group)))]


def trace_record(s):
    return (
        s["task_step"],
        s["raw"],
        s["reference_controller"]["gate"]["logp"],
        s["reference_controller"]["battery"]["logp"],
        s["charge_kwh"],
        s["discharge_kwh"],
        [(r["id"], r["a_raw"], r["logp"], r["executed"]) for r in s["task_decision"]["decisions"]],
    )


def sample(job):
    weights, seed, index = job
    torch.set_num_threads(1)
    rng = np.random.default_rng([64, seed, index])
    data = training_data()
    offsets = sorted(map(int, data["windows"]))
    off = int(rng.choice(offsets))
    noise = int(rng.integers(1, 10000000))
    actor = JointActor().eval()
    actor.load_state_dict(weights)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        window = data["windows"][str(off)]
        ds = rollout(actor, window, noise, path)
        m = outcome(ds)
        if m["missed"]:
            raise ValueError(f"primary rollout missed a deadline at offset {off}")
        base_cost = cost(ds)
        slots = steps(ds[:4])
        probes = []
        for h, i, r in select(slots, rng, index):
            a = r["a_raw"]
            j = int(rng.choice([k for k in range(len(r["law"])) if k != a]))
            key = r["key"]
            other = rollout(actor, window, noise, path, (r["step"], h, key, j))
            shadow = steps(other[:4])
            if any(
                (s["raw"], s["end_kwh"], s["served"]) != (t["raw"], t["end_kwh"], t["served"])
                for s, t in zip(slots[:i], shadow[:i], strict=True)
            ):
                raise ValueError("branch prefix differs")
            t = shadow[i]
            alt = (
                next(x for x in t["task_decision"]["decisions"] if x["id"] == key)
                if h == "task"
                else t["reference_controller"][h]
            )
            if alt["a_raw"] != j or alt["features"] != r["features"] or alt["law"] != r["law"]:
                raise ValueError("branch raw action or pre-action law differs")
            matched = strict(ds, other)
            probes.append(
                dict(
                    head=h,
                    features=r["features"],
                    indices=r["indices"],
                    law=r["law"],
                    a_raw=a,
                    logp=r["logp"],
                    alternative=j,
                    delta=cost(other) - base_cost,
                    matched=matched,
                    step=r["step"],
                    key=key,
                )
            )
        return dict(
            offset=off,
            noise=noise,
            probes=probes,
            raw_and_execution=[trace_record(s) for s in slots],
        )


def update(actor, optimizer, packs, epochs):
    counts = {}
    for name in HEADS:
        rows = [r for p in packs for r in p["probes"] if r["head"] == name and r["matched"]]
        signal = [r for r in rows if abs(r["delta"]) > 1e-8]
        counts[name] = dict(matched=len(rows), distinct=len(signal))
        if not rows:
            continue
        for epoch in range(epochs):
            loss = []
            for r in rows:
                old = torch.tensor(r["law"])
                new = actor.law(name, r["features"], r["indices"])
                a, b = r["a_raw"], r["alternative"]
                if epoch == 0 and (
                    not torch.allclose(old, new.detach(), rtol=0, atol=1e-5)
                    or abs(old[a].item() - r["logp"]) > 1e-6
                ):
                    raise ValueError("PPO sample differs from the original raw distribution")
                # Primary a~old, alternate b~uniform excluding a. In expectation the
                # symmetric pair is the full categorical action-value policy gradient.
                weight = (len(old) - 1) * old[b].exp() / 2
                adv = torch.tensor([r["delta"], -r["delta"]])
                ratio = (new[[a, b]] - old[[a, b]]).exp()
                loss.append(-weight * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum())
            objective = torch.stack(loss).mean()
            if not torch.isfinite(objective):
                raise FloatingPointError("non-finite PPO loss")
            optimizer.zero_grad()
            objective.backward()
            nnorm = torch.nn.utils.clip_grad_norm_(actor.heads[name].parameters(), 1.0)
            if not torch.isfinite(nnorm):
                raise FloatingPointError("non-finite PPO gradient")
            optimizer.step()
    return counts


def evaluate(job):
    weights, off = job
    torch.set_num_threads(1)
    actor = JointActor().eval()
    actor.load_state_dict(weights)
    ref = reference()[str(off)]
    with TemporaryDirectory() as tmp:
        ds = rollout(actor, ref, NOISE, Path(tmp))
        return dict(
            offset=off,
            matched=same_jobs(ref["signature"], ds),
            current=behavior(ds, ref["masks"]),
            v63=ref["reference"],
        )


def stage_summary(rows, zero, target):
    keys = (
        "bill",
        "wear_bill",
        "spill",
        "high_grid",
        "high_bill",
        "grid",
        "carbon",
        "solar_charge",
        "direct",
        "low",
        "high",
        "work_in_reference_peak",
        "work_in_reference_spill",
        "discharge_in_reference_peak",
        "due",
        "missed",
    )
    sums = {k: sum(r["current"][k] for r in rows) for k in keys}
    v63 = {k: sum(r["v63"][k] for r in rows) for k in keys}
    incident = next(r["current"] for r in rows if r["offset"] == 78)
    checks = {
        k: sums[k] <= v63[k] * (1 + target[k]) for k in ("bill", "high_grid", "spill", "high")
    }
    checks.update(
        low=sums["low"] >= v63["low"] * (1 - target["low"]),
        incident=incident["grid_at_first_day_slot18"] <= target["incident_peak_grid_kwh"],
        delivery=all(r["matched"] for r in rows),
    )
    return dict(
        target_checks=checks,
        target_reached=all(checks.values()),
        matched=sum(r["matched"] for r in rows),
        windows=len(rows),
        totals=sums,
        gap_to_v63={k: sums[k] - v63[k] for k in keys},
        change_since_zero={k: sums[k] - zero[k] for k in keys} if zero else {},
        incident=incident,
    )


def train(folder, spec, workers):
    torch.set_num_threads(1)
    seed = spec["seed"]
    torch.manual_seed(seed)
    actor = JointActor()
    opt = torch.optim.Adam(actor.parameters(), lr=spec["learning_rate"])
    path = folder / "boundary.pt"
    folder.mkdir(exist_ok=True)
    lock = (folder / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binding = digest(spec)
    initial_sha = policy_state_hash(actor.state_dict())
    if (folder / "manifest.json").exists() and json.loads((folder / "manifest.json").read_text())[
        "status"
    ] == "success":
        raise FileExistsError("successful V6.4 run is immutable")
    stages = {math.ceil(s / 192) for s in spec["stage_steps"]}
    history, checks, cursor = [], {}, 0

    def save(file):
        save_checkpoint(
            file,
            dict(
                schema=SCHEMA,
                binding=binding,
                initial_sha=initial_sha,
                actor=actor.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cursor=cursor,
                history=history,
                checks=checks,
            ),
        )

    if path.exists():
        ck = read_checkpoint(path)
        if (
            ck["schema"] != SCHEMA
            or ck["binding"] != binding
            or ck["initial_sha"] != initial_sha
            or digest(json.loads((folder / "registration.json").read_text())) != binding
        ):
            raise ValueError("invalid resume checkpoint or configuration")
        history, checks, cursor = ck["history"], ck["checks"], ck["cursor"]
        if any(sha(folder / h["journal"]) != h["sha"] for h in history):
            raise ValueError("training journal mismatch")
        actor.load_state_dict(ck["actor"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
    else:
        if (folder / "registration.json").exists() and digest(
            json.loads((folder / "registration.json").read_text())
        ) != binding:
            raise ValueError("existing run has another registration")
        atomic_json(folder / "registration.json", spec)
        save(path)

    def report(status, error=None):
        data = dict(steps=cursor * 192, stages=checks, training_windows=cursor)
        if error:
            data["failure"] = error
        publish(folder, spec, status, data, history)

    def checkpoint_stage(pool):
        if cursor not in stages or str(cursor * 192) in checks:
            return
        rows = list(pool.map(evaluate, [(actor.state_dict(), off) for off in HOLD]))
        result = stage_summary(rows, checks.get("0", {}).get("totals"), spec["target"])
        atomic_json(folder / f"replay_{cursor * 192}.json", dict(rows=rows, summary=result))
        checks[str(cursor * 192)] = result
        save(folder / f"stage_{cursor * 192}.pt")
        save(path)
        report("running")

    try:
        report("running")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            checkpoint_stage(pool)
            while cursor < max(stages):
                tick = time.monotonic()
                end = min(cursor + spec["windows_per_batch"], min(s for s in stages if s > cursor))
                before = policy_state_hash(actor.state_dict())
                packs = list(
                    pool.map(sample, [(actor.state_dict(), seed, i) for i in range(cursor, end)])
                )
                counts = update(actor, opt, packs, spec["epochs"])
                journal = folder / f"batch_{end:05}.pt"
                save_checkpoint(
                    journal,
                    dict(
                        schema=SCHEMA,
                        binding=binding,
                        before=before,
                        start=cursor,
                        end=end,
                        packs=packs,
                        counts=counts,
                    ),
                )
                history.append(
                    dict(
                        steps=end * 192,
                        journal=journal.name,
                        sha=sha(journal),
                        seconds=time.monotonic() - tick,
                        after=policy_state_hash(actor.state_dict()),
                        **{f"{h}_signals": counts[h]["distinct"] for h in HEADS},
                    )
                )
                cursor = end
                save(path)
                atomic_json(folder / "progress.json", history[-1])
                print(history[-1], flush=True)
                checkpoint_stage(pool)
        report("success")
        atomic_json(folder / "complete.json", {"steps": cursor * 192, "checkpoint_sha": sha(path)})
    except Exception as e:
        report("failed", repr(e))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", action="store_true")
    args = parser.parse_args()
    if os.name != "posix" or ROOT.parent != Path("/srv/idc/training"):
        raise RuntimeError("use the campus training worktree")
    if not args.active:
        from scripts.v62_power_service import run_on_ac

        return run_on_ac([sys.executable, "-u", "-m", "scripts.train_v64", "--active"])
    spec = json.loads(SPEC.read_text())
    spec.update(
        schema=SCHEMA,
        scenario_hash=digest(training_data()["scenario"]),
        input_hashes={n: sha(DATA / (n + ".json.gz")) for n in ("train", "benchmark")},
        code_hashes={
            n: sha(ROOT / n)
            for n in ("safe_rl_v2/v64_joint.py", "scripts/train_v64.py", "scripts/v64_inputs.py")
        },
    )
    if (
        spec["scenario_hash"] != spec["expected_scenario_sha"]
        or spec["input_hashes"] != spec["expected_input_sha"]
    ):
        raise ValueError("unregistered inputs")
    train(ROOT / "runs" / spec["run"], spec, spec["workers"])


if __name__ == "__main__":
    main()
