"""Short, train-calendar PPO using settled same-job alternative bills on the campus host."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from evaluation.solar_accounting import readings
from runs.writer import run_path
from safe_rl_v2.marginal_task_service import SCHEMA, MarginalActor
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.direct_service_windows import HOLD, NOISE, TRAIN, paired, rollout, setup, strict
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.train_direct_task_service import acceptance, branch_evidence, publish
from scripts.train_task_opportunity_head import outcome, steps

# Sorted calendar is fixed before training. Six-day windows exclude all panel/monitor dates.
MONITOR = (18, 98)
FIT = (6, 25, 32, 40, 48, 56, 63, 79, 86, 105, 112, 120, 128, 159, 171, 186)
SEED = 0
PER_BATCH = 4
WORKERS = 4
SOURCE = ROOT.parent / "task-service46-train/runs/direct_task46_s0"


def samples(days):
    return [
        (i, r)
        for i, s in enumerate(steps(days[:4]))
        for r in s["task_decision"]["decisions"]
        if "law" in r
    ]


def train_window(job):
    off, weights, folder = job
    if off not in FIT or off not in TRAIN:
        raise ValueError("outside fitting calendar")
    noise = 482000 + off

    def go(flip=None):
        return rollout("marginal", weights, off, noise, folder, "fit", sample=True, flip=flip)

    days = go()
    options = samples(days)
    focal = []
    for key, index in choose_probes(days, options, [SEED, off]):
        i, row = options[index]
        variants = []
        for action in range(3):
            if action == row["a_raw"]:
                variants.append(dict(matched=strict(days, days), bill=0.0, service_change=0.0))
            else:
                other = go((row["step"], row["id"], action))
                variants.append(branch_evidence(days, other, i, row))
        focal.append(dict(index=index, kind=key, slot=i, id=row["id"], variants=variants))
    return pack_window(options, focal, off, noise, outcome(days)["missed"])


def choose_probes(days, options, random_key):
    meter = readings(days)
    rng = np.random.default_rng(random_key)
    # Disjoint strata and distinct jobs/slots. Meter data selects probes only after sampling.
    pools = {}
    for index, (i, r) in enumerate(options):
        if len(r["law"]) != 3:
            continue
        if meter["spill"][i] > 1e-7:
            key = "spill"
        elif meter["grid"][i] > 1e-7:
            key = "cheap_grid" if meter["low"][i] else "other_grid"
        else:
            key = "storage"
        pools.setdefault(key, []).append(index)
    return [(key, int(rng.choice(indices))) for key, indices in pools.items()]


def pack_window(options, focal, off, noise, missed):
    n = len(options)
    x = torch.zeros(n, 3, 3)
    mask = torch.zeros(n, 3, dtype=torch.bool)
    law = torch.zeros(n, 3)
    raw = torch.empty(n, dtype=torch.long)
    identity = []
    for j, (_, r) in enumerate(options):
        count = len(r["law"])
        mask[j, :count] = True
        x[j, :count] = torch.tensor(r["features"])
        law[j, :count] = torch.tensor(r["law"])
        raw[j] = r["a_raw"]
        identity.append((r["step"], int(r["id"]), r["requested"], r["executed"], r["logp"]))
    return dict(
        x=x,
        mask=mask,
        old=law,
        raw=raw,
        identity=identity,
        focal=focal,
        off=off,
        noise=noise,
        missed=missed,
    )


def ppo_update(actor, optimizer, packs, *, probability_space=False):
    x, mask, old, raw = (torch.cat([p[k] for p in packs]) for k in ("x", "mask", "old", "raw"))

    def current():
        return actor(x).masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0.0)

    with torch.no_grad():
        before = current()
        error = float((before - old).abs().max())
        recorded = torch.tensor([r[-1] for p in packs for r in p["identity"]])
        if error > 2e-5 or not torch.allclose(
            before.gather(1, raw[:, None]).flatten(), recorded, atol=2e-5
        ):
            raise ValueError("raw conditional probabilities changed")
    probs = old.exp() * mask
    # Dense forecast estimates provide a weak physical prior. True same-job
    # differences are in cents and enter a separate, equally weighted stratum.
    estimate = x.sum(-1) * 100
    target = []
    indices = []
    offset = 0
    for pack in packs:
        for probe in pack["focal"]:
            variants = probe["variants"]
            if all(v["matched"] for v in variants):
                indices.append(offset + probe["index"])
                target.append([-100 * v["bill"] for v in variants])
        offset += len(pack["raw"])
    if not target:
        raise ValueError("no same-delivery alternative prices")

    def centered(value, probability):
        return value - (value * probability).sum(-1, keepdim=True)

    estimated_adv = centered(estimate, probs)
    settled_adv = centered(torch.tensor(target, dtype=x.dtype), probs[indices])

    def clipped(ratio, p, advantage):
        return (
            torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            .mul(p)
            .sum(-1)
            .mean()
        )

    for _ in range(8):
        if probability_space:
            # p_old * clip(p_new / p_old) evaluated without overflowing rare-action ratios.
            prob = current().exp() * mask
            bounded = torch.minimum(torch.maximum(prob, 0.8 * probs), 1.2 * probs)

            def expectation(q, clipped_q, advantage):
                return torch.minimum(q * advantage, clipped_q * advantage).sum(-1).mean()

            score = expectation(prob[indices], bounded[indices], settled_adv)
            prior = expectation(prob, bounded, estimated_adv)
        else:
            ratio = (current() - old).exp()
            score = clipped(ratio[indices], probs[indices], settled_adv)
            prior = clipped(ratio, probs, estimated_adv)
        loss = -score - 0.10 * prior
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
    return dict(
        decisions=len(raw),
        eligible_probes=len(indices),
        probes=sum(len(p["focal"]) for p in packs),
        raw_error=error,
        missed=sum(p["missed"] for p in packs),
    )


def inspect_window(job):
    off, weights, folder, old_weights = job
    final = rollout("marginal", weights, off, NOISE, folder, "candidate_" + str(off), persist=True)
    refs = {name: rollout(name, None, off, NOISE, folder, name) for name in ("r6", "strong")}
    refs["initial"] = rollout("marginal", MarginalActor().state_dict(), off, NOISE, folder, "prior")
    refs["previous"] = rollout("actor", old_weights, off, NOISE, folder, "old")
    base = refs["previous"]
    tape = {s["task_step"]: s["raw"][-1] for s in steps(base[:4])}
    locked = rollout("marginal", weights, off, NOISE, folder, "locked", tape=tape)

    def compare(ref, cand):
        row, _ = paired(ref, cand)
        a, b = readings(ref), readings(cand)
        high = np.zeros((6, 48), dtype=bool)
        np.put_along_axis(
            high, np.argsort(a["price"].reshape(-1, 48), kind="stable")[:, -12:], True, axis=1
        )
        high_grid = high.ravel() & (a["grid"] > 1e-7)
        return {
            **row,
            "spill_saved": float((a["spill"] - b["spill"]).sum()),
            "grid_saved": float((a["grid"] - b["grid"]).sum()),
            "high_grid_work_delta": float((b["work"] - a["work"])[high_grid].sum()),
        }

    comparisons = {name: compare(ref, final) for name, ref in refs.items()}
    comparisons["locked_previous"] = compare(base, locked)
    histogram = np.bincount(
        [r["a_raw"] for _, r in samples(final) if len(r["law"]) == 3], minlength=3
    )
    return dict(
        offset=off,
        comparisons=comparisons,
        actions=histogram.tolist(),
        bill=float(outcome(final)["bill"]),
    )


def run(folder):
    if not SOURCE.is_dir() or not (ROOT.parent / "v62-power19").is_dir():
        raise RuntimeError("campus archive and training host required")
    if any(off not in TRAIN or min(abs(off - d) for d in MONITOR) < 6 for off in FIT):
        raise ValueError("fit and held-out calendars overlap")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    _, _, cfg, _ = setup()
    source_hash = json.loads((SOURCE / "report.json").read_text())["checkpoint_sha"]
    if sha(SOURCE / "boundary.pt") != source_hash:
        raise ValueError("previous final seed0 changed")
    old = read_checkpoint(SOURCE / "boundary.pt")["policy"]
    spec = dict(
        seed=SEED,
        schema=SCHEMA,
        scenario_hash=digest(cfg),
        split="train",
        fit=list(FIT),
        hold=list(HOLD),
        development=list(MONITOR),
        previous_sha=source_hash,
        code={
            s: sha(ROOT / s)
            for s in (
                "scripts/train_marginal_task_service.py",
                "safe_rl_v2/marginal_task_service.py",
                "scripts/direct_service_windows.py",
                "envs/ranked_env.py",
                "idc_model/allocation.py",
                "scripts/train_direct_task_service.py",
            )
        },
    )
    folder.mkdir(exist_ok=False, parents=True)
    atomic_json(folder / "registration.json", spec)
    actor = MarginalActor()
    opt = torch.optim.Adam(actor.parameters(), lr=0.025)
    history = []

    def save(path):
        save_checkpoint(
            path,
            dict(
                schema=SCHEMA,
                binding=digest(spec),
                policy=actor.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cursor=len(history) * PER_BATCH,
                history=history,
            ),
        )

    save(folder / "initial.pt")
    publish(folder, spec, "running", dict(steps=0), [])
    try:
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("fork")) as pool:
            for start in range(0, len(FIT), PER_BATCH):
                jobs = [(o, actor.state_dict(), folder) for o in FIT[start : start + PER_BATCH]]
                packs = list(pool.map(train_window, jobs))
                journal = folder / f"batch_{start:02d}.pt"
                save_checkpoint(
                    journal,
                    dict(
                        schema=SCHEMA, binding=digest(spec), before=actor.state_dict(), packs=packs
                    ),
                )
                stats = ppo_update(actor, opt, packs)
                history.append(
                    dict(
                        **stats,
                        batch=start,
                        journal=sha(journal),
                        weight=actor.log_weight.exp().tolist(),
                    )
                )
                save(folder / "boundary.pt")
                atomic_json(folder / "progress.json", history)
            panel = list(
                pool.map(inspect_window, [(o, actor.state_dict(), folder, old) for o in HOLD])
            )
        result = acceptance(panel)
        strict_all = all(all(p["matched"] for p in r["comparisons"].values()) for r in panel)
        solar_gain = sum(r["comparisons"]["previous"]["spill_saved"] for r in panel)
        result["criteria"].update(
            previous_delivery=strict_all, less_spill_than_previous=solar_gain > 1e-7
        )
        result["passed"] = all(bool(x) for x in result["criteria"].values())
        atomic_json(folder / "panel.json", panel)
        publish(
            folder,
            spec,
            "success",
            dict(
                acceptance=result,
                windows=panel,
                history=history,
                steps=192 * len(FIT),
                checkpoint_sha=sha(folder / "boundary.pt"),
            ),
            history,
        )
    except BaseException as exc:
        publish(folder, spec, "failed", dict(failure=repr(exc), history=history), history)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    run(run_path(ap.parse_args().run, ROOT / "runs"))
