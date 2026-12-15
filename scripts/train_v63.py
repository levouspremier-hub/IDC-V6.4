"""V6.3 seed0 fresh task training, pinned six-day settlement and recoverable batches."""

import argparse
import fcntl
import json
import multiprocessing as mp
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from runs.writer import run_path
from safe_rl_v2.marginal_task_service import MarginalActor
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.direct_service_windows import rollout, setup, strict
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.train_direct_task_service import branch_evidence, publish
from scripts.train_marginal_task_service import choose_probes, pack_window, ppo_update, samples
from scripts.train_task_opportunity_head import outcome

RELEASE = ROOT / "configs/experiments/V6.3.json"
V62 = ROOT.parent / "r62-seed2-final/runs/r62_replica_s2_final"
SPEC = json.loads(RELEASE.read_text())
PANEL = tuple(SPEC["primary_offsets"] + SPEC["additional_offsets"])
FIT = tuple(i for i in range(207) if all(abs(i - j) >= 6 for j in PANEL))
STAGES = SPEC["stage_windows"]
WINDOW = SPEC["steps_per_window"]


def fit_job(index):
    rng = np.random.default_rng([63, SPEC["seed"], index])
    return FIT[int(rng.integers(len(FIT)))], int(rng.integers(10000, 10000000))


def prepare(job):
    index, weights, scratch = job
    off, noise = fit_job(index)
    days = rollout(SPEC["mode"], weights, off, noise, scratch, "sample", sample=True)
    options = samples(days)
    chosen = choose_probes(days, options, [63, index, noise])
    probes = []
    for kind, j in chosen:
        slot, row = options[j]
        variants = [None] * 3
        variants[row["a_raw"]] = dict(matched=strict(days, days), bill=0.0, service_change=0.0)
        probes.append(
            dict(
                index=j,
                kind=kind,
                slot=slot,
                id=row["id"],
                step=row["step"],
                raw=row["a_raw"],
                variants=variants,
            )
        )
    pack = pack_window(options, probes, off, noise, outcome(days)["missed"])
    with (scratch / f"{index}.pkl").open("wb") as f:
        pickle.dump(days, f, protocol=pickle.HIGHEST_PROTOCOL)
    return pack


def fork(job):
    index, probe, action, weights, scratch = job
    off, noise = fit_job(index)
    with (scratch / f"{index}.pkl").open("rb") as f:
        original = pickle.load(f)
    other = rollout(
        SPEC["mode"],
        weights,
        off,
        noise,
        scratch,
        "alternative",
        sample=True,
        flip=(probe["step"], probe["id"], action),
    )
    return branch_evidence(original, other, probe["slot"], probe)


def registration():
    source, _, cfg, _ = setup()
    if sha(V62 / "final.pt") != SPEC["v62_seed2_checkpoint_sha256"]:
        raise ValueError("V6.2 seed2 is not the registered terminal policy")
    return dict(
        **SPEC,
        split="train",
        scenario_hash=digest(cfg),
        fit=list(FIT),
        r6_registration_sha=sha(source / "registration.json"),
        schema="v63-seed0-fresh-ppo-v1",
        code={
            s: sha(ROOT / s)
            for s in (
                "configs/experiments/V6.3.json",
                "scripts/train_v63.py",
                "scripts/report_v63.py",
                "scripts/train_marginal_task_service.py",
                "scripts/direct_service_windows.py",
                "scripts/train_direct_task_service.py",
                "safe_rl_v2/marginal_task_service.py",
                "safe_rl_v2/task_solar_reservation.py",
                "envs/ranked_env.py",
                "idc_model/allocation.py",
                "scripts/train_grid_pv_control.py",
            )
        },
    )


def train(folder, resume=False):
    torch.set_num_threads(1)
    torch.manual_seed(SPEC["seed"])
    spec = registration()
    binding = digest(spec)
    folder.mkdir(exist_ok=resume)
    lock = (folder / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    actor = MarginalActor()
    opt = torch.optim.Adam(actor.parameters(), lr=SPEC["learning_rate"])
    initial = policy_state_hash(actor.state_dict())
    cursor = 0
    history = []

    def save(path):
        save_checkpoint(
            path,
            dict(
                schema=spec["schema"],
                binding=binding,
                cursor=cursor,
                history=history,
                init_sha=initial,
                policy=actor.state_dict(),
                optimizer=opt.state_dict(),
                torch_rng=torch.get_rng_state(),
            ),
        )

    if resume:
        if json.loads((folder / "manifest.json").read_text())["status"] == "success":
            raise FileExistsError("completed run is immutable")
        ck = read_checkpoint(folder / "boundary.pt")
        if (
            ck["schema"] != spec["schema"]
            or ck["binding"] != binding
            or ck["init_sha"] != initial
            or digest(json.loads((folder / "registration.json").read_text())) != binding
        ):
            raise ValueError("resume binding differs from release")
        cursor, history = ck["cursor"], ck["history"]
        if history and (
            history[-1]["cursor"] != cursor
            or history[-1]["journal_sha"] != sha(folder / f"batch_{cursor:04d}.pt")
        ):
            raise ValueError("batch boundary mismatch")
        actor.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
    else:
        atomic_json(folder / "registration.json", spec)
        save(folder / "stage_0.pt")
        save(folder / "boundary.pt")
    if cursor in STAGES and not (folder / f"stage_{cursor * WINDOW}.pt").exists():
        save(folder / f"stage_{cursor * WINDOW}.pt")
    publish(folder, spec, "running", dict(actor_steps=cursor * WINDOW), [])
    try:
        with ProcessPoolExecutor(
            max_workers=spec["workers"], mp_context=mp.get_context("fork")
        ) as pool:
            from scripts.report_v63 import baseline

            if not (folder / "baseline_hashes.json").exists():
                proofs = pool.map(baseline, [(o, folder, V62) for o in PANEL])
                hashes = {k: v for item in proofs for k, v in item.items()}
                atomic_json(folder / "baseline_hashes.json", hashes)
            while cursor < STAGES[-1]:
                started = time.monotonic()
                start = cursor
                end = min(start + spec["windows_per_update"], next(x for x in STAGES if x > start))
                weights = actor.state_dict()
                with TemporaryDirectory(dir=folder, prefix="forks-") as temp:
                    scratch = Path(temp)
                    packs = list(
                        pool.map(prepare, [(i, weights, scratch) for i in range(start, end)])
                    )
                    jobs = [
                        (i, probe, action, weights, scratch)
                        for i, p in zip(range(start, end), packs, strict=True)
                        for probe in p["focal"]
                        for action in range(3)
                        if action != probe["raw"]
                    ]
                    for job, result in zip(jobs, pool.map(fork, jobs), strict=True):
                        job[1]["variants"][job[2]] = result
                before = policy_state_hash(weights)
                stats = ppo_update(actor, opt, packs, probability_space=True)
                if not torch.isfinite(actor.log_weight.exp()).all():
                    raise FloatingPointError("non-finite learned coefficient")
                journal = folder / f"batch_{end:04d}.pt"
                save_checkpoint(
                    journal,
                    dict(
                        binding=binding,
                        before=before,
                        start=start,
                        cursor=end,
                        packs=packs,
                        stats=stats,
                    ),
                )
                cursor = end
                history.append(
                    dict(
                        cursor=cursor,
                        steps=cursor * WINDOW,
                        seconds=time.monotonic() - started,
                        finished_utc=datetime.now(UTC).isoformat(),
                        after=policy_state_hash(actor.state_dict()),
                        journal_sha=sha(journal),
                        weights=actor.log_weight.exp().tolist(),
                        **stats,
                    )
                )
                save(folder / "boundary.pt")
                if cursor in STAGES:
                    save(folder / f"stage_{cursor * WINDOW}.pt")
                atomic_json(folder / "progress.json", history[-1])
        from scripts.report_v63 import evaluate

        report = evaluate(folder, spec)
        publish(
            folder,
            spec,
            "success",
            dict(**report, actor_steps=cursor * WINDOW, checkpoint_sha=sha(folder / "boundary.pt")),
            history,
        )
    except BaseException as exc:
        publish(
            folder, spec, "failed", dict(actor_steps=cursor * WINDOW, failure=repr(exc)), history
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(run_path(args.run, ROOT / "runs"), args.resume)
