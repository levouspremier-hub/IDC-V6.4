"""Short train-only PPO experiment, frozen phase-53 battery and dispatch."""

import argparse
import fcntl
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from runs.writer import run_path
from safe_rl_v2.task_price_head import SolarTaskHead, TaskPriceHead
from safe_rl_v2.v63_repair import RepairHeads
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.train_direct_task_service import publish
from scripts.train_v63 import PANEL
from scripts.train_v63_repair import config, evidence, update

HELD = sorted(set(PANEL) | {6, 78, 144, 158, 18, 98, 171, 185, 24, 84, 104, 191, 36, 115})
FIT = [i for i in range(207) if all(abs(i - j) >= 6 for j in HELD)]
SCHEMA = "v63-phase53-task-only-ppo-54"


def schedule(long_run):
    rng = np.random.default_rng(54)
    # Repeat the registered 3,072-step experiment exactly at the start of both runs.
    dates = rng.choice(FIT, 16, replace=False).tolist()
    noise = rng.integers(10000, 9999999, 16).tolist()
    held = sorted(set(HELD) | ({30} if long_run else set()))
    sizes = [4] * 4
    stages = []
    if long_run:
        eligible = [i for i in FIT if all(abs(i - j) >= 6 for j in held)]
        sizes = [4] * 129 + [5]
        for _ in range(16, sum(sizes), len(eligible)):
            dates.extend(rng.permutation(eligible).tolist()[: sum(sizes) - len(dates)])
        noise.extend(rng.integers(10000, 9999999, len(dates) - len(noise)).tolist())
        stages = [1, 4, 33, 65, 98, 130]
    return dates, noise, held, sizes, stages


def train(folder, resume, shared=False, solar=False, long_run=False):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    parent = config()
    if long_run and not solar:
        raise ValueError("the registered 100k run uses the retained solar reservation policy")
    dates, noise, held, sizes, stages = schedule(long_run)
    spec = dict(
        schema=SCHEMA,
        seed=0,
        head="solar-budget" if solar else "shared-economic" if shared else "per-grade",
        objective="six-day purchase plus battery throughput wear",
        spill_value_sgd_kwh=PRICE_REFERENCE if solar else 0.0,
        scenario_hash=parent["scenario_hash"],
        r6=parent["r6_registration_sha"],
        actor=parent["source_sha"],
        code=dict(
            parent["code"],
            **{
                name: sha(ROOT / name)
                for name in (
                    "scripts/train_task54.py",
                    "safe_rl_v2/task_price_head.py",
                    "safe_rl_v2/task_solar_reservation.py",
                )
            },
        ),
        held=held,
        fit=dates,
        noise=noise,
        steps_per_batch=768,
        batches=len(sizes),
        placement_preview=False,
        storage="frozen phase53",
        lr=0.025,
    )
    if long_run:
        release = ROOT / "configs/experiments/v63-task54.json"
        retained = json.loads(release.read_text())
        if (
            retained["task_checkpoint"] is not None
            or retained["reference_actor_sha256"] != spec["actor"]
            or retained["scenario_sha256"] != spec["scenario_hash"]
            or retained["r6_registration_sha256"] != spec["r6"]
            or retained["controller"]
            != dict(preview=False, group_budget=True, stock_value=True, reserve_solar_work=True)
        ):
            raise ValueError("registered zero-update starting policy changed")
        spec.update(
            requested_steps=100000,
            primary_steps=sum(sizes) * 192,
            batch_windows=sizes,
            stage_batches=stages,
            retained_sha=sha(release),
        )
    binding = digest(spec)
    folder.mkdir(exist_ok=resume)
    lock = (folder / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = folder / "boundary.pt"
    heads = SolarTaskHead() if solar else TaskPriceHead() if shared else RepairHeads()
    heads.battery.requires_grad_(False)
    opt = torch.optim.Adam([p for p in heads.parameters() if p.requires_grad], lr=spec["lr"])
    history = []
    if resume:
        saved = read_checkpoint(path)
        manifest_path = folder / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text())["status"] == "success":
            raise ValueError("completed run is immutable")
        if (
            saved["binding"] != binding
            or saved["schema"] != SCHEMA
            or saved["batch"] != len(saved["history"])
            or saved["batch"] > len(sizes)
            or saved["binding"] != digest(json.loads((folder / "registration.json").read_text()))
        ):
            raise ValueError("foreign or already complete task checkpoint")
        heads.load_state_dict(saved["policy"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["generator"])
        history = saved["history"]
        if any(
            sha(folder / r["journal"]) != r["sha"]
            or ("stage" in r and sha(folder / r["stage"]) != r["stage_sha"])
            for r in history
        ):
            raise ValueError("task batch receipt changed")
    else:
        atomic_json(folder / "registration.json", spec)

    def checkpoint(destination):
        save_checkpoint(
            destination,
            dict(
                schema=SCHEMA,
                binding=binding,
                policy=heads.state_dict(),
                optimizer=opt.state_dict(),
                generator=torch.get_rng_state(),
                history=history,
                batch=len(history),
            ),
        )

    if not resume:
        checkpoint(path)
    try:
        publish(folder, spec, "running", dict(batches=len(history)), history)
        with ProcessPoolExecutor(max_workers=max(sizes)) as pool:
            for batch in range(len(history), len(sizes)):
                started = time.monotonic()
                start = sum(sizes[:batch])
                end = start + sizes[batch]
                jobs = [
                    (heads.state_dict(), "task", dates[i], spec["noise"][i], folder, True)
                    for i in range(start, end)
                ]
                packs = list(
                    pool.map(
                        partial(evidence, preview=False, spill_value=spec["spill_value_sgd_kwh"]),
                        jobs,
                    )
                )
                journal = f"batch_{batch + 1}.pt"
                save_checkpoint(
                    folder / journal,
                    dict(schema=SCHEMA, binding=binding, before=heads.state_dict(), packs=packs),
                )
                count = update(heads, opt, packs, "task")["task"]
                if heads.battery.count_nonzero():
                    raise RuntimeError("frozen battery changed")
                history.append(
                    dict(
                        batch=batch + 1,
                        steps=end * 192,
                        elapsed_seconds=time.monotonic() - started,
                        matched_probes=count,
                        journal=journal,
                        sha=sha(folder / journal),
                    )
                )
                if batch + 1 in stages:
                    stage = folder / f"stage_{end * 192}.pt"
                    checkpoint(stage)
                    history[-1].update(stage=stage.name, stage_sha=sha(stage))
                checkpoint(path)
                publish(folder, spec, "running", dict(batches=len(history)), history)
                print(history[-1], flush=True)
        publish(folder, spec, "success", dict(history=history, checkpoint_sha=sha(path)), history)
    except BaseException as exc:
        publish(folder, spec, "failed", dict(failure=str(exc)), history)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, choices=(3072, 100000), default=3072)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--shared", action="store_true")
    choice.add_argument("--solar", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux" or not str(ROOT).startswith("/srv/idc/training/"):
        parser.error("training requires the registered campus host")
    train(
        run_path(args.run, ROOT / "runs"),
        args.resume,
        args.shared,
        args.solar,
        args.steps == 100000,
    )
