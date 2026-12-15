"""Run the registered zero-spill-cost ablation on the campus training host."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from envs import ranked_dispatch
from scripts import train_v64 as baseline
from scripts.v62_power_service import run_on_ac

ROOT = baseline.ROOT
DESIGN = ROOT / "configs/experiments/v64-section34.json"
ORIGINAL_SAMPLE = baseline.sample
ORIGINAL_EVALUATE = baseline.evaluate
REVISED = ranked_dispatch.restart_reservation


def early_reservation(task, slots, rate, needed, *, exact=False):
    # The 4b791cd5 executor used the non-exact restart bound for every protocol.
    return REVISED(task, slots, rate, needed, exact=False)


def executor(seed, window):
    if seed == 0 and window < 152:
        return patch.object(ranked_dispatch, "restart_reservation", early_reservation)
    return nullcontext()


def cost_without_spill(days):
    return float(baseline.outcome(days)["wear_bill"])


def sample(job):
    _, seed, window = job
    with executor(seed, window), patch.object(baseline, "cost", cost_without_spill):
        return ORIGINAL_SAMPLE(job)


def evaluate(job):
    seed = int(os.environ["IDC_ABLATION_SEED"])
    progress = ROOT / "runs" / run_name(seed) / "progress.json"
    cursor = json.loads(progress.read_text())["steps"] // 192 if progress.exists() else 0
    with executor(seed, cursor):
        return ORIGINAL_EVALUATE(job)


def run_name(seed):
    return f"v64_section34_no_spill_s{seed}"


def run(seed):
    design = json.loads(DESIGN.read_text())
    reference = ROOT / "runs" / f"v64_fresh_joint_s{seed}_1m"
    spec = json.loads((reference / "registration.json").read_text())
    for file, expected in spec["code_hashes"].items():
        if baseline.sha(ROOT / file) != expected:
            raise ValueError(f"Changed reference implementation: {file}")
    if spec["seed"] != seed or design["training_spill_sgd_per_kwh"] != 0:
        raise ValueError("Invalid arm")
    if baseline.digest(baseline.training_data()["scenario"]) != spec["expected_scenario_sha"]:
        raise ValueError("Changed training scenario")
    for name, expected in spec["expected_input_sha"].items():
        if baseline.sha(baseline.DATA / f"{name}.json.gz") != expected:
            raise ValueError(f"Changed input: {name}")
    zero = baseline.read_checkpoint(reference / "stage_0.pt")
    torch.manual_seed(seed)
    if baseline.policy_state_hash(baseline.JointActor().state_dict()) != zero["initial_sha"]:
        raise ValueError("Zero-step policy differs from the published seed")
    spec.update(
        run=run_name(seed),
        objective="six-day metered grid bill + battery wear",
        source_binding=baseline.digest(spec),
        design_sha=baseline.sha(DESIGN),
        ablation_code_sha=baseline.sha(Path(__file__)),
        initial_sha=zero["initial_sha"],
        spill_cost_sgd_kwh=0.0,
        early_executor_windows=152 if seed == 0 else 0,
    )
    os.environ["IDC_ABLATION_SEED"] = str(seed)
    with patch.object(baseline, "sample", sample), patch.object(baseline, "evaluate", evaluate):
        baseline.train(ROOT / "runs" / run_name(seed), spec, spec["workers"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--active", action="store_true")
    args = parser.parse_args()
    if ROOT.parent != Path("/srv/idc/training") or sys.platform != "linux":
        raise RuntimeError("The ablation is registered on the campus training host")
    if args.active:
        run(args.seed)
    else:
        run_on_ac(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.train_v64_ablation",
                "--active",
                "--seed",
                str(args.seed),
            ]
        )
