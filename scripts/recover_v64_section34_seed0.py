"""Continue the failed zero-spill arm from its last fully committed training batch."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import train_v64 as baseline
from scripts import train_v64_ablation as arm
from scripts.v62_power_service import run_on_ac

ROOT = baseline.ROOT
AMENDMENT = ROOT / "configs/experiments/v64-section34-seed0-recovery.json"
RECOVERY = json.loads(AMENDMENT.read_text())


def result_run_name(seed):
    return RECOVERY["retry_run"] if seed == 0 else arm.run_name(seed)


def read(path):
    return json.loads(path.read_text())


def registration():
    parent = ROOT / "runs" / RECOVERY["parent_run"]
    spec = read(parent / "registration.json")
    manifest = read(parent / "manifest.json")
    if (
        baseline.sha(parent / "registration.json") != RECOVERY["parent_registration_sha"]
        or baseline.sha(parent / "boundary.pt") != RECOVERY["parent_checkpoint_sha"]
        or manifest["status"] != "failed"
        or manifest["failure_classification"] != RECOVERY["parent_failure"]
    ):
        raise ValueError("Seed 0 failure or its recovery boundary differs from registration")
    sources = {
        **spec["code_hashes"],
        "envs/ranked_dispatch.py": RECOVERY["executor_sha"],
        "scripts/train_v64_ablation.py": spec["ablation_code_sha"],
    }
    if any(baseline.sha(ROOT / file) != expected for file, expected in sources.items()):
        raise ValueError("The registered training implementation has changed")
    if (
        baseline.sha(arm.DESIGN) != spec["design_sha"]
        or baseline.digest(baseline.training_data()["scenario"]) != spec["expected_scenario_sha"]
        or any(
            baseline.sha(baseline.DATA / f"{key}.json.gz") != expected
            for key, expected in spec["expected_input_sha"].items()
        )
    ):
        raise ValueError("The registered design, scenario or training inputs have changed")
    return dict(
        spec,
        run=result_run_name(0),
        early_executor_windows=RECOVERY["revised_executor_from_window"],
        parent_binding=baseline.digest(spec),
        recovery=RECOVERY,
        recovery_code_sha=baseline.sha(Path(__file__)),
    )


def prepare():
    spec = registration()
    parent = ROOT / "runs" / RECOVERY["parent_run"]
    target = parent.with_name(spec["run"])
    if target.exists():
        if read(target / "registration.json") != spec:
            raise ValueError("The existing retry has another registration")
        ck = baseline.read_checkpoint(target / "boundary.pt")
        if (
            ck["binding"] != baseline.digest(spec)
            or ck["cursor"] < spec["early_executor_windows"]
            or ck["initial_sha"] != spec["initial_sha"]
        ):
            raise ValueError("The existing retry lost its registered training prefix")
        return target, spec
    ck = baseline.read_checkpoint(parent / "boundary.pt")
    history = ck["history"]
    if (
        ck["schema"] != spec["schema"]
        or ck["binding"] != spec["parent_binding"]
        or ck["cursor"] != spec["early_executor_windows"]
        or ck["initial_sha"] != spec["initial_sha"]
        or history[-1] != read(parent / "progress.json")
        or history[-1]["steps"] != ck["cursor"] * 192
        or baseline.policy_state_hash(ck["actor"]) != history[-1]["after"]
    ):
        raise ValueError("Invalid parent checkpoint")
    # Journal files and historical stages retain their original hashes and binding.
    # Only the new attempt's boundary envelope is bound to the amended registration.
    with TemporaryDirectory(dir=parent.parent, prefix=".seed0-recovery-") as tmp:
        staging = Path(tmp) / target.name
        staging.mkdir()
        for row in history:
            archived = staging / row["journal"]
            shutil.copyfile(parent / row["journal"], archived)
            if baseline.sha(archived) != row["sha"]:
                raise ValueError(f"Corrupt parent journal: {archived.name}")
        for step in ck["checks"]:
            for name in (f"stage_{step}.pt", f"replay_{step}.json"):
                shutil.copyfile(parent / name, staging / name)
        baseline.atomic_json(staging / "registration.json", spec)
        baseline.atomic_json(staging / "progress.json", history[-1])
        baseline.save_checkpoint(staging / "boundary.pt", dict(ck, binding=baseline.digest(spec)))
        staging.rename(target)
    return target, spec


def sample(job):
    if job[1] != 0 or job[2] < RECOVERY["revised_executor_from_window"]:
        raise ValueError("Unexpected window in the seed 0 continuation")
    with patch.object(baseline, "cost", arm.cost_without_spill):
        return arm.ORIGINAL_SAMPLE(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--active", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux" or ROOT.parent != Path("/srv/idc/training"):
        raise RuntimeError("Use the campus training host")
    if args.prepare or args.active:
        target, spec = prepare()
        if args.prepare:
            print(target, flush=True)
        else:
            with patch.object(baseline, "sample", sample):
                baseline.train(target, spec, spec["workers"])
    else:
        run_on_ac([sys.executable, "-u", "-m", "scripts.recover_v64_section34_seed0", "--active"])


if __name__ == "__main__":
    main()
