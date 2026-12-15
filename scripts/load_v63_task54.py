"""Construct the retained V6.3 task policy with its original storage and server fleet."""

import json

from safe_rl_v2.v63_repair import RepairController, RepairHeads
from scripts.audit_grid_pv_training import sha
from scripts.audit_v63_repair import inputs
from scripts.direct_service_windows import NOISE
from scripts.ranked_train_inputs import ROOT
from scripts.train_v63_repair import warm_source


def load_task54(*, noise=NOISE, sample=False):
    spec = json.loads((ROOT / "configs/experiments/v63-task54.json").read_text())
    folder, actor = warm_source()
    source = json.loads((folder / "registration.json").read_text())
    if (
        sha(folder / "boundary.pt") != spec["reference_actor_sha256"]
        or source["r6_registration_sha"] != spec["r6_registration_sha256"]
        or source["scenario_hash"] != spec["scenario_sha256"]
        or spec["task_checkpoint"] is not None
    ):
        raise ValueError("V6.3 task54 policy registration mismatch")
    return RepairController(
        inputs()[0],
        actor,
        RepairHeads().requires_grad_(False).eval(),
        noise,
        sample=sample,
        **spec["controller"],
    )
