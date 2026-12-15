"""Freeze train-only scenario inputs, each bound to the audited seed-0 trajectory."""

import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path

import torch

from scenario.env_injection import _provenance_hash, build_verified_formal_env_injection
from scripts.calibrate_training_config import start_for_origin

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/ranked_train_inputs"
SOURCE = ROOT / "runs/seed0_results_assessment_20261110/source"
MODEL_SHA = "6bdddf02300e355b54028c70a5309abccaf2366fe5f8e4d879e6cf87ff98c458"


@lru_cache(maxsize=1)
def registered():
    path = SOURCE / "checkpoint_final.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("unexpected training source")
    state = torch.load(path, weights_only=True, map_location="cpu")["state"]
    return state["origins"][:212], state["origin_provenance"], state["frozen_config"]


def load_input(origin):
    if origin not in registered()[0]:
        raise ValueError("unregistered train date")
    path = CACHE / f"{origin}.pkl"
    if path.exists():
        inj = pickle.loads(path.read_bytes())
    else:
        inj = build_verified_formal_env_injection(
            "train", start=start_for_origin(origin), horizon=48, forecast_cutoff=48
        )
    if (
        inj.split != "train"
        or inj.local_origin != origin
        or _provenance_hash(inj) != inj.provenance_hash
        or inj.provenance_hash != registered()[1][str(origin)]
    ):
        raise ValueError(f"train scenario mismatch: {origin}")
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(pickle.dumps(inj))
        temp.replace(path)
    return inj


if __name__ == "__main__":
    for origin in registered()[0]:
        load_input(origin)
