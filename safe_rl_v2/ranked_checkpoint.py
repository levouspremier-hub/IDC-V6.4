"""Atomic batch boundaries for the joint-action experiment."""

from __future__ import annotations

import hashlib
import io
import os

import torch


def batch_hashes(folder, cursor):
    return [
        hashlib.sha256((folder / f"batch_{i:02}.json").read_bytes()).hexdigest()
        for i in range(1, cursor + 1)
    ]


def load_boundary(path, binding):
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    if (
        set(envelope) != {"schema", "sha256", "payload"}
        or envelope["schema"] != "ranked-boundary-v2"
    ):
        raise ValueError("unversioned or incompatible ranked checkpoint")
    raw = envelope["payload"]
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != envelope["sha256"]:
        raise ValueError("ranked checkpoint content digest mismatch")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if set(state) != {
        "binding",
        "cursor",
        "policy",
        "optimizer",
        "multipliers",
        "rng",
        "shuffle",
        "journal",
    }:
        raise ValueError("incomplete ranked checkpoint")
    c = state["cursor"]
    if state["binding"] != binding or type(c) is not int or not 0 <= c <= 53:
        raise ValueError("checkpoint experiment mismatch")
    if state["journal"] != batch_hashes(path.parent, c):
        raise ValueError("checkpoint journal mismatch")
    if not all(torch.isfinite(v).all() for v in state["policy"].values()):
        raise ValueError("invalid checkpoint policy")
    updates = max((int(entry["step"]) for entry in state["optimizer"]["state"].values()), default=0)
    if updates != 16 * c:
        raise ValueError("optimizer progress differs from batch boundary")
    return state


def write_boundary(path, state):
    state = {**state, "journal": batch_hashes(path.parent, state["cursor"])}
    contents = io.BytesIO()
    torch.save(state, contents)
    raw = contents.getvalue()
    envelope = {
        "schema": "ranked-boundary-v2",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "payload": raw,
    }
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("wb") as stream:
            torch.save(envelope, stream)
            stream.flush()
            os.fsync(stream.fileno())
        load_boundary(temp, state["binding"])
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_study_boundary(path, binding):
    """Read-only reporting supports the six signed-off v1 study artifacts."""
    envelope = torch.load(path, map_location="cpu", weights_only=True)
    if envelope.get("schema") == "ranked-boundary-v2":
        return load_boundary(path, binding)
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    hashes = json.loads(
        (repo / "configs/experiments/ranked_seed0_checkpoint_archive.json").read_text()
    )
    if envelope.get("binding") != binding or hashlib.sha256(
        path.read_bytes()
    ).hexdigest() != hashes.get(path.parent.name):
        raise ValueError("unknown archived study checkpoint")
    return envelope
