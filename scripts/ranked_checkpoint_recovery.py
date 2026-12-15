"""Explicit salvage of a self-contained checkpoint with an incomplete old journal.

Never repairs or certifies the missing history. The new segment starts a new
hash chain bound to the original checkpoint, carrying every learning state.
"""

import gzip
import hashlib
import io
import json
import math
import shutil

import torch

from envs.overnight_tasks import PROTOCOL
from scripts.ranked_experiment import make_day_env
from scripts.ranked_v3_short import sha

ORIGINAL_RUNNER_SHA = "cc0d7decd3dee77c74dcf121eb04fa268bbbbd2cf5213ae602fc93b45c0414f8"


def _finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def prepare_recovery(source, folder, binding):
    from scripts.ranked_dispatch_2h import batch_path, extend_chain

    if source.resolve() == folder.resolve():
        raise ValueError("recovery requires a separate directory")
    old = json.loads((source / "registration.json").read_text())
    if old["continuation_source"] not in (ORIGINAL_RUNNER_SHA, binding["continuation_source"]):
        raise ValueError("unknown recovery source code")
    if {k: v for k, v in old.items() if k != "continuation_source"} != {
        k: v for k, v in binding.items() if k != "continuation_source"
    }:
        raise ValueError("recovery would change the registered experiment")
    envelope = torch.load(source / "boundary.pt", weights_only=True, map_location="cpu")
    raw = envelope["payload"]
    if hashlib.sha256(raw).hexdigest() != envelope["sha256"]:
        raise ValueError("recovery checkpoint digest mismatch")
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    cursor = state["cursor"]
    if (
        state["binding"] != old
        or old.get("version") != "v5.3"
        or "sequence_target_kwh" not in old
        or type(cursor) is not int
        or cursor < 1
        or state.get("sequence_closed") is not False
        or not math.isfinite(state["elapsed"])
        or state["elapsed"] <= 0
        or not _finite(state)
    ):
        raise ValueError("incompatible or nonfinite recovery checkpoint")
    steps = [int(v["step"]) for v in state["optimizer"]["state"].values()]
    if not steps or any(s != 16 * cursor for s in steps):
        raise ValueError("incomplete recovery optimizer")
    energy, queue = state["next_start_kwh"], state["next_task_queue"]
    if not 10 <= energy <= 90:
        raise ValueError("invalid recovery battery inventory")
    if (
        queue["protocol"] != PROTOCOL
        or queue["workload_protocol"] != old["workload_protocol"]
        or queue["day_index"] != 4 * cursor
        or queue["next_origin"] != old["train"][4 * cursor % len(old["train"])]
    ):
        raise ValueError("invalid recovery task queue")
    # Exercise the actual next-day task/cohort/execution validators without stepping.
    env = make_day_env(queue["next_origin"], energy, queue)
    try:
        env.reset(seed=0)
    finally:
        env.close()
    for key in ("rng", "shuffle"):
        torch.Generator().set_state(state[key])

    missing, readable = [], dict(batches=0, days=0, steps=0, failures=0, rejections=0)
    chain = old["parent_boundary"]
    for i in range(1, cursor + 1):
        path = batch_path(source, i)
        if not path.exists() or path.stat().st_size == 0:
            missing.append(i)
            continue
        # Nonempty corruption is not silently discarded as a known crash gap.
        with gzip.open(path, "rt") as stream:
            row = json.load(stream)
        if row["stats"]["batch"] != i:
            raise ValueError("recovery history batch mismatch")
        chain = extend_chain(chain, path)
        readable["batches"] += 1
        for k in ("days", "steps", "failures", "rejections"):
            readable[k] += row["stats"][k]
    if not missing and chain != state["journal"]:
        raise ValueError("unexplained recovery journal mismatch")
    if missing and missing != list(range(missing[0], cursor + 1)):
        raise ValueError("recovery gap is not a trailing crash gap")
    parent_sha = sha(source / "boundary.pt")
    receipt = dict(
        protocol="explicit-incomplete-history-recovery-v1",
        source=str(source.resolve()),
        parent_checkpoint_sha256=parent_sha,
        parent_registration_sha256=sha(source / "registration.json"),
        parent_cursor=cursor,
        parent_elapsed=state["elapsed"],
        parent_journal=state["journal"],
        readable_prefix_journal=chain,
        historical_journal_complete=not missing,
        missing_batches=missing,
        readable_history=readable,
        inherited_kwh=energy,
        inherited_queue_sha256=hashlib.sha256(
            json.dumps(queue, sort_keys=True).encode()
        ).hexdigest(),
        source_continuation_sha256=old["continuation_source"],
    )
    # Reuse the exact original pretraining comparisons, with content hashes sealed.
    artifacts = [source / "boundary.pt", source / "registration.json"]
    for stage in ("neutral", "initial"):
        names = [f"{stage}_sequence.json", f"{stage}_closing_tasks.json"]
        names += [f"{stage}_{o:05d}.json" for o in old["evaluation"]]
        artifacts.extend(source / name for name in names)
    receipt["source_artifacts"] = {p.name: sha(p) for p in artifacts}
    for path in artifacts:
        name = (
            "parent_" + path.name
            if path.name in ("boundary.pt", "registration.json")
            else path.name
        )
        dest = folder / name
        if dest.exists():
            if sha(dest) != receipt["source_artifacts"][path.name]:
                raise ValueError("recovery source snapshot changed")
        else:
            shutil.copy2(path, dest)
    binding.update(
        recovery=receipt,
        start_cursor=cursor,
        parent_boundary=parent_sha,
        initialization="resume-complete-state-with-disclosed-history-gap",
    )
    binding["command"] += f" --recover-from {source}"
    state.update(binding=binding, journal=parent_sha)
    return state
