"""Pure rejection checks for a complete training checkpoint boundary.

Validation finishes on disposable objects before the caller's live state is loaded.
This checks recorded state consistency; journal binding is checked by the run entrypoint.
"""
from __future__ import annotations

import copy
import hashlib

import torch


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"resume {name} must be an integer >= {minimum}")
    return value


def _tensor(value, reference, name, *, nonnegative=False):
    if (not torch.is_tensor(value) or value.shape != reference.shape
            or value.dtype != reference.dtype or value.layout != torch.strided
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"resume {name} tensor shape/dtype/finite values mismatch")
    if nonnegative and bool((value < 0).any()):
        raise ValueError(f"resume {name} must be nonnegative")


def validate_resume_state(state, *, config, policy, optimizer, lagrangian):
    """Reject malformed cursor, sources and model state without touching live objects."""
    from safe_rl_v2.formal_train_loop import (
        REPO_ROOT,
        build_optimizer,
        config_provenance_summary,
        train_env_seeds,
        training_source_ledger,
    )

    sampling = config["training"]["sampling"]
    episodes = _integer(sampling["episodes_per_batch"], "episodes_per_batch", minimum=1)
    horizon = _integer(sampling["horizon"], "horizon", minimum=1)
    epochs = _integer(sampling["epochs_per_batch"], "epochs_per_batch", minimum=1)
    minibatches = _integer(sampling["minibatches_per_epoch"], "minibatches", minimum=1)
    minibatch_size = _integer(sampling["minibatch_size"], "minibatch_size", minimum=1)
    if episodes * horizon != minibatches * minibatch_size:
        raise ValueError("resume frozen batch dimensions are inconsistent")
    origins = state["origins"]
    if (not isinstance(origins, list) or not origins or len(origins) % episodes
            or any(type(o) is not int or o < 0 for o in origins)):
        raise ValueError("resume origins must be a complete ordered batch schedule")
    cursor = _integer(state["next_batch_index"], "next_batch_index")
    if cursor > len(origins) // episodes:
        raise ValueError("resume cursor exceeds the schedule")
    if (_integer(state["episodes_per_batch"], "episodes_per_batch") != episodes
            or _integer(state["steps_per_episode"], "steps_per_episode") != horizon
            or state["config_summary"] != config_provenance_summary(config)):
        raise ValueError("resume sampling/config summary mismatch")

    provenance = state["origin_provenance"]
    expected_origins = {str(o) for o in origins[:cursor * episodes]}
    if not isinstance(provenance, dict) or set(provenance) != expected_origins:
        raise ValueError("resume provenance does not match completed origins")
    for value in provenance.values():
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("resume invalid origin provenance hash")
    ledger = state["source_ledger"]
    if not isinstance(ledger, dict):
        raise ValueError("resume source ledger must be an object")
    seed = _integer(ledger["master_seed"], "master_seed")
    env_seeds = ledger["env_seeds"]
    expected_seeds = train_env_seeds(config, master_seed=seed)
    if (not isinstance(env_seeds, dict) or env_seeds != expected_seeds
            or any(type(value) is not int for value in env_seeds.values())):
        raise ValueError("resume environment seed ledger mismatch")
    expected_ledger = (training_source_ledger({int(k): v for k, v in provenance.items()})
                       if provenance else {
                           "dependency_lock_hash": hashlib.sha256(
                               (REPO_ROOT / "uv.lock").read_bytes()).hexdigest(),
                           "data_hash": None, "scenario_hash": None})
    expected_ledger.update(master_seed=seed, env_seeds=expected_seeds)
    if ledger != expected_ledger:
        raise ValueError("resume dependency/data/scenario source ledger mismatch")

    weights = state["policy"]
    reference_weights = policy.state_dict()
    if not isinstance(weights, dict) or weights.keys() != reference_weights.keys():
        raise ValueError("resume policy parameter names mismatch")
    for name, reference in reference_weights.items():
        _tensor(weights[name], reference, f"policy.{name}")

    incoming = state["optimizer"]
    expected_groups = build_optimizer(config, policy).state_dict()["param_groups"]
    if (not isinstance(incoming, dict) or set(incoming) != {"state", "param_groups"}
            or incoming["param_groups"] != expected_groups
            or optimizer.state_dict()["param_groups"] != expected_groups):
        raise ValueError("resume Adam parameter groups/hyperparameters mismatch")
    parameters = list(policy.parameters())
    parameter_ids = [i for group in expected_groups for i in group["params"]]
    adam = incoming["state"]
    expected_ids = set(parameter_ids) if cursor else set()
    if (not isinstance(adam, dict) or set(adam) != expected_ids
            or any(type(i) is not int for i in adam)):
        raise ValueError("resume Adam state must contain every expected parameter")
    expected_steps = cursor * epochs * minibatches
    for i, parameter in zip(parameter_ids, parameters, strict=True):
        if not cursor:
            break
        entry = adam[i]
        if not isinstance(entry, dict) or set(entry) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("resume incomplete Adam parameter state")
        step = entry["step"]
        if (not torch.is_tensor(step) or step.ndim != 0 or not step.is_floating_point()
                or not bool(torch.isfinite(step)) or float(step) != expected_steps):
            raise ValueError("resume every Adam step must match the complete batch cursor")
        _tensor(entry["exp_avg"], parameter, f"Adam[{i}].exp_avg")
        _tensor(entry["exp_avg_sq"], parameter, f"Adam[{i}].exp_avg_sq", nonnegative=True)

    # Existing loader checks multiplier units, ranges and log consistency. Use
    # temporary objects so later RNG or optimizer rejection cannot partially restore.
    trial_policy, trial_optimizer, trial_lagrangian = copy.deepcopy((policy, optimizer, lagrangian))
    trial_lagrangian.load_state_dict(state["lagrangian"])
    if trial_lagrangian.state_dict()["updates"] != cursor:
        raise ValueError("resume multiplier update count must match the batch cursor")
    for name in ("sampling_generator", "shuffle_generator"):
        torch.Generator(device="cpu").set_state(state[name])
    trial_policy.load_state_dict(weights)
    trial_optimizer.load_state_dict(incoming)


def validate_resume_journal(path, state, *, config, policy, optimizer, lagrangian):
    """Return the selected complete prefix; reject malformed or inconsistent suffixes."""
    import json
    import math
    from pathlib import Path

    from safe_rl_v2.formal_train_loop import (
        _generator_state_digest,
        _policy_state_digest,
        build_lagrangian,
        optimizer_state_digest,
    )

    cursor = state["next_batch_index"]
    path = Path(path)
    if not path.exists() and cursor == 0:
        return []

    def invalid_constant(value):
        raise ValueError(f"resume journal contains nonfinite JSON constant {value}")

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"resume journal JSON float overflow is nonfinite: {value}")
        return parsed

    records = [json.loads(line, parse_constant=invalid_constant, parse_float=finite_float)
               for line in path.read_text().splitlines()]
    schedule = state["origins"]
    sampling = config["training"]["sampling"]
    episodes = sampling["episodes_per_batch"]
    epochs, minibatches = sampling["epochs_per_batch"], sampling["minibatches_per_epoch"]
    steps_per_batch = epochs * minibatches
    if not cursor <= len(records) <= len(schedule) // episodes:
        raise ValueError("resume journal length differs from registered boundary/schedule")
    provenance = {}
    prefix_provenance = {}
    multiplier = build_lagrangian(config)
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError("resume journal rows must be objects")
        origins = schedule[index * episodes:(index + 1) * episodes]
        counts = {
            "batch_index": index, "transitions": episodes * sampling["horizon"],
            "epochs": epochs, "minibatches_per_epoch": minibatches,
            "minibatch_size": sampling["minibatch_size"],
            "adam_steps_this_batch": steps_per_batch,
            "optimizer_steps_cumulative": (index + 1) * steps_per_batch,
            "lagrangian_updates_this_batch": 1, "lagrangian_updates_cumulative": index + 1,
        }
        if any(_integer(row[key], key) != expected for key, expected in counts.items()):
            raise ValueError("resume journal batch index/update counters mismatch")
        if (row["origins"] != origins or not isinstance(row["origins"], list)
                or any(type(o) is not int for o in row["origins"])):
            raise ValueError("resume journal origin order mismatch")
        expected_steps = [{"epoch": epoch, "minibatch": mb,
                           "optimizer_steps_cumulative": index * steps_per_batch
                           + epoch * minibatches + mb + 1}
                          for epoch in range(epochs) for mb in range(minibatches)]
        steps = row["step_records"]
        if not isinstance(steps, list) or len(steps) != len(expected_steps):
            raise ValueError("resume journal minibatch history missing")
        for step, expected in zip(steps, expected_steps, strict=True):
            if (not isinstance(step, dict)
                    or any(_integer(step[key], key) != v for key, v in expected.items())):
                raise ValueError("resume journal minibatch progression mismatch")
        if (row["env_seeds"] != state["source_ledger"]["env_seeds"]
                or any(type(v) is not int for v in row["env_seeds"].values())):
            raise ValueError("resume journal environment seed mismatch")
        row_provenance = row["origin_provenance"]
        if not isinstance(row_provenance, dict) or set(row_provenance) != {str(o) for o in origins}:
            raise ValueError("resume journal origin provenance mismatch")
        for origin, value in row_provenance.items():
            if (not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)
                    or origin in provenance and provenance[origin] != value):
                raise ValueError("resume journal inconsistent repeated origin provenance")
        provenance.update(row_provenance)
        if index < cursor:
            prefix_provenance.update(row_provenance)
        if row["multipliers_pre_update"] != multiplier.multipliers():
            raise ValueError("resume journal multiplier chain mismatch")
        # Reconstruct the documented per-transition mean update on a temporary
        # object. This validates its arithmetic without touching the live state.
        means = row["constraint_signal_mean"]
        multiplier.update({name: [value] for name, value in means.items()})
        if (row["multipliers_post_update"] != multiplier.multipliers()
                or row["lagrangian_state"] != multiplier.state_dict()):
            raise ValueError("resume journal multiplier state mismatch")
        for key in ("policy_state_digest", "optimizer_state_digest",
                    "sampling_generator_state_digest", "shuffle_generator_state_digest"):
            value = row[key]
            if (not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError(f"resume journal invalid {key}")

    if prefix_provenance != state["origin_provenance"]:
        raise ValueError("resume journal provenance differs from checkpoint")
    if cursor:
        trial_policy, trial_optimizer = copy.deepcopy((policy, optimizer))
        trial_policy.load_state_dict(state["policy"])
        trial_optimizer.load_state_dict(state["optimizer"])
        generators = {}
        for name in ("sampling", "shuffle"):
            generator = torch.Generator()
            generator.set_state(state[name + "_generator"])
            generators[name + "_generator_state_digest"] = _generator_state_digest(generator)
        expected = {"policy_state_digest": _policy_state_digest(trial_policy),
                    "optimizer_state_digest": optimizer_state_digest(trial_optimizer),
                    "lagrangian_state": state["lagrangian"], **generators}
        if any(records[cursor - 1][key] != value for key, value in expected.items()):
            raise ValueError("resume journal final state differs from checkpoint")
    return records[:cursor]
