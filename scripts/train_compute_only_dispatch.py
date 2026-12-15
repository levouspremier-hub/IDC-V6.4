"""Train a compute-only residual on replay-verified action forks, then test closed-loop gains."""

import argparse
import gzip
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from runs.writer import run_path, write_run
from safe_rl_v2.compute_only_dispatch import PROTOCOL, ComputeOnlyPolicy, preferences
from safe_rl_v2.compute_shift_policy import REGIMES, compute_context
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from safe_rl_v2.v6_joint_ppo import PROTOCOL as PARENT_PROTOCOL
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.compute_shift_meters import bands
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.r6_task_windows import energy
from scripts.ranked_dispatch_2h import policy_state_hash, save_checkpoint
from scripts.ranked_experiment import Episode, atomic_json, digest, episode
from scripts.ranked_train_inputs import MODEL_SHA, ROOT
from scripts.storage_wait_service import DATES, NOISE
from scripts.v6_action_credit import _state_id
from scripts.v6_task_value import opening, registered

STAGES = (20, 60)
EXTENSION = (80, 100)
NEW_NOISE = (200141, 200142, 200143)
PARENT = "actor_step_1000128.pt"
FIRST_BATCH = 3913
LAST_BATCH = 5209


class Archive:
    def __init__(self, folder):
        self.folder = folder
        proof = json.loads(
            (ROOT / "docs/research/2026-11-20-v62-seed0-million-results.json").read_text()
        )
        if sha(folder / "report.json") != proof["training_report_sha256"]:
            raise ValueError("source differs from audited million-step run")
        self.hashes = json.loads((folder / "report.json").read_text())["sha256"]
        self.used = {}
        self.spec = self.read("registration.json")
        self.parent = self.checked(PARENT)
        if sha(self.parent) != proof["checkpoint_sha256"] or self.spec["training_split"] != "train":
            raise ValueError("invalid parent or split")

    def checked(self, name):
        path = self.folder / name
        actual = sha(path)
        if actual != self.hashes[name]:
            raise ValueError(f"source hash changed: {name}")
        self.used[name] = actual
        return path

    def read(self, name):
        path = self.checked(name)
        if name.endswith(".gz"):
            with gzip.open(path) as f:
                return json.load(f)
        return json.loads(path.read_text())


def parent_model(archive):
    ck = read_checkpoint(archive.parent)
    if ck["schema"] != PARENT_PROTOCOL or ck["binding"] != digest(archive.spec):
        raise ValueError("parent policy registration mismatch")
    model = ComputeOnlyPolicy()
    model.load_state_dict({**ck["policy"], "gate": torch.zeros_like(model.gate)}, strict=True)
    return model


class RecordedActions:
    pv_following_action = True

    def __init__(self, trace, targets, model):
        self.trace, self.targets, self.model = trace, targets, model
        self.examples = []

    def act_env(self, env, state):
        row = self.trace[env.current_step]
        if list(state.ids) != row["active_ids"]:
            raise ValueError("replayed queue differs from primary")
        if env.current_step in self.targets:
            target, pairs = self.targets[env.current_step]
            if _state_id(state) != target["state_sha256"] or row["order"] != target["order"]:
                raise ValueError("fork opening or sampled order changed")
            regime, features = compute_context(state)
            if REGIMES[regime] != target["regime"]:
                raise ValueError("decision context differs from fork")
            # The deployed residual is inactive in the absence of visible flexible work.
            if features[0] > 0:
                native = self.model.decision(state)[3]
                self.examples.append(
                    dict(
                        state=target["state_sha256"],
                        regime=regime,
                        features=features.tolist(),
                        native=native.tolist(),
                        pairs=pairs,
                    )
                )
        order = tuple(state.ids.index(i) for i in row["order"])
        return np.array(row["raw"], dtype=np.float32), order, {}


@torch.no_grad()
def dataset(archive, model, folder):
    calendar = archive.spec["train_origins"]
    if len(calendar) != 212 or len(set(calendar)) != 212:
        raise ValueError("unexpected training calendar")
    reserved = {origin for offset in DATES for origin in calendar[offset : offset + 6]}
    examples, counts = [], Counter()
    for batch in range(FIRST_BATCH, LAST_BATCH + 1, 8):
        receipt = archive.read(f"credit/batch_{batch}.json")
        dates = receipt["dates"]
        if dates != [calendar[(4 * (batch - 1) + i) % 212] for i in range(6)]:
            raise ValueError("unexpected credit calendar")
        if reserved.intersection(dates):
            counts["overlapping_receipts_excluded"] += 1
            continue
        targets = defaultdict(dict)
        for slot, state in receipt["states"].items():
            pairs = preferences(state, counts)
            if pairs:
                day, step = divmod(int(slot), 48)
                targets[day][step] = state, pairs
        if not targets:
            continue
        days = archive.read(f"batch_{batch}.json.gz")
        previous = archive.read(f"batch_{batch - 1}.json.gz")[-1]
        if digest(previous["next_task_queue"]) != receipt["queue_sha256"]:
            raise ValueError("opening inventory differs from fork")
        for day, selected in targets.items():
            prior = days[day - 1] if day else previous
            queue = prior["next_task_queue"]
            playback = RecordedActions(days[day]["action_trace"], selected, model)
            cfg = archive.spec["config"]
            row, _ = episode(
                dates[day],
                "D1",
                playback,
                None,
                cfg,
                False,
                folder.name,
                v3=True,
                dispatch=True,
                price_dispatch=True,
                safe_wait=True,
                start_kwh=prior["inventory"]["final_energy_kwh"],
                task_queue=queue,
                closing_kwh=50.0 if day == 3 else None,
                research_scenario=cfg["research_scenario"],
                sequence_end_task_step=(queue["day_index"] + 4 - day) * 48,
                cache_forecast_capacity=True,
            )
            if digest(row["next_task_queue"]) != digest(days[day]["next_task_queue"]):
                raise ValueError("replayed day did not reproduce actual closing queue")
            for ex in playback.examples:
                ex.update(batch=batch, origin=dates[day])
                examples.append(ex)
    if not examples:
        raise ValueError("no physically distinct matched comparisons")
    atomic_json(folder / "examples.json", examples)
    return examples, counts


def fit(model, examples, folder, binding, stages, resume=None):
    opt = torch.optim.Adam([model.gate], lr=0.025)
    frozen = policy_state_hash({k: v for k, v in model.state_dict().items() if k != "gate"})
    start = 0
    if resume is not None:
        model.load_state_dict(resume["policy"], strict=True)
        opt.load_state_dict(resume["optimizer"])
        start = resume["epoch"]
        if resume["non_compute_sha256"] != frozen:
            raise ValueError("continuation has a different frozen base")
    rows, wins, loses, weights = [], [], [], []
    for index, ex in enumerate(examples):
        for a, b in ex["pairs"]:
            rows.append(index)
            wins.append(a)
            loses.append(b)
            weights.append(1 / len(ex["pairs"]))
    x = torch.tensor([e["features"] + [1.0] for e in examples], dtype=torch.float64)
    regimes = torch.tensor([e["regime"] for e in examples])
    native = torch.tensor([e["native"] for e in examples], dtype=torch.float64)
    weight = x.new_tensor(weights)
    history = []
    for epoch in range(start + 1, stages[-1] + 1):
        adjustment = model.adjustment_batch(regimes, x)
        scores = native + adjustment
        margin = scores[rows, wins] - scores[rows, loses]
        loss = (
            F.softplus(-margin) * weight
        ).sum() / weight.sum() + 0.025 * adjustment.square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.gate], 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
        if epoch in stages:
            if frozen != policy_state_hash(
                {k: v for k, v in model.state_dict().items() if k != "gate"}
            ):
                raise ValueError("training changed a non-compute tensor")
            save_checkpoint(
                folder / f"epoch_{epoch}.pt",
                dict(
                    schema=PROTOCOL,
                    binding=binding,
                    policy=model.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=epoch,
                    non_compute_sha256=frozen,
                ),
            )
    return frozen, history


def assess(rows, noises=NOISE):
    if len(rows) != len(DATES) * len(noises) or {(r["offset"], r["noise"]) for r in rows} != {
        (d, n) for d in DATES for n in noises
    }:
        raise ValueError("missing or repeated confirmation window")
    metrics = ("bill", "wear_bill", "carbon")
    by_date = {}
    for off in DATES:
        group = [r for r in rows if r["offset"] == off]
        if len(group) == len(noises) and all(r["matched"] for r in group):
            by_date[off] = {
                k: float(np.mean([r["parent"][k] - r["candidate"][k] for r in group]))
                for k in metrics
            }
    lcb = {}
    for k in metrics:
        vals = [r[k] for r in by_date.values()]
        lcb[k] = (
            float(
                np.quantile(
                    np.random.default_rng(916).choice(vals, (20000, len(vals))).mean(1), 0.05
                )
            )
            if vals
            else None
        )
    battery = {}
    for arm in ("parent", "candidate"):

        def total(key, name=arm):
            return sum(r[name][key] for r in rows)

        battery[arm] = dict(
            uptake=total("stored") / total("available"),
            coverage=total("discharge") / total("deficit"),
            voluntary=total("voluntary"),
            missed=total("missed"),
        )
    a, b = battery["parent"], battery["candidate"]
    battery_ok = (
        b["uptake"] + 0.01 >= a["uptake"]
        and b["coverage"] + 0.01 >= a["coverage"]
        and b["voluntary"] <= a["voluntary"] + 1e-7
    )
    passed = (
        len(by_date) >= 5
        and all(x > 0 for x in lcb.values())
        and sum(min(r.values()) > 0 for r in by_date.values()) >= 0.8 * len(by_date)
        and b["missed"] == a["missed"] == 0
        and battery_ok
    )
    return dict(
        matched=sum(r["matched"] for r in rows),
        complete_dates=by_date,
        lower95=lcb,
        battery=battery,
        battery_pass=battery_ok,
        passed=passed,
    )


def dispatch_meters(days, band):
    out = defaultdict(Counter)
    for name, step in zip(band, (s for day in days[:4] for s in day["action_trace"]), strict=True):
        out[name][f"level_{step['raw'][0]:g}"] += 1
        out[name]["deferrable_work"] += step["served_deferrable_work"]
    return dict(out)


def load_fixed_compute_policy(folder):
    """Load only a released checkpoint and lock the fitted gate for downstream use."""
    report = json.loads((folder / "report.json").read_text())
    if not report.get("stable"):
        raise ValueError("compute policy has not passed both stability checks")
    final_epoch = max(map(int, report["checkpoints"]))
    if report["frozen_checkpoint"] != f"epoch_{final_epoch}.pt":
        raise ValueError("compute policy has not passed both stability checks")
    path = folder / report["frozen_checkpoint"]
    if sha(path) != report["checkpoints"][str(final_epoch)]:
        raise ValueError("released checkpoint changed")
    ck = read_checkpoint(path)
    if ck["schema"] != PROTOCOL or ck["binding"] != report["binding"]:
        raise ValueError("released compute policy has a different registration")
    policy = ComputeOnlyPolicy()
    policy.load_state_dict(ck["policy"])
    return policy.requires_grad_(False).eval()


def evaluate(archive, folder, parent, binding, stages, noises):
    source, reg, _ = registered("R6")
    models = {}
    for epoch in stages:
        ck = read_checkpoint(folder / f"epoch_{epoch}.pt")
        if ck["binding"] != binding or ck["schema"] != PROTOCOL:
            raise ValueError("candidate checkpoint mismatch")
        model = ComputeOnlyPolicy()
        model.load_state_dict(ck["policy"], strict=True)
        models[str(epoch)] = model
    results = {str(n): [] for n in stages}
    original = Episode.choose
    for off in DATES:
        dates, queue = opening(source, reg, off)
        for noise in noises:
            # Queue length may change later draws. Each slot instead starts at the same RNG state.
            def choose(env, obs, seed=noise):
                if env.rng is not None:
                    env.rng.manual_seed(seed * 100000 + env.task_step)
                return original(env, obs)

            with patch.object(Episode, "choose", choose):
                parent_days = run_trajectory(
                    parent,
                    archive.spec["config"],
                    dates,
                    queue,
                    noise,
                    folder,
                    f"parent_{off}_{noise}",
                )
                band = bands(archive.read(f"stages/{off}_{NOISE[0]}_fixed.json.gz"))
                ref = energy(parent_days)
                ref_dispatch = dispatch_meters(parent_days, band)
                for epoch in stages:
                    key = str(epoch)
                    try:
                        days = run_trajectory(
                            models[key],
                            archive.spec["config"],
                            dates,
                            queue,
                            noise,
                            folder,
                            f"epoch{epoch}_{off}_{noise}",
                        )
                    except ValueError as exc:
                        if str(exc) not in (
                            "incomplete R4 trajectory",
                            "R4 periodic physical SOC closure failed",
                        ):
                            raise
                        results[key].append(
                            dict(offset=off, noise=noise, matched=False, error=str(exc))
                        )
                        continue
                    results[key].append(
                        dict(
                            offset=off,
                            noise=noise,
                            matched=compare(parent_days, days)["matched"],
                            parent=ref,
                            candidate=energy(days),
                            parent_dispatch=ref_dispatch,
                            candidate_dispatch=dispatch_meters(days, band),
                        )
                    )
        print(f"completed train-calendar confirmation window {off}", flush=True)
    summary = {
        k: assess(v, noises)
        if all("candidate" in r for r in v)
        else dict(passed=False, error="incomplete trajectory")
        for k, v in results.items()
    }
    atomic_json(folder / "windows.json", results)
    return summary


def continuation(folder, archive, out):
    import yaml

    report = json.loads((folder / "report.json").read_text())
    config = yaml.safe_load((folder / "config.yaml").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["status"] != "success"
        or config["protocol"] != PROTOCOL
        or config["epochs"] != list(STAGES)
        or config["parent_sha256"] != sha(archive.parent)
        or report["binding"] != digest(config)
    ):
        raise ValueError("continuation requires the original compute-only pilot")
    path = folder / f"epoch_{STAGES[-1]}.pt"
    if (
        sha(path) != report["checkpoints"][str(STAGES[-1])]
        or sha(folder / "examples.json") != report["examples_sha256"]
    ):
        raise ValueError("continuation training artifacts changed")
    ck = read_checkpoint(path)
    if ck["schema"] != PROTOCOL or ck["binding"] != report["binding"] or ck["epoch"] != STAGES[-1]:
        raise ValueError("continuation checkpoint registration mismatch")
    data = (folder / "examples.json").read_bytes()
    (out / "examples.json").write_bytes(data)
    return json.loads(data), report["counts"], ck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--continue-from", type=Path)
    args = parser.parse_args()
    stages, noises = (EXTENSION, NEW_NOISE) if args.continue_from else (STAGES, NOISE)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    archive = Archive(args.source.resolve())
    folder = run_path(args.run, ROOT / "runs")
    folder.mkdir(exist_ok=False)
    config = dict(
        protocol=PROTOCOL,
        parent_sha256=sha(archive.parent),
        source=str(archive.folder),
        train_split="train",
        first_batch=FIRST_BATCH,
        last_batch=LAST_BATCH,
        stride=8,
        epochs=list(stages),
        confirmation_offsets=DATES,
        execution_seeds=noises,
        trainable=["gate"],
        source_hashes={
            str(p): sha(ROOT / p)
            for p in (
                "scripts/train_compute_only_dispatch.py",
                "safe_rl_v2/compute_only_dispatch.py",
            )
        },
    )
    if args.continue_from:
        config["continued_report_sha256"] = sha(args.continue_from / "report.json")
    binding = digest(config)
    common = dict(
        config=config,
        base_dir=str(ROOT / "runs"),
        data_hash=MODEL_SHA,
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        scenario_hash=archive.spec["scenario_hash"],
        seed=0,
        command=shlex.join(["python", "-m", "scripts.train_compute_only_dispatch", *sys.argv[1:]]),
    )
    write_run(
        args.run, metrics=pd.DataFrame(), report=dict(phase="collect"), status="running", **common
    )
    try:
        with forbid_online_optimization():
            parent = parent_model(archive)
            resume = None
            if args.continue_from:
                examples, counts, resume = continuation(args.continue_from, archive, folder)
            else:
                examples, counts = dataset(archive, parent, folder)
            model = parent_model(archive)
            frozen, history = fit(model, examples, folder, binding, stages, resume)
            print(
                f"trained {len(examples)} states, {counts['used_pairs']} source pairs", flush=True
            )
            summary = evaluate(archive, folder, parent, binding, stages, noises)
        common_dates = set.intersection(
            *(set(s.get("complete_dates", {})) for s in summary.values())
        )
        passed = len(common_dates) >= 5 and all(s["passed"] for s in summary.values())
        report = dict(
            protocol=PROTOCOL,
            binding=binding,
            counts=dict(counts),
            used_states=len(examples),
            training_dates=len({r["origin"] for r in examples}),
            training_pairs=sum(len(e["pairs"]) for e in examples),
            examples_sha256=sha(folder / "examples.json"),
            source_bindings=digest(archive.used),
            checkpoints={str(e): sha(folder / f"epoch_{e}.pt") for e in stages},
            non_compute_sha256=frozen,
            windows_sha256=sha(folder / "windows.json"),
            stages=summary,
            common_complete_dates=sorted(common_dates),
            stable=passed,
            frozen_checkpoint=None,
        )
        if passed:
            report["frozen_checkpoint"] = f"epoch_{stages[-1]}.pt"
        write_run(
            args.run,
            metrics=pd.DataFrame(
                {"epoch": range(stages[-1] - len(history) + 1, stages[-1] + 1), "loss": history}
            ),
            report=report,
            **common,
        )
    except BaseException as exc:
        write_run(
            args.run,
            metrics=pd.DataFrame(),
            report=dict(error=str(exc)),
            status="failed",
            failure_classification=type(exc).__name__,
            **common,
        )
        raise


if __name__ == "__main__":
    main()
