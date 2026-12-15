"""Train-calendar attribution of task scheduling and conditional storage in three frozen runs."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, pairwise, product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.research_dispatch import ResearchReference
from runs.writer import write_run
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy
from safe_rl_v2.task_service_margin import ServiceMarginTaskPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import Episode, atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.report_storage_wait_million import measure, read
from scripts.report_v60_seed_pairs import energy
from scripts.storage_wait_service import DATES, NOISE

TRACKS = {
    "R6": ("fitted", "actor_step_500160", "boundary"),
    "seed1": ("fitted", "boundary"),
    "V6.1": ("actor_step_100032", "actor_step_250176", "boundary"),
}
PANELS = {"six": DATES, "train35": tuple(range(0, 210, 6))}
RECEIPTS = ROOT / "docs/research"
PROOF = RECEIPTS / "2026-11-18-v6-seed-diagnosis.json"
BATTERY_STATE = ("storage_logits", "examples", "outcomes", "charge_levels", "n_examples")
OBJECTIVES = ("bill", "wear_bill", "carbon")
REFERENCE_PCT = {"bill": 0.5, "carbon": 0.2}
REVIEW_NAMES = {
    "R6": "storage-fresh-million-review16/runs/pv60_million_task_battery_result_16",
    "seed1": "v60-seed1-17/runs/v60_seed1_six_windows_20261118",
    "V6.1": "v61-calendar16/runs/v61_million_six_windows_s0_20261117",
}


@lru_cache
def registered(track):
    proof = read(PROOF)["runs"][track]
    source = Path(proof["source"])
    audit = source.with_name(source.name + "_audit") / "report.json"
    reg = read(source / "registration.json")
    if (
        sha(source / "report.json") != proof["report_sha256"]
        or sha(audit) != proof["audit_sha256"]
        or not read(audit)["verification_passed"]
        or read(source / "manifest.json")["status"] != "success"
        or len(reg["train_origins"]) != 212
    ):
        raise ValueError(f"unverified training archive: {track}")
    return source, reg, proof


@lru_cache
def checkpoint(track, stage):
    source, reg, proof = registered(track)
    path = source / (stage + ".pt")
    if sha(path) != proof["checkpoints"][stage]["sha256"]:
        raise ValueError(f"checkpoint hash mismatch: {track}/{stage}")
    ck = read_checkpoint(path)
    if ck["binding"] != digest(reg) or ck["schema"] != reg["protocol"]:
        raise ValueError(f"checkpoint registration mismatch: {track}/{stage}")
    model = ServiceMarginTaskPolicy() if track == "V6.1" else ServiceStorageWaitPolicy()
    if track == "V6.1":
        model.tariff_days = torch.empty_like(ck["policy"]["tariff_days"])
    model.load_state_dict(ck["policy"], strict=True)
    return model.eval()


def crossed_policy(task, battery):
    """Only these five tensors determine the storage bases and the wait/charge transfer law."""
    if type(task) is not type(battery):
        raise ValueError("phase crosses require the same registered policy class")
    model = deepcopy(task)
    with torch.no_grad():
        for name in BATTERY_STATE:
            getattr(model, name).copy_(getattr(battery, name))
    return model.eval()


class RuleTasksWithStorage(ServiceStorageWaitPolicy):
    """Apply the original R6 battery sampler conditional on the reference's actual gate."""

    def __init__(self, rule, storage):
        super().__init__()
        self.load_state_dict(storage.state_dict(), strict=True)
        self.rule = ResearchReference(rule)
        self.gate = None

    def adjust_task_dispatch(self, state, compute, order):
        if self.gate is None:
            raise ValueError("reference gate missing")
        logits = torch.full_like(compute, -torch.inf)
        logits[self.gate] = 0.0
        return logits, order

    def act(self, state, rng, *, rank, deterministic=False):
        raw, order, _ = self.rule.act_env(self.environment, state)
        level = float(raw[0])
        if level not in (0.0, 1.0) or not np.all(raw[:-1] == level):
            raise ValueError("unexpected rule compute command")
        self.gate = int(2 * level)
        # The task rule's gate and EDF order have probability one. Draw only the registered
        # conditional battery law, with the same random consumption for the two rule arms.
        sampled, _, logp, values = super().act(state, rng, rank=False, deterministic=deterministic)
        return sampled, tuple(order) if rank else None, logp, values


@contextmanager
def rule_environment():
    original = Episode.choose

    def choose(env, obs):
        if not isinstance(env.policy, RuleTasksWithStorage):
            return original(env, obs)
        env.policy.environment = env
        try:
            return original(env, obs)
        finally:
            del env.policy.environment

    with patch.object(Episode, "choose", choose):
        yield


@lru_cache
def archive_hashes(source):
    return read(source / "report.json")["sha256"]


def opening(source, reg, off):
    dates = reg["train_origins"][off : off + 6]
    if len(dates) != 6:
        raise ValueError("window exceeds training calendar")
    if off:
        batch, day = divmod(off - 1, 4)
        name = f"batch_{batch + 1:03}.json.gz"
        if sha(source / name) != archive_hashes(source)[name]:
            raise ValueError(f"training opening changed: {name}")
        queue = traces(source / name)[day]["next_task_queue"]
    else:
        queue = mixed_queue(dates[0])
    if queue["day_index"] != off or queue["next_origin"] != dates[0]:
        raise ValueError("opening queue/date mismatch")
    return dates, queue


def conservation_costs(cells):
    """Savings are positive. Two conditional task marginals, battery marginals and interaction."""
    effects = {}
    for metric in OBJECTIVES:
        a, b, c, d = (cells[key][metric] for key in ("00", "10", "01", "11"))
        effects[metric] = dict(
            task_at_early_battery=a - b,
            task_at_late_battery=c - d,
            battery_at_early_task=a - c,
            battery_at_late_task=b - d,
            interaction=b + c - a - d,
            joint=a - d,
        )
    return effects


def effects(days, meters, labels, band, anchor):
    pairs = dict(zip(("00", "10", "01", "11"), labels, strict=True))
    pairs_available = all(tag in days for tag in labels)
    contrasts = {}
    for lhs, rhs in [("00", "10"), ("01", "11"), ("00", "01"), ("10", "11"), ("00", "11")]:
        a, b = pairs[lhs], pairs[rhs]
        if a in days and b in days:
            contrasts[f"{lhs}_{rhs}"] = relative(days[a], days[b], band)
    # All six comparisons matter near the strict per-ID tolerance boundary.
    matched = pairs_available and all(
        compare(days[a], days[b])["matched"] for a, b in combinations(labels, 2)
    )
    r6_matched = (
        matched
        and anchor in days
        and all(compare(days[anchor], days[tag])["matched"] for tag in labels)
    )
    return dict(
        cells=pairs,
        matched=matched,
        contrasts=contrasts,
        matched_to_R6=r6_matched,
        R6_denominator={k: meters[anchor][k] for k in OBJECTIVES} if r6_matched else None,
        savings=conservation_costs({k: meters[tag] for k, tag in pairs.items()})
        if matched
        else None,
    )


def trace_fingerprint(days):
    # Diagnostic annotations and runtime differ; raw actions, order, service and physical
    # meters must be identical, including every intermediate queue and the common settlement.
    return digest(
        [
            dict(
                queue=day["next_task_queue"],
                slots=[
                    [
                        t[k]
                        for k in (
                            "raw",
                            "order",
                            "served",
                            "grid_kw",
                            "idc_kwh",
                            "purchase_sgd",
                            "carbon_kg",
                            "charge_kwh",
                            "discharge_kwh",
                            "end_kwh",
                        )
                    ]
                    for t in day["action_trace"]
                ],
            )
            for day in days
        ]
    )


@lru_cache
def review(track):
    directory = Path("/srv/idc/training") / REVIEW_NAMES[track]
    if track == "R6":
        expected = read(RECEIPTS / "2026-11-16-pv60-million-result.json")["review_report_sha256"]
    else:
        name = (
            "2026-11-17-v61-million-results.json"
            if track == "V6.1"
            else "2026-11-18-v60-seed1-results.json"
        )
        expected = read(RECEIPTS / name)["host_artifacts"][directory.name]
    if sha(directory / "report.json") != expected:
        raise ValueError(f"archived six-window report changed: {track}")
    return directory, read(directory / "report.json")["trajectories"]


def check_diagonal(folder, track, stage):
    source, reg, _ = registered(track)
    directory, hashes = review(track)
    seed, off = NOISE[0], DATES[0]
    tag = f"{off}_{seed}_{stage}"
    if tag + ".json.gz" in hashes:
        names = [tag + ".json.gz", tag + "_tail.json.gz"]
    else:
        if not stage.startswith("actor_step_"):
            raise ValueError("archived diagonal missing: " + stage)
        seed, off = 200000, 0
        tag = f"{stage}_seed{seed}"
        directory = source
        hashes = archive_hashes(source)
        names = [tag + ".json.gz", tag + "_settlement.json.gz"]
    archived = []
    for name in names:
        if sha(directory / name) != hashes[name]:
            raise ValueError(f"archived diagonal changed: {name}")
        archived.extend(traces(directory / name))
    dates, queue = opening(source, reg, off)
    model = checkpoint(track, stage)
    with record_jobs():
        actual = run_trajectory(
            crossed_policy(model, model),
            reg["config"],
            dates,
            queue,
            seed,
            folder,
            f"identity_{track}_{stage}",
        )
    expected = trace_fingerprint(archived)
    if trace_fingerprint(actual) != expected:
        raise ValueError(f"native diagonal replay differs: {track}/{stage}")
    return dict(
        offset=off, execution_seed=seed, trace_sha256=expected, source=str(directory), files=names
    )


def replay_case(job):
    folder, track, off, seed, part = job
    source, reg, _ = registered(track)
    dates, queue = opening(source, reg, off)
    prefix = f"{track}_{off}_{seed}"
    stages = TRACKS[track]
    cells, failures = {}, {}

    def run(tag, model):
        if tag in cells or tag in failures:
            return
        try:
            cells[tag] = run_trajectory(
                model, reg["config"], dates, queue, seed, folder, prefix + "_" + tag
            )
        except ValueError as exc:
            if str(exc) not in (
                "incomplete R4 trajectory",
                "R4 periodic physical SOC closure failed",
            ):
                raise
            failures[tag] = str(exc)

    with rule_environment(), record_jobs():
        run("fixed", ResearchReference("fixed"))
        if "fixed" not in cells:
            raise ValueError("reference failed to define train-window energy bands")
        if part in ("all", "attribution"):
            if track != "R6":
                run("R6_reference", checkpoint("R6", "boundary"))
            for early, late in pairwise(stages):
                for t, b in product((early, late), repeat=2):
                    run(t + "_" + b, crossed_policy(checkpoint(track, t), checkpoint(track, b)))
        if track == "R6" and part in ("all", "opportunity"):
            baseline = checkpoint(track, "boundary")
            run("boundary_boundary", baseline)
            for rule in ("fixed", "task_rule"):
                run(rule + "_R6battery", RuleTasksWithStorage(rule, baseline))

    band = bands(cells["fixed"])
    meters = {tag: energy(ds) for tag, ds in cells.items()}
    result = dict(
        track=track,
        offset=off,
        seed=seed,
        dates=dates,
        queue_hash=digest(queue),
        meters=meters,
        failures=failures,
        tasks={tag: measure(ds, band)["tasks"] for tag, ds in cells.items()},
    )
    if part in ("all", "attribution"):
        result["phase_pairs"] = {}
        for early, late in pairwise(stages):
            tags = [early + "_" + early, late + "_" + early, early + "_" + late, late + "_" + late]
            anchor = "boundary_boundary" if track == "R6" else "R6_reference"
            result["phase_pairs"][early + "__" + late] = effects(cells, meters, tags, band, anchor)
    if track == "R6" and part in ("all", "opportunity"):
        fixed, strong, r6 = "fixed_R6battery", "task_rule_R6battery", "boundary_boundary"
        matches = {}
        for a, b in combinations((fixed, strong, r6), 2):
            if a in cells and b in cells:
                matches[a + "__" + b] = compare(cells[a], cells[b])["matched"]
        task_match = matches.get(fixed + "__" + strong, False)
        result["opportunity"] = dict(
            matched=len(matches) == 3 and all(matches.values()),
            matches=matches,
            task_pair_matched=task_match,
            raw_difference=relative(cells[fixed], cells[strong], band)
            if fixed in cells and strong in cells
            else None,
        )
    atomic_json(folder / (prefix + "_case.json"), result)
    return result


def opportunity_gate(cases, panel):
    samples = [c for c in cases if "opportunity" in c]
    if not samples:
        return None
    expected = set(product(PANELS[panel], NOISE))
    if len(samples) != len(expected) or {(x["offset"], x["seed"]) for x in samples} != expected:
        raise ValueError("incomplete opportunity panel")
    dates = []
    pair_dates = []
    for off in PANELS[panel]:
        items = [c for c in samples if c["offset"] == off]
        if all(c["opportunity"]["task_pair_matched"] for c in items):
            pair_dates.append(
                dict(
                    offset=off,
                    savings={
                        metric: float(
                            np.mean(
                                [
                                    c["meters"]["fixed_R6battery"][metric]
                                    - c["meters"]["task_rule_R6battery"][metric]
                                    for c in items
                                ]
                            )
                        )
                        for metric in OBJECTIVES
                    },
                )
            )
        if not all(c["opportunity"]["matched"] for c in items):
            continue
        row = {}
        for metric in OBJECTIVES:
            fixed = sum(c["meters"]["fixed_R6battery"][metric] for c in items)
            strong = sum(c["meters"]["task_rule_R6battery"][metric] for c in items)
            baseline = sum(c["meters"]["boundary_boundary"][metric] for c in items)
            row[metric] = [fixed - strong, baseline]
        dates.append(dict(offset=off, values=row))
    safe = all(
        "task_rule_R6battery" in c["meters"] and c["meters"]["task_rule_R6battery"]["missed"] == 0
        for c in samples
    )
    stats = {}
    if dates:
        indices = np.random.default_rng(916).integers(len(dates), size=(20_000, len(dates)))
        for metric in OBJECTIVES:
            values = np.array([d["values"][metric] for d in dates])
            totals = values.sum(axis=0)
            boot = values[indices].sum(axis=1)
            if min(boot[:, 1]) <= 0:
                raise ValueError("R6 percentage denominator must be positive")
            pct = 100 * totals[0] / totals[1]
            lcb = float(np.quantile(100 * boot[:, 0] / boot[:, 1], 0.05))
            stats[metric] = dict(
                mean_saving=totals[0] / (len(dates) * len(NOISE)),
                pct_R6=float(pct),
                lower95_pct_R6=lcb,
            )
    pair_stats = {}
    if pair_dates:
        indices = np.random.default_rng(916).integers(
            len(pair_dates), size=(20_000, len(pair_dates))
        )
        for metric in OBJECTIVES:
            values = np.array([d["savings"][metric] for d in pair_dates])
            pair_stats[metric] = dict(
                mean_saving=float(values.mean()),
                lower95_saving=float(np.quantile(values[indices].mean(axis=1), 0.05)),
            )
    enough = len(dates) >= 5
    positive = {k: enough and stats[k]["lower95_pct_R6"] > 0 for k in REFERENCE_PCT}
    clears = {
        k: enough and stats[k]["lower95_pct_R6"] >= threshold
        for k, threshold in REFERENCE_PCT.items()
    }
    # A measurable single-objective benefit and deployability of the joint controller are
    # different claims. Report tradeoffs even when the controller is unsuitable for training.
    safe_to_progress = (
        enough
        and any(positive.values())
        and all(stats[k]["pct_R6"] >= 0 for k in REFERENCE_PCT)
        and safe
    )
    return dict(
        complete_task_pair_dates=pair_dates,
        task_pair_absolute_metrics=pair_stats,
        complete_dates=len(dates),
        eligible_dates=dates,
        metrics=stats,
        positive=positive,
        lcb_reaches_reference=clears,
        strong_rule_zero_miss_all_replays=safe,
        task_pair_matched=sum(c["opportunity"]["task_pair_matched"] for c in samples),
        three_arm_matched=sum(c["opportunity"]["matched"] for c in samples),
        total=len(samples),
        supports_controlled_learning_diagnostic=safe_to_progress,
        disposition=(
            "feasible_value"
            if safe_to_progress
            else "expand_to_train35"
            if panel == "six"
            else "unresolved_use_controlled_interventions"
        ),
    )


def study(folder, panel, part, workers):
    tracks = ("R6",) if part == "opportunity" else tuple(TRACKS)
    command = f"python -m scripts.v6_task_value --run {folder.name} --panel {panel} --part {part} --workers {workers}"
    regs = {t: registered(t) for t in tracks}
    _, reg, _ = regs["R6"]
    if any(r["train_origins"] != reg["train_origins"] for _, r, _ in regs.values()):
        raise ValueError("training calendars differ")
    spec = dict(
        raw_sampling="checkpoint conditional storage sampler; deterministic reference gate and EDF in opportunity pairs",
        opening="per-run first calendar sweep saved queue, 50 kWh; same executor setting in all arms",
        split="train",
        part=part,
        panel=panel,
        offsets=list(PANELS[panel]),
        execution_seeds=list(NOISE),
        stages={t: list(TRACKS[t]) for t in tracks},
        study_sha256=sha(Path(__file__)),
        objective="4 policy days + 2 common settlement days; equal work, zero misses, equal pending queue and SOC",
        reference_pct_R6=REFERENCE_PCT,
        min_complete_dates=5,
        date_bootstrap_seed=916,
        date_bootstrap_draws=20000,
        source_reports={t: p["report_sha256"] for t, (_, _, p) in regs.items()},
    )
    kwargs = dict(
        config=spec,
        seed=0,
        command=command,
        data_hash=MODEL_SHA,
        scenario_hash=reg["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
    )
    atomic_json(folder / "registration.json", spec)
    write_run(
        folder.name,
        metrics=pd.DataFrame(),
        report={"phase": "diagonal_checks"},
        status="running",
        **kwargs,
    )
    checks = {}
    for track in tracks:
        stages = ("boundary",) if part == "opportunity" else TRACKS[track]
        checks[track] = {stage: check_diagonal(folder, track, stage) for stage in stages}
    jobs = [
        (folder, track, off, seed, part)
        for track in tracks
        for off, seed in product(PANELS[panel], NOISE)
    ]
    if workers == 1:
        cases = list(map(replay_case, jobs))
    else:
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=torch.set_num_threads,
            initargs=(1,),
        ) as pool:
            cases = list(pool.map(replay_case, jobs))
    frame = pd.DataFrame(
        [
            dict(track=c["track"], offset=c["offset"], seed=c["seed"], arm=arm, **meters)
            for c in cases
            for arm, meters in c["meters"].items()
        ]
    )
    write_run(
        folder.name,
        metrics=frame,
        report=dict(
            cases=cases, diagonal_checks=checks, opportunity=opportunity_gate(cases, panel)
        ),
        **kwargs,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--panel", choices=PANELS, default="six")
    ap.add_argument("--part", choices=("opportunity", "attribution", "all"), default="all")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = ap.parse_args()
    guarded(args.run, study, args.panel, args.part, args.workers)
