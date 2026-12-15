"""Fit conservative charging preferences from measurable service and repeated economic outcomes."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from runs.writer import write_run
from safe_rl_v2.storage_wait_policy import SERVICE_PROTOCOL, ServiceStorageWaitPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha, traces
from scripts.check_storage_wait import aggregate, read
from scripts.compute_shift_meters import bands, relative
from scripts.compute_shift_source import registered_start
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import Episode, atomic_json, digest
from scripts.ranked_train_inputs import ROOT, MODEL_SHA
from scripts.storage_wait_study import (
    FIT,
    FIT_SEED,
    SOURCE,
    capture,
    feature,
    grid,
    label,
    meters,
    old_events,
    parallel,
    parents,
    replace_action,
    replay,
    selected,
    steps,
)
from scripts.measure_coupled_dispatch import guarded
from evaluation.research_dispatch import ResearchReference

FIRST = ROOT.parent / "storage-wait16/runs/storage_wait_fit16"
OLD_REPLAY = ROOT.parent / "compute-rank-audit16/runs/compute_costly_charge_reason16_replay"
DATES = (48, 94, 164, 178, 192, 198)
NOISE = (200041, 200042, 200043)
MICRO = Fraction(1, 1_000_000)


def due_deficit(days):
    result = Fraction()
    for day in days:
        svc = day["record"]["service"]
        ordered = Fraction(*map(int, svc["due_service_work_exact"]))
        delivered = Fraction(*map(int, svc["on_time_service_work_exact"]))
        result += ordered - delivered
    return result


def material_target(wait, charge, extra):
    target = label(wait, charge, extra)
    if target == 1.0 and due_deficit(wait) - due_deficit(charge) < MICRO:
        return 0.5  # Retain the existing purchase without teaching higher charging mass.
    return target


@contextmanager
def change_continuation(offset, i, seed):
    step = Episode.step

    def advance(env, action):
        target = env.task_step == 48 * offset + i
        result = step(env, action)
        if target and env.rng is not None:
            env.rng.manual_seed(seed)
        return result

    with patch.object(Episode, "step", advance):
        yield


def more_pairs(job):
    folder, off, positives = job
    parent, _, reg = parents(0)
    out = []
    for prefix, execution in [("confirm", FIT_SEED), ("stress", 46111)]:
        log = {}
        with capture(off, log):
            base = replay(folder, reg, parent, off, execution, f"{prefix}_{off}")
        if prefix == "confirm":
            slots = positives
        else:
            slots = [
                i for i in selected(base, log) if steps(base)[i]["bounds"]["start_kwh"] <= 16.0
            ]
        for i in slots:
            branches = []
            for action, tag in [(0.0, "wait"), (-1.0, "charge")]:
                with (
                    change_continuation(off, i, 700000 + off * 192 + i),
                    replace_action(off, i, action),
                ):
                    ds = replay(folder, reg, parent, off, execution, f"{prefix}_{off}_{i}_{tag}")
                branches.append(ds)
            wait, charge = branches
            tw, tc = steps(wait)[i], steps(charge)[i]
            assert tw["raw"][:-1] == tc["raw"][:-1] and tw["order"] == tc["order"]
            extra = grid(tc)[1] - grid(tw)[1]
            target = material_target(wait, charge, extra)
            out.append(
                dict(
                    mode=prefix,
                    offset=off,
                    slot=i,
                    features=feature(log[i]).tolist(),
                    target=target,
                    action=-1.0,
                    extra=extra,
                    price=tw["price_sgd_per_kwh"],
                    wait_missing_work=float(due_deficit(wait)),
                    charge_missing_work=float(due_deficit(charge)),
                    charge_vs_wait=compare(wait, charge),
                )
            )
    return out


def initial(seed):
    parent, _, reg = parents(seed)
    model = ServiceStorageWaitPolicy()
    missing, extra = model.load_state_dict(parent.state_dict(), strict=False)
    assert set(missing) == {"n_examples", "examples", "outcomes", "charge_levels"} and not extra
    return parent, model, reg


def save_run(folder, spec, report, frame, part):
    _, reg, _ = registered_start()
    report["sha256"] = {
        p.name: sha(p) for p in folder.iterdir() if p.suffix in (".gz", ".pt", ".json")
    }
    modules = {
        "interval": "probe_storage_wait_interval",
        "purchases": "check_storage_wait_purchases",
    }
    program = modules.get(part, "storage_wait_service")
    command = f"python -m scripts.{program}"
    if part not in modules:
        command += f" --part {part}"
    command += f" --run {folder.name}"
    if "fit" in spec:
        command += f" --fit {spec['fit']}"
    write_run(
        folder.name,
        config=spec,
        metrics=pd.DataFrame(frame),
        report=report,
        command=command,
        scenario_hash=reg["scenario_hash"],
        dependency_lock_hash=sha(ROOT / "uv.lock"),
        data_hash=MODEL_SHA,
    )


def fit(folder):
    first = read(FIRST, "report.json")
    assert read(FIRST, "manifest.json")["status"] == "success"
    source = first["rows"]
    spec = dict(
        protocol=SERVICE_PROTOCOL,
        first_fit_sha=sha(FIRST / "report.json"),
        min_service_evidence_work="1/1000000",
        stress_seed=46111,
        continuation_seed_formula="700000 + offset*192 + slot",
        confirmation_offsets=DATES,
        confirmation_seeds=NOISE,
    )
    atomic_json(folder / "registration.json", spec)
    positives = {
        o: [
            r["slot"]
            for r in source
            if r["mode"] == "training" and r["offset"] == o and r["target"] == 0.5
        ]
        for o in FIT
    }
    new = [r for g in parallel(more_pairs, [(folder, o, positives[o]) for o in FIT]) for r in g]
    evidence = []
    entries = {}
    for r in source + new:
        mode = r["mode"]
        o, i = r["offset"], r["slot"]
        target = r["target"]
        if target is None or mode == "confirm":
            continue
        missing = None
        if mode == "original" and target == 1.0:
            stem = f"hold_{r['seed']}_{o}_{i // 48}_{i % 48}"
            ds = traces(OLD_REPLAY / (stem + ".json.gz")) + traces(
                OLD_REPLAY / (stem + "_tail.json.gz")
            )
            missing = due_deficit(ds)
            if missing < MICRO:
                target = 0.5
        if mode == "training" and target == 0.5:
            second = next(
                c for c in new if c["mode"] == "confirm" and c["offset"] == o and c["slot"] == i
            )
            if (
                second["target"] == 0.5
                and second["price"] < 0.188
                and second["charge_vs_wait"]["matched"]
                and second["charge_vs_wait"]["bill_delta"] < -1e-5
            ):
                target = 0.75
        key = (mode, o, i)
        entries.setdefault(
            key,
            (torch.tensor(r["features"], dtype=torch.float64), target, int(r["action"] == -0.5)),
        )
        evidence.append(
            dict(
                mode=mode,
                offset=o,
                slot=i,
                target=target,
                unserved=float(missing) if missing is not None else None,
            )
        )
    for seed in (0, 1):
        _, model, _ = initial(seed)
        model.fit(list(entries.values()))
        # The unchanged parent PPO training state has its own schema and restored RNG/queues.
        # This intervention learner is a deterministic batch fit with all exemplars in its weights.
        source_path = SOURCE / f"compute_B_s{seed}_16/batch_12.pt"
        parent_state = read_checkpoint(source_path)
        save_checkpoint(
            folder / f"final_{seed}.pt",
            dict(
                schema=SERVICE_PROTOCOL,
                policy=model.state_dict(),
                parent_training_state={k: v for k, v in parent_state.items() if k != "policy"},
                parent_sha=sha(source_path),
                binding=digest(spec),
                complete=True,
                event_keys=list(entries),
            ),
        )
    save_run(
        folder, spec, dict(extra_pairs=new, evidence=evidence, keys=len(entries)), evidence, "fit"
    )


def model_at(folder, seed):
    _, model, _ = initial(seed)
    ck = read_checkpoint(folder / f"final_{seed}.pt")
    assert (
        ck["binding"] == digest(read(folder, "registration.json"))
        and ck["schema"] == SERVICE_PROTOCOL
    )
    assert ck["parent_sha"] == sha(SOURCE / f"compute_B_s{seed}_16/batch_12.pt")
    model.load_state_dict(ck["policy"])
    return model


def confirm(job):
    folder, fit, off, noise = job
    anchor, reg, _ = registered_start()
    tag = f"{off}_{noise}"
    fixed = replay(folder, reg, ResearchReference("fixed"), off, noise, f"fixed_{tag}")
    anchor_days = replay(folder, reg, anchor, off, noise, f"anchor_{tag}")
    band = bands(fixed)
    rows = []
    for seed in (0, 1):
        parent, _, _ = initial(seed)
        base = replay(folder, reg, parent, off, noise, f"parent_{seed}_{tag}")
        final = replay(folder, reg, model_at(fit, seed), off, noise, f"final_{seed}_{tag}")
        for stage, ds in [("parent", base), ("final", final)]:
            rows.append(
                dict(
                    seed=seed,
                    stage=stage,
                    meters=meters(ds),
                    missing_work=float(due_deficit(ds)),
                    vs_parent=relative(base, ds, band),
                    vs_compute_initial=relative(anchor_days, ds, band),
                )
            )
    return dict(offset=off, execution=noise, results=rows)


def check(folder, fit):
    spec = dict(
        protocol=SERVICE_PROTOCOL,
        fit=str(fit),
        fit_sha=sha(fit / "report.json"),
        offsets=DATES,
        execution=NOISE,
    )
    atomic_json(folder / "registration.json", spec)
    assert read(fit, "manifest.json")["status"] == "success"
    for n, h in read(fit, "report.json")["sha256"].items():
        assert sha(fit / n) == h
    from scripts.check_storage_wait import replay_event

    # Run the historical switches with the new model but retain exactly the original snapshots.
    def revised_model(_folder, _stage, seed):
        return model_at(fit, seed)

    original = [
        replay_event((folder, FIRST, e), model_loader=revised_model, stages=("parent", "final"))
        for e in old_events()
    ]
    cases = parallel(confirm, [(folder, fit, off, noise) for off in DATES for noise in NOISE])
    summary = []
    for seed in (0, 1):
        parent = aggregate(cases, seed, "parent")
        final = aggregate(cases, seed, "final")
        for r in (parent, final):
            r["shift_pass"] = r["shift_pass"] and r["matched_anchor"] >= len(cases) / 2
            r["pv_pass"] = (
                r["stored"] >= 0.99 * parent["stored"] and r["capture"] >= parent["capture"] - 0.01
            )
            r["costly_pass"] = r["voluntary"] < parent["voluntary"] - 1e-7
            r["joint_pass"] = (
                r["shift_pass"]
                and r["pv_pass"]
                and r["costly_pass"]
                and r["missed"] == 0
                and r["endpoints"]
            )
            summary.append(r)
    save_run(folder, spec, dict(cases=cases, summary=summary, old=original), summary, "check")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("fit", "check"), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fit", type=Path)
    args = ap.parse_args()
    if args.part == "fit":
        guarded(args.run, fit)
    else:
        guarded(args.run, check, args.fit.resolve())
