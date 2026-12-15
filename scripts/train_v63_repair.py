"""Seed-zero component interventions and warm-start PPO on disjoint train-only dates."""

import argparse
import fcntl
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache

import numpy as np
import torch

from envs.pv_surplus_control import PRICE_REFERENCE
from runs.writer import run_path
from safe_rl_v2.marginal_task_service import MarginalActor
from safe_rl_v2.v63_repair import STOCK_SCHEMA as SCHEMA
from safe_rl_v2.v63_repair import RepairController, RepairHeads
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.audit_v63_site_power import EVIDENCE
from scripts.direct_service_windows import NOISE, controlled_rollout, setup, strict
from scripts.ranked_dispatch_2h import save_checkpoint
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT
from scripts.report_v63 import comparison
from scripts.train_direct_task_service import branch_evidence, publish
from scripts.train_marginal_task_service import choose_probes, samples
from scripts.train_task_opportunity_head import outcome, steps
from scripts.train_v63 import FIT, PANEL
from scripts.v6_task_value import opening

PHASES = ("battery", "task", "joint")
DEVELOP = (38, 113)
DATES = tuple(i for i in FIT if all(abs(i - j) >= 6 for j in DEVELOP))
TERMINAL = "40e75c9529d9c6fd96cf534de2ada1735b10bee3c70664bb78a2bad71991ceb7"


@lru_cache
def warm_source():
    # The published run can live in its original host worktree.
    for folder in (
        ROOT / "runs/v63_seed0_200k",
        ROOT.parent / "v63-seed0-200k/runs/v63_seed0_200k",
    ):
        path = folder / "boundary.pt"
        if path.is_file():
            if sha(path) != TERMINAL:
                raise ValueError("V6.3 terminal checkpoint hash mismatch")
            actor = MarginalActor()
            actor.load_state_dict(read_checkpoint(path)["policy"])
            return folder, actor.requires_grad_(False).eval()
    raise FileNotFoundError("registered V6.3 seed0 run")


def rollout(
    weights,
    off,
    noise,
    folder,
    *,
    sample,
    placement=True,
    preview=None,
    flip=None,
    stock_value=True,
    group_budget=True,
):
    src, reg, cfg, donor = setup()
    dates, queue = opening(src, reg, off)
    from safe_rl_v2.task_price_head import heads_from

    heads = heads_from(weights)
    heads.load_state_dict(weights)
    if preview is None:
        # The two shared task heads were fitted on pre-placement bids.
        preview = "task_price" not in weights and "solar_bid" not in weights
    ctrl = RepairController(
        donor,
        warm_source()[1],
        heads.eval(),
        noise,
        sample=sample,
        flip=flip,
        placement=placement,
        preview=preview,
        stock_value=stock_value,
        group_budget=group_budget,
    )
    return controlled_rollout(ctrl, cfg, dates, queue, noise, folder, "repair")


def storage_probes(rows, key):
    """Training-only strata. All alternatives start from identical observable information."""
    rng = np.random.default_rng(key)
    pools = {}
    for i, s in enumerate(rows):
        if not s["bounds"]["battery_controllable"]:
            continue
        x = s["reference_controller"]["battery"]["features"]
        if x[5] < 0 and x[4] > 0:
            kind = "solar_charge"
        elif (
            s["grid_kw"] > 1e-7
            and x[3] > 0
            and x[1]
            >= np.quantile(
                [t["price_sgd_per_kwh"] for t in rows[(i // 48) * 48 : (i // 48 + 1) * 48]], 0.75
            )
            / PRICE_REFERENCE
        ):
            kind = "high_discharge"
        elif x[2] > 0 and x[4] > 0:
            kind = "pre_peak"
        else:
            kind = "hold_or_release"
        pools.setdefault(kind, []).append(i)
    return [(kind, int(rng.choice(group))) for kind, group in pools.items()]


def evidence(job, *, preview=None, spill_value=0.0):
    weights, phase, off, noise, folder, sample = job
    torch.set_num_threads(1)

    def run(flip=None):
        return rollout(
            weights,
            off,
            noise,
            folder,
            sample=sample,
            flip=flip,
            preview=phase != "battery" if preview is None else preview,
        )

    original = run()
    slots = steps(original[:4])
    main = outcome(original)
    if main["missed"]:
        raise ValueError(f"late delivery on primary trajectory at {off}")
    probes = []
    if phase in ("battery", "joint"):
        for kind, i in storage_probes(slots, (52, off, noise)):
            probes.append(
                ("battery", kind, i, "battery", slots[i]["reference_controller"]["battery"])
            )
    if phase in ("task", "joint"):
        options = [
            (i, r) for i, r in samples(original) if r["options"][-1] - r["options"][0] > 1e-6
        ]
        for kind, n in choose_probes(original, options, [52, off, noise]):
            i, r = options[n]
            probes.append(("task", kind, i, r["id"], r))

    results = []
    for head, kind, i, key, r in probes:
        alternatives = []
        idx = r["a_raw"]
        for j in range(len(r["law"])):
            try:
                other = original if j == idx else run((slots[i]["task_step"], key, j))
            except ValueError as exc:
                # Preserve physical or delivery failures as unmatched. Programming errors
                # and checkpoint/provenance failures must stop the experiment.
                if not str(exc).startswith(("incomplete trajectory", "R4 periodic physical SOC")):
                    raise
                alternatives.append(dict(matched=False, failure=str(exc)))
                continue
            q = steps(other[:4])[i]
            if head == "task":
                arm = branch_evidence(original, other, i, r)
                if not np.isclose(arm["actual"], idx) or arm["alternate"] != j:
                    raise ValueError("task intervention did not reach the requested raw option")
                physical = arm["service_change"]
            else:

                def prefix(ds, end):
                    return [(s["raw"], s["served"], s["end_kwh"]) for s in steps(ds[:4])[:end]]

                b = q["reference_controller"]["battery"]
                if (
                    prefix(other, i) != prefix(original, i)
                    or b["base"] != r["base"]
                    or b["features"] != r["features"]
                    or b["a_raw"] != j
                    or q["raw"][:-1] != slots[i]["raw"][:-1]
                ):
                    raise ValueError("battery fork changed its opening")
                physical = (
                    q["charge_kwh"]
                    - q["discharge_kwh"]
                    - slots[i]["charge_kwh"]
                    + slots[i]["discharge_kwh"]
                )
            m = outcome(other)
            alternatives.append(
                dict(
                    matched=strict(original, other),
                    bill=m["bill"] - main["bill"],
                    spill=m["spill_kwh"] - main["spill_kwh"],
                    cost=m["wear_bill"]
                    - main["wear_bill"]
                    + spill_value * (m["spill_kwh"] - main["spill_kwh"]),
                    change=float(physical),
                    actual_battery=[q["charge_kwh"], q["discharge_kwh"]],
                )
            )
        results.append(
            dict(
                head=head,
                kind=kind,
                slot=i,
                key=key,
                indices=r["indices"],
                features=r["repair_features"] if head == "task" else r["features"],
                base=r["base"],
                law=r["law"],
                raw=idx,
                logp=r["logp"],
                alternatives=alternatives,
            )
        )
    record = dict(
        off=off,
        noise=noise,
        bill=float(main["bill"]),
        cost=float(main["wear_bill"]),
        probes=results,
        primary_hash=digest([(s["raw"], s["served"], s["end_kwh"]) for s in slots]),
        # Include the full primary raw laws and the separate executed actions for audit.
        primary=[
            dict(
                step=s["task_step"],
                battery=s["reference_controller"]["battery"],
                actual_battery=[s["charge_kwh"], s["discharge_kwh"]],
                choices=[
                    (r["id"], r["law"], r["a_raw"], r["logp"], r["requested"], r["executed"])
                    for r in s["task_decision"]["decisions"]
                    if "law" in r
                ],
            )
            for s in slots
        ],
    )

    # weights_only checkpoints must not depend on NumPy pickle globals.
    return json.loads(json.dumps(record, allow_nan=False, default=lambda x: x.item()))


def comparable(p):
    arms = p["alternatives"]
    return all(a["matched"] for a in arms) and max(abs(a["change"]) for a in arms) > 1e-7


def update(heads, opt, packs, phase):
    selected = [
        p
        for pack in packs
        for p in pack["probes"]
        if comparable(p) and np.ptp([a["cost"] for a in p["alternatives"]]) > 1e-7
    ]
    names = ("battery", "task") if phase == "joint" else (phase,)
    if any(not any(p["head"] == name for p in selected) for name in names):
        raise ValueError("no matched, physically distinct alternatives with a cost signal")
    for epoch in range(8):
        losses = {name: [] for name in names}
        for p in selected:
            old = torch.tensor(p["law"], dtype=torch.float64)
            pred = (
                heads.logits(p["head"], p["features"], p["base"], p["indices"])
                .log_softmax(0)
                .double()
            )
            if epoch == 0 and (
                not torch.allclose(pred, old, atol=2e-5, rtol=0)
                or abs(p["logp"] - p["law"][p["raw"]]) > 2e-5
            ):
                raise ValueError("raw law differs from sampled policy")
            old_prob, new = old.exp(), pred.exp()
            costs = torch.tensor([a["cost"] for a in p["alternatives"]], dtype=torch.float64)
            advantage = 100 * ((old_prob * costs).sum() - costs)
            bounded = torch.maximum(torch.minimum(new, 1.2 * old_prob), 0.8 * old_prob)
            losses[p["head"]].append(-torch.minimum(new * advantage, bounded * advantage).sum())
        loss = sum(torch.stack(values).mean() for values in losses.values()) / len(losses)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return {name: len(values) for name, values in losses.items()}


def config():
    folder, _ = warm_source()
    src, _, cfg, _ = setup()
    original = json.loads((folder / "registration.json").read_text())
    if original["scenario_hash"] != digest(cfg) or original["r6_registration_sha"] != sha(
        src / "registration.json"
    ):
        raise ValueError("V6.3 scenario or R6 donor changed")
    files = [
        "scripts/train_v63_repair.py",
        "safe_rl_v2/v63_repair.py",
        "safe_rl_v2/storage_stock_value.py",
        "envs/ranked_group_power.py",
        "envs/purchased_power_placement.py",
        "safe_rl_v2/marginal_task_service.py",
        "idc_model/allocation.py",
        "envs/ranked_env.py",
        "scripts/direct_service_windows.py",
    ]
    return dict(
        schema=SCHEMA,
        zero_update="inventory budget with 5% donor mass and grid-funded group budgets",
        seed=0,
        scenario_hash=digest(cfg),
        r6_registration_sha=original["r6_registration_sha"],
        v62_terminal_sha=original["v62_seed2_checkpoint_sha256"],
        source_sha=TERMINAL,
        original_registration=sha(folder / "registration.json"),
        code={s: sha(ROOT / s) for s in files},
        fit=list(DATES),
        develop=list(DEVELOP),
        panel=list(PANEL),
        phases=list(PHASES),
        steps_per_phase=3072,
        windows_per_batch=4,
        updates_per_batch=8,
        lr=0.025,
        threshold="nine matched; bill <= V6.2; all nine low up and high down",
    )


def intervention_summary(packs):
    out = {}
    for pk in packs:
        for p in pk["probes"]:
            key = p["head"] + "/" + p["kind"]
            row = out.setdefault(
                key, dict(sampled=0, matched_distinct=0, bill_regret=0.0, cost_regret=0.0)
            )
            row["sampled"] += 1
            if comparable(p):
                row["matched_distinct"] += 1
                for field in ("bill", "cost"):
                    row[field + "_regret"] += -min(a[field] for a in p["alternatives"])
    return out


def peak_ledger(rows):
    slots = steps(rows[:4])
    high = np.zeros(len(slots), dtype=bool)
    prices = np.array([s["price_sgd_per_kwh"] for s in slots])
    for i in range(0, len(slots), 48):
        high[i + np.argsort(prices[i : i + 48], kind="stable")[-12:]] = True
    entries = []
    start = 0
    for i, s in enumerate(slots):
        if not high[i] or (i % 48 and high[i - 1]):
            continue
        prior = slots[start:i]
        lo = s["bounds"]["energy_interval_kwh"][0]
        entries.append(
            dict(
                step=s["task_step"],
                open_kwh=s["bounds"]["start_kwh"],
                usable_kwh=max(0.0, s["bounds"]["start_kwh"] - lo),
                earlier_charge_kwh=sum(t["charge_kwh"] for t in prior),
                earlier_solar_charge_kwh=sum(
                    min(
                        t["charge_kwh"],
                        max(0.0, (t["bounds"]["supply_kw"] - 18.0) * 0.5 - t["idc_kwh"]),
                    )
                    for t in prior
                ),
                earlier_discharge_kwh=sum(t["discharge_kwh"] for t in prior),
            )
        )
        start = i
    return dict(
        entries=entries,
        high_grid_kwh=sum(s["grid_kw"] * 0.5 for i, s in enumerate(slots) if high[i]),
        high_bill=sum(s["purchase_sgd"] for i, s in enumerate(slots) if high[i]),
        high_discharge_kwh=sum(s["discharge_kwh"] for i, s in enumerate(slots) if high[i]),
    )


def panel_window(job):
    offset, folder, states = job
    torch.set_num_threads(1)
    source = warm_source()[0]
    refs = {
        name: [
            d
            for suffix in ("", "_tail")
            for d in traces(source / f"{name}_{offset}{suffix}.json.gz")
        ]
        for name in ("r6", "v62_seed2", "v63")
    }
    expected = json.loads(EVIDENCE.read_text())["scope"]["raw_input_digests"]
    for name in refs:
        for suffix in ("", "_tail"):
            path = source / f"{name}_{offset}{suffix}.json.gz"
            if sha(path) != expected[path.name]:
                raise ValueError(f"original trace changed: {path.name}")
    rows = {}
    models = {}
    for arm, state in states.items():
        ds = rollout(
            state,
            offset,
            NOISE,
            folder,
            sample=False,
            placement=arm != "identity",
            stock_value=arm not in ("identity", "spatial"),
            group_budget=arm != "identity",
            preview=arm not in ("identity", "spatial", "untrained", "battery"),
        )
        models[arm] = ds
        meters = outcome(ds)
        rows[arm] = dict(
            battery=peak_ledger(ds),
            bill=meters["bill"],
            wear_bill=meters["wear_bill"],
            spill_kwh=meters["spill_kwh"],
            site_kwh=sum(s["idc_kwh"] for s in steps(ds)),
            due=meters["due"],
            missed=meters["missed"],
            endpoints=[ds[j]["inventory"]["final_energy_kwh"] for j in (3, 5)],
            comparisons={name: comparison(ref, ds) for name, ref in refs.items()},
        )
        if (
            arm == "identity"
            and max(
                abs(s["purchase_sgd"] - t["purchase_sgd"])
                for s, t in zip(steps(ds), steps(refs["v63"]), strict=True)
            )
            > 1e-7
        ):
            raise ValueError("zero correction does not reproduce V6.3")
    for arm, ref in [
        ("battery", "untrained"),
        ("task", "untrained"),
        ("joint", "untrained"),
        ("joint", "joint_battery"),
        ("joint", "joint_task"),
    ]:
        rows[arm]["comparisons"][ref] = comparison(models[ref], models[arm])
    return dict(offset=offset, arms=rows)


def audited_panel_window(job):
    offset, folder, _ = job
    try:
        result = panel_window(job)
    except ValueError as exc:
        if not str(exc).startswith(("incomplete trajectory", "R4 periodic physical SOC")):
            raise
        result = dict(offset=offset, failure=str(exc))
    result = json.loads(json.dumps(result, allow_nan=False, default=lambda x: x.item()))
    atomic_json(folder / f"panel_{offset}.json", result)
    return result


def run(folder, resume, workers):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    spec = config()
    binding = digest(spec)
    folder.mkdir(exist_ok=resume)
    lock = (folder / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (folder / "manifest.json").exists() and json.loads((folder / "manifest.json").read_text())[
        "status"
    ] == "success":
        raise FileExistsError("completed repair run")
    path = folder / "boundary.pt"
    if resume:
        saved = read_checkpoint(path)
        torch.set_rng_state(saved["generator"])
        for row in saved["history"]:
            if row["journal_sha"] != sha(folder / f"batch_{row['batch']:02}.pt"):
                raise ValueError("saved training journal changed")
        if (
            saved["binding"] != binding
            or digest(json.loads((folder / "registration.json").read_text())) != binding
        ):
            raise ValueError("resume metadata mismatch")
    else:
        atomic_json(folder / "registration.json", spec)
        saved = dict(
            schema=SCHEMA,
            binding=binding,
            batch=0,
            states={},
            history=[],
            initial=RepairHeads().state_dict(),
            generator=torch.get_rng_state(),
            optimizer=None,
        )
        save_checkpoint(path, saved)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n in range(saved["batch"], 12):
                phase = PHASES[n // 4]
                heads = RepairHeads()
                if n % 4:
                    heads.load_state_dict(saved["current"])
                elif phase == "joint":
                    heads.load_state_dict(
                        dict(
                            task=saved["states"]["task"]["task"],
                            battery=saved["states"]["battery"]["battery"],
                        )
                    )
                opt = torch.optim.Adam(heads.parameters(), lr=spec["lr"])
                if n % 4:
                    opt.load_state_dict(saved["optimizer"])
                before = deepcopy(heads.state_dict())
                jobs = []
                for i in range(4):
                    slot = (n % 4) * 4 + i
                    gen = np.random.default_rng([52, slot])
                    off = int(gen.choice(DATES))
                    jobs.append(
                        (before, phase, off, int(gen.integers(10000, 9999999)), folder, True)
                    )
                packs = list(pool.map(evidence, jobs))
                journal = folder / f"batch_{n + 1:02}.pt"
                save_checkpoint(
                    journal, dict(schema=SCHEMA, binding=binding, before=before, packs=packs)
                )
                counts = update(heads, opt, packs, phase)
                saved.update(
                    batch=n + 1,
                    current=heads.state_dict(),
                    optimizer=opt.state_dict(),
                    generator=torch.get_rng_state(),
                )
                saved["history"].append(
                    dict(
                        batch=n + 1,
                        phase=phase,
                        steps=(n + 1) * 768,
                        journal_sha=sha(journal),
                        counts=counts,
                        opportunities=intervention_summary(packs),
                    )
                )
                if n % 4 == 3:
                    saved["states"][phase] = deepcopy(heads.state_dict())
                save_checkpoint(path, saved)
                publish(folder, spec, "running", dict(batch=n + 1), saved["history"])
            states = dict(
                identity=saved["initial"],
                spatial=saved["initial"],
                untrained=saved["initial"],
                **saved["states"],
            )
            states["joint_battery"] = dict(
                task=saved["initial"]["task"], battery=states["joint"]["battery"]
            )
            states["joint_task"] = dict(
                task=states["joint"]["task"], battery=saved["initial"]["battery"]
            )
            dev = {}
            for arm in ("untrained", "battery", "task", "joint"):
                jobs = [(states[arm], "joint", o, 520000 + o, folder, False) for o in DEVELOP]
                dev[arm] = list(pool.map(evidence, jobs))
            save_checkpoint(folder / "development.pt", dict(binding=binding, arms=dev))
            panel = list(pool.map(audited_panel_window, [(o, folder, states) for o in PANEL]))
            panel = json.loads(json.dumps(panel, allow_nan=False, default=lambda x: x.item()))
            report = assess(panel, dev, states)
            atomic_json(folder / "panel.json", panel)
            report = json.loads(json.dumps(report, allow_nan=False, default=lambda x: x.item()))
            publish(folder, spec, "success", report, saved["history"])
    except BaseException as exc:
        publish(
            folder, spec, "failed", dict(batch=saved["batch"], failure=repr(exc)), saved["history"]
        )
        raise


def matched_choice_gain(baseline_probes, state, head, kinds=None):
    """Compare both policies at the very same pre-action state and continuation."""
    heads = RepairHeads()
    heads.load_state_dict(state)
    totals = dict(count=0, old_sgd=0.0, new_sgd=0.0)
    for pack in baseline_probes:
        for p in pack["probes"]:
            if (
                p["head"] != head
                or (kinds is not None and p["kind"] not in kinds)
                or not comparable(p)
            ):
                continue
            cost = torch.tensor([a["cost"] for a in p["alternatives"]], dtype=torch.float64)
            # Only count storage opportunities where changing the actual flow in the
            # direction being diagnosed really reduced the settled bill including wear.
            if head == "battery":
                flow = np.array([a["actual_battery"] for a in p["alternatives"]])
                delta = flow[:, 1] - flow[:, 0]
                if "high_discharge" in kinds:
                    direction = delta > delta[p["raw"]] + 1e-7
                else:
                    direction = delta < delta[p["raw"]] - 1e-7
                if not any(direction & (cost.numpy() < cost[p["raw"]].item() - 1e-7)):
                    continue
            regret = cost - cost.min()
            old = torch.tensor(p["law"], dtype=torch.float64)
            new = heads.logits(head, p["features"], p["base"], p["indices"]).detach()
            for label, logits in (("old_sgd", old), ("new_sgd", new)):
                if head == "task":
                    # Execution resolves exact ties in favor of the larger quantum.
                    selected = len(logits) - 1 - logits.flip((0,)).argmax()
                    totals[label] += regret[selected].item()
                else:
                    totals[label] += (regret @ logits.softmax(0)).item()
            totals["count"] += 1
    totals["saved_sgd"] = totals["old_sgd"] - totals["new_sgd"]
    return totals


def assess(panel, dev, states):
    if any("failure" in p for p in panel) or sorted(p["offset"] for p in panel) != sorted(PANEL):
        return dict(
            qualified=False,
            station_gate=False,
            bill_gap_sgd=None,
            attempted=len(panel),
            matched=sum("failure" not in p for p in panel),
            windows=panel,
        )
    full = [p["arms"]["joint"] for p in panel]
    ref = [r["comparisons"]["v62_seed2"] for r in full]
    valid = (
        sorted(p["offset"] for p in panel) == sorted(PANEL)
        and all(r["matched"] for r in ref)
        and all(not r["missed"] and all(abs(v - 50) < 1e-6 for v in r["endpoints"]) for r in full)
    )
    gap = -sum(r["bill"] for r in ref)
    shift = sum(r["low"] > 1e-7 and r["high"] < -1e-7 for r in ref)
    probes = dev["untrained"]
    choices = dict(
        task=matched_choice_gain(probes, states["joint"], "task"),
        high_discharge=matched_choice_gain(probes, states["joint"], "battery", {"high_discharge"}),
        pre_peak=matched_choice_gain(
            probes, states["joint"], "battery", {"pre_peak", "solar_charge", "hold_or_release"}
        ),
    )
    gates = {k: v["count"] > 0 and v["saved_sgd"] > 1e-7 for k, v in choices.items()}
    for key, arm, base in [
        ("placement", "spatial", "v63"),
        ("task_bill", "joint", "joint_battery"),
        ("battery_bill", "joint", "joint_task"),
    ]:
        comps = [p["arms"][arm]["comparisons"][base] for p in panel]
        gates[key] = all(c["matched"] for c in comps) and sum(c["bill"] for c in comps) > 1e-7
    gates["placement"] &= (
        sum(p["arms"]["spatial"]["site_kwh"] - p["arms"]["identity"]["site_kwh"] for p in panel)
        < -1e-7
    )
    groups = {}
    for label, offsets in (("original_five", PANEL[:5]), ("additional_four", PANEL[5:])):
        selected = [p for p in panel if p["offset"] in offsets]
        groups[label] = {
            arm: dict(
                windows=len(selected),
                matched=sum(
                    p["arms"][arm]["comparisons"]["v62_seed2"]["matched"] for p in selected
                ),
                bill=sum(p["arms"][arm]["bill"] for p in selected),
                vs_v62_bill_saved=sum(
                    p["arms"][arm]["comparisons"]["v62_seed2"]["bill"] for p in selected
                ),
                spill_kwh=sum(p["arms"][arm]["spill_kwh"] for p in selected),
            )
            for arm in states
        }
    return dict(
        groups=groups,
        nine_windows=valid,
        bill_gap_sgd=gap,
        dual_shift_windows=int(shift),
        station_gate=bool(valid and gap <= 0 and shift == len(PANEL)),
        development={arm: intervention_summary(rows) for arm, rows in dev.items()},
        windows=panel,
        component_gates=gates,
        fixed_state_regret=choices,
        qualified=bool(valid and gap <= 0 and shift == len(PANEL) and all(gates.values())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux" or not str(ROOT).startswith("/srv/idc/training/"):
        parser.error("training requires the registered IDC campus training host worktree")
    run(run_path(args.run, ROOT / "runs"), args.resume, args.workers)
