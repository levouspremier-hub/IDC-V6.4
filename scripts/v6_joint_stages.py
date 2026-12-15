"""Compare frozen joint-PPO checkpoints on the six registered training windows."""

from collections import defaultdict

import numpy as np
import torch

from evaluation.research_dispatch import ResearchReference
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.r6_task_windows import energy, read_days
from scripts.r6_task_windows import policy as reference
from scripts.ranked_experiment import atomic_json, digest
from scripts.report_storage_wait_million import read
from scripts.storage_wait_service import DATES, NOISE
from scripts.v6_task_value import opening, registered


class FixedTasksStorage:
    """A frozen evaluation controller. Both arms use EDF and one common battery draw per slot."""

    pv_following_action = True

    def __init__(self, policy, noise):
        self.model = policy
        self.rng = torch.Generator().manual_seed(noise)
        self.tasks = ResearchReference("fixed")

    @torch.no_grad()
    def act_env(self, env, state):
        raw, order, detail = self.tasks.act_env(env, state)
        ci = self.model.compute_support.tolist().index(float(raw[0]))
        conditional = self.model.parameters_for(state)[0][3:].reshape(3, 6)[ci].double().softmax(0)
        draw = torch.rand((), dtype=torch.float64, generator=self.rng)
        index = int(torch.searchsorted(conditional.cumsum(0), draw).clamp_max(5))
        raw[-1] = float(self.model.battery_support[index])
        return raw, order, detail


def stage_case(job):
    """Reference traces are created once, all later loads check their recorded hashes."""
    from safe_rl_v2.v6_joint_ppo import PROTOCOL, JointPPOPolicy

    folder, stage, offset, noise = job
    cfg = read(folder / "registration.json")
    archive, historical, _ = registered("R6")
    dates, queue = opening(archive, historical, offset)
    out = folder / "stages"
    prefix = f"{offset}_{noise}_"
    hashes_path = out / (prefix + "references.json")
    new = stage == "fitted"
    hashes = {} if new else read(hashes_path)
    arms = {}
    for name in ("fixed", "joint_rule", "R6", "fitted", stage, "edf_R6", "edf_" + stage):
        if name in arms:
            continue
        tag = prefix + name
        paths = [out / (tag + ".json.gz"), out / (tag + "_tail.json.gz")]
        if not new and name not in (stage, "edf_" + stage):
            for f in paths:
                if sha(f) != hashes[f.name]:
                    raise ValueError("frozen stage reference changed")
            arms[name] = read_days(out, tag)
            continue
        source_name = name.removeprefix("edf_")
        if name in ("fixed", "joint_rule"):
            model = ResearchReference(name)
        elif source_name == "R6":
            model = reference("R6")
        else:
            ck = read_checkpoint(folder / (source_name + ".pt"))
            if ck["schema"] != PROTOCOL or ck["binding"] != digest(cfg):
                raise ValueError("stage checkpoint belongs to another training registration")
            model = JointPPOPolicy()
            model.load_state_dict(ck["policy"], strict=True)
        if name.startswith("edf_"):
            model = FixedTasksStorage(model, noise)
        with record_jobs():
            arms[name] = run_trajectory(model, cfg["config"], dates, queue, noise, out, tag)
        if new:
            hashes.update({f.name: sha(f) for f in paths})
    if new:
        atomic_json(hashes_path, hashes)
    band = bands(arms["fixed"])
    result = {}
    for ref in ("fixed", "joint_rule", "R6", "fitted"):
        delta = relative(arms[ref], arms[stage], band)
        result[ref] = dict(
            matched=delta["matched"],
            low=delta["shift"]["low"],
            high=delta["shift"]["high"],
            solar=delta["shift"]["solar"],
            net=delta["same_jobs_high_to_low"] - delta["same_jobs_low_to_high"],
        )
    return dict(
        offset=offset,
        execution_seed=noise,
        queue_sha256=digest(queue),
        comparisons=result,
        fixed_task_battery_matched=compare(arms["edf_R6"], arms["edf_" + stage])["matched"],
        meters={k: energy(v) for k, v in arms.items()},
    )


def fraction(rows, arm, meter, denominator):
    total = sum(row["meters"][arm][denominator] for row in rows)
    return sum(row["meters"][arm][meter] for row in rows) / total if total > 0 else None


def assess_stage(rows, stage):
    if {(r["offset"], r["execution_seed"]) for r in rows} != {
        (d, n) for d in DATES for n in NOISE
    } or len(rows) != 18:
        raise ValueError("incomplete stage evaluation")
    summary = {}
    for ref in ("fixed", "joint_rule", "R6", "fitted"):
        matched = [r for r in rows if r["comparisons"][ref]["matched"]]
        savings = {}
        for k in ("bill", "wear_bill", "carbon"):
            denominator = sum(r["meters"][ref][k] for r in matched)
            savings[k] = (
                1 - sum(r["meters"][stage][k] for r in matched) / denominator
                if denominator > 0
                else None
            )
        by_date = defaultdict(list)
        for r in matched:
            by_date[r["offset"]].append(r["comparisons"][ref])
        # All execution seeds on a date must pass the matching test for the date-level acceptance.
        dates = {
            d: {k: float(np.mean([x[k] for x in group])) for k in ("low", "high", "solar", "net")}
            for d, group in by_date.items()
            if len(group) == len(NOISE)
        }
        nets = [d["net"] for d in dates.values()]
        lower = (
            float(
                np.quantile(
                    np.random.default_rng(916).choice(nets, (20000, len(nets))).mean(1), 0.05
                )
            )
            if nets
            else None
        )
        n_good = sum(x["low"] > 1e-7 and x["high"] < -1e-7 for x in dates.values())
        summary[ref] = dict(
            matched=len(matched),
            total=len(rows),
            savings=savings,
            dates=dates,
            good_dates=n_good,
            net_lower95=lower,
            shift_pass=len(dates) >= 5 and n_good >= 0.8 * len(dates) and lower > 0.0,
        )
    batt = {}
    for arm in ("R6", stage, "edf_R6", "edf_" + stage):
        batt[arm] = dict(
            uptake=fraction(rows, arm, "stored", "available"),
            all_uptake=fraction(rows, arm, "stored", "spare"),
            high_coverage=fraction(rows, arm, "discharge", "deficit"),
            **{
                k: sum(r["meters"][arm][k] for r in rows)
                for k in (
                    "stored",
                    "available",
                    "spare",
                    "direct",
                    "discharge",
                    "deficit",
                    "voluntary",
                    "missed",
                    "due",
                )
            },
        )
    current, prior = batt[stage], batt["R6"]
    cover_valid = current["high_coverage"] is not None and prior["high_coverage"] is not None
    battery_ok = (
        current["uptake"] is not None
        and prior["uptake"] is not None
        and current["uptake"] >= 0.95
        and current["uptake"] + 0.01 >= prior["uptake"]
        and cover_valid
        and current["high_coverage"] + 0.01 >= prior["high_coverage"]
        and current["voluntary"] <= prior["voluntary"] + 1e-7
    )
    r6 = summary["R6"]["savings"]
    economy = r6["bill"] is not None and r6["bill"] >= 0.03 and r6["carbon"] >= 0.01
    edf_dates = [
        d for d in DATES if all(r["fixed_task_battery_matched"] for r in rows if r["offset"] == d)
    ]
    covered = len(summary["R6"]["dates"]) >= 5 and len(edf_dates) >= 5
    return dict(
        comparisons=summary,
        economic_and_fixed_task_coverage=covered,
        fixed_task_complete_dates=edf_dates,
        battery=batt,
        battery_pass=battery_ok,
        strict_service_pass=current["missed"] == 0,
        r6_economic_pass=economy,
        fixed_task_battery_matched=sum(r["fixed_task_battery_matched"] for r in rows),
        joint_coverage_defined=cover_valid,
        engineering_pass=bool(
            summary["joint_rule"]["shift_pass"]
            and battery_ok
            and economy
            and covered
            and current["missed"] == 0
        ),
    )


def stage_progress(folder, labels):
    """Keep the date and execution identities fixed across all comparisons with the weak start."""
    stages = {label: read(folder / "stages" / (label + ".json"))["cases"] for label in labels}
    indexed = {k: {(r["offset"], r["execution_seed"]): r for r in v} for k, v in stages.items()}
    keys = sorted(
        set.intersection(
            *[
                {key for key, row in panel.items() if row["comparisons"]["fitted"]["matched"]}
                for panel in indexed.values()
            ]
        )
    )
    trajectory = {}
    for label, panel in indexed.items():
        rows = [panel[key] for key in keys]
        totals = {}
        for metric in ("bill", "wear_bill", "carbon"):
            baseline = sum(x["meters"]["fitted"][metric] for x in rows)
            actual = sum(x["meters"][label][metric] for x in rows)
            totals[metric] = (baseline - actual) / baseline if baseline > 0 else None
        shifts = [r["comparisons"]["fitted"] for r in rows]
        trajectory[label] = dict(
            savings_vs_fitted=totals,
            mean_net_task_shift_vs_fitted=float(np.mean([x["net"] for x in shifts]))
            if shifts
            else None,
            realized_uptake=fraction(rows, label, "stored", "available"),
        )
    return dict(common_cases=keys, stages=trajectory)


def evaluate_stage(folder, stage, pool):
    out = folder / "stages"
    out.mkdir(exist_ok=True)
    jobs = [(folder, stage, d, n) for d in DATES for n in NOISE]
    rows = list(map(stage_case, jobs) if pool is None else pool.map(stage_case, jobs))
    result = assess_stage(rows, stage)
    atomic_json(out / (stage + ".json"), dict(summary=result, cases=rows))
    return result
