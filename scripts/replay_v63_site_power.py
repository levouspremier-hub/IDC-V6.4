"""Train-calendar spatial ablations with a sealed first day, live queues and a common tail."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from envs.pv_surplus_control import configure as configure_solar
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.booked_task_dispatch import BookedTaskDispatch
from safe_rl_v2.grid_pv_control import configure
from safe_rl_v2.marginal_task_service import MarginalActor, MarginalController
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import compare, sha
from scripts.audit_v63_site_power import RUN, SCENARIO, days, verify_sources
from scripts.compute_shift_meters import record_jobs
from scripts.direct_service_windows import NOISE
from scripts.ranked_experiment import Episode
from scripts.ranked_train_inputs import ROOT, registered
from scripts.report_v63 import comparison
from scripts.train_grid_pv_control import sequence
from scripts.train_task_opportunity_head import outcome, steps
from scripts.train_v63 import PANEL, SPEC


class SpatialFactors(BookedTaskDispatch):
    """Keep the final policy tensors and control the two spatial stages independently."""

    def placement(self, env, t):
        compact, relocate, concentrate = super().placement(env, t)
        return self.post and compact, self.pre and relocate, self.pre and concentrate


class DonorTape:
    """Hold donor compute and battery draws fixed. Only priorities of visible jobs are used."""

    pv_following_action = True

    def __init__(self, slots):
        self.slots = {s["task_step"]: s for s in slots}
        self.step = None
        self.new_priority_slots = 0

    def act(self, state, generator, rank, deterministic):
        logged = self.slots[self.step]
        ids = set(state.ids)
        order = [i for i in logged["order"] if i in ids]
        unseen = ids.difference(order)
        if unseen:
            self.new_priority_slots += 1
            order.extend(sorted(unseen))
        recorded = logged["reference_controller"]
        action = [recorded["donor_gate"]] * 20 + [recorded["raw_battery"]]
        return (
            torch.tensor(action, dtype=torch.float32),
            tuple(state.ids.index(i) for i in order),
            None,
            None,
        )


class Transfer(MarginalController):
    def act_env(self, env, state):
        self.donor.step = env.task_step
        return super().act_env(env, state)

    def placement(self, env, t):
        return BookedTaskDispatch.placement(self, env, t)


def controller(arm, mode, original):
    if arm == "v63":
        actor = MarginalActor()
        actor.load_state_dict(read_checkpoint(RUN / "boundary.pt")["policy"])
        policy = Transfer(DonorTape(steps(original[:4])), actor.eval(), "solar_reserved", NOISE)
        policy.booked_setting = (7 if mode == "spatial" else 0, 0)
        policy.extra_group_swaps = 2 if mode == "spatial" else 0
        return policy

    path = ROOT / "runs/r62_replica_s2_final/final.pt"
    if sha(path) != SPEC["v62_seed2_checkpoint_sha256"]:
        raise ValueError("V6.2 reference changed")
    policy = SpatialFactors()
    policy.load_state_dict(read_checkpoint(path)["policy"])
    policy.pre = mode in ("native", "pre")
    policy.post = mode in ("native", "post")
    policy.precise_terminal_meter = True
    if not policy.post:
        policy.task_energy_setting[0] = 0
    return policy.eval()


def replay(arm, mode, off, original, peer, cfg, scratch):
    policy = controller(arm, mode, original)
    first = original[0]
    choose = Episode.choose

    def common_noise(env, obs):
        if env.rng is not None:
            env.rng.manual_seed(NOISE * 100000 + env.task_step)
        return choose(env, obs)

    with (
        torch.no_grad(),
        forbid_online_optimization(),
        patch.object(Episode, "choose", common_noise),
        record_jobs(),
    ):
        head, _, energy, queue = sequence(
            policy,
            cfg,
            torch.Generator().manual_seed(NOISE),
            [r["origin"] for r in original[1:4]],
            scratch,
            f"{arm}-{mode}-{off}",
            queue=first["next_task_queue"],
            energy=first["inventory"]["final_energy_kwh"],
            persist=False,
        )
        tail, _, _, _ = sequence(
            ResearchReference("fixed"),
            cfg,
            None,
            [r["origin"] for r in original[4:]],
            scratch,
            f"{arm}-{mode}-{off}-tail",
            queue=queue,
            energy=energy,
            persist=False,
        )
    updated = [first, *head, *tail]
    before, after = steps(original), steps(updated)
    strict = compare(original, updated)
    m = outcome(updated)
    site = sum(q["idc_kwh"] for q in after)
    error = {
        k: max(abs(x[k] - y[k]) for x, y in zip(before, after, strict=True))
        for k in ("completed_work", "purchase_sgd", "end_kwh", "idc_kwh")
    }
    if mode == "native" and max(error.values()) > 1e-7:
        raise ValueError(f"Could not reproduce original {arm} at {off}: {error}")
    if (
        not strict["matched"]
        or m["missed"]
        or any(
            abs(day["inventory"]["final_energy_kwh"] - 50.0) > 1e-7 for day in (head[-1], tail[-1])
        )
    ):
        raise ValueError(f"Delivery or terminal inventory differs for {arm}/{mode}/{off}")
    row = dict(
        site_kwh=site,
        site_saved_kwh=sum(s["idc_kwh"] for s in before) - site,
        vs_native=comparison(original, updated),
        due=int(m["due"]),
        missed=int(m["missed"]),
        task_max_error=strict["per_task_max_work_delta"],
        terminal_kwh=energy,
        final_kwh=tail[-1]["inventory"]["final_energy_kwh"],
    )
    if mode == "native":
        row["max_slot_errors"] = error
    if arm == "v63":
        row["unseen_priority_slots"] = policy.donor.new_priority_slots
        row["vs_v62"] = comparison(peer, updated)
    return row


def audit():
    verify_sources()
    torch.set_num_threads(1)
    cfg = configure(registered()[2])
    cfg["research_scenario"] = SCENARIO
    cfg["training"].update(pv_following_action=True, deadline_reservation="restore-aware-exact-v2")
    configure_solar(cfg)
    result = {}
    with TemporaryDirectory(prefix="v63-spatial-diagnosis-") as tmp:
        for off in PANEL:
            source = {arm: days(arm, off) for arm in ("v63", "v62_seed2")}
            result[off] = {}
            for arm, modes in (
                ("v62_seed2", ("native", "none", "pre", "post")),
                ("v63", ("native", "spatial")),
            ):
                result[off][arm] = {
                    mode: replay(arm, mode, off, source[arm], source["v62_seed2"], cfg, Path(tmp))
                    for mode in modes
                }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    result = audit()
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
