"""One train-only calibration at fresh initialization, before any joint PPO update."""

from copy import deepcopy

import torch

from envs.mixed_cloud import mixed_queue
from evaluation.research_dispatch import ResearchReference
from safe_rl_v2.compute_shift_policy import ComputeShiftPolicy
from scripts.compute_shift_meters import bands, record_jobs, relative
from scripts.diagnose_joint_reversal import run_trajectory
from scripts.r6_task_windows import energy
from scripts.ranked_experiment import atomic_json


def admissible(rows):
    matched = [row for row in rows if row["matched"]]
    if len(rows) != 3 or len(matched) < 2 or any(row["missed"] for row in rows):
        return []
    wear = sum(row["bill_delta"] for row in matched)
    carbon = sum(row["carbon_delta"] for row in matched)
    if max(wear, carbon) > 1e-7 or min(wear, carbon) >= -1e-7:
        return []
    return matched


@torch.no_grad()
def fit_once(policy, cfg, origins, folder, seed):
    """Screen two physical hypotheses on the fresh policy's own trajectories."""
    folder.mkdir()
    teacher = ComputeShiftPolicy()
    initial = policy.state_dict()
    teacher.load_state_dict({key: initial[key].clone() for key in teacher.state_dict()})
    queue = mixed_queue(origins[0])
    windows = []
    with record_jobs():
        for offset in (0, 4, 8):
            dates = origins[offset : offset + 6]
            noise = 41000 + seed + offset
            fixed = run_trajectory(
                ResearchReference("fixed"), cfg, dates, queue, noise, folder, f"fixed_{offset}"
            )
            neutral = run_trajectory(teacher, cfg, dates, queue, noise, folder, f"neutral_{offset}")
            windows.append((offset, dates, queue, noise, bands(fixed), neutral))
            queue = neutral[3]["next_task_queue"]

        record = {}
        for arm in ("battery", "compute"):
            trial = deepcopy(teacher)
            if arm == "battery":
                prior = teacher.storage_logits[0].detach().double().softmax(0)
                preference = 0.1 * prior
                preference[-1] += 0.9  # sixth action follows residual PV after actual service
                trial.storage_logits[0].copy_(preference.log())
            else:
                trial.compute_bias[:3].zero_()
                for regime, choice in enumerate((2, 2, 0)):
                    trial.compute_bias[regime, choice] = 2.5
            measurements = []
            new_windows = []
            for offset, dates, opening, noise, band, parent in windows:
                actual = run_trajectory(
                    trial, cfg, dates, opening, noise, folder, f"{arm}_{offset}"
                )
                delta = relative(parent, actual, band)
                before, after = energy(parent), energy(actual)
                measurements.append(
                    dict(
                        **delta,
                        missed=after["missed"],
                        stored=after["stored"] - before["stored"],
                        extra_high_grid=after["voluntary"] - before["voluntary"],
                    )
                )
                new_windows.append((offset, dates, opening, noise, band, actual))
            evidence = admissible(measurements)
            if arm == "battery":
                accepted = bool(
                    evidence
                    and sum(r["stored"] for r in evidence) > 1e-7
                    and sum(r["extra_high_grid"] for r in evidence) <= 1e-7
                )
            else:
                sums = {
                    band: sum(r["shift"][band] for r in evidence)
                    for band in ("low", "high", "solar")
                }
                accepted = bool(
                    evidence
                    and sums["low"] > 1e-7
                    and sums["high"] < -1e-7
                    and sums["solar"] >= -1e-7
                    and sum(
                        r["same_jobs_high_to_low"] - r["same_jobs_low_to_high"] for r in evidence
                    )
                    > 0.0
                )
            if accepted:
                teacher = trial
                windows = new_windows
            record[arm] = dict(accepted=accepted, windows=measurements)
    policy.initialize_weak_calibration(
        teacher,
        compute_rows=(record["compute"]["accepted"],) * 3 + (False,),
        storage_rows=(record["battery"]["accepted"], False, False),
    )
    record.update(
        offsets=[0, 4, 8],
        initial_calibrated_weight=0.2,
        post_start_refresh=False,
        calibration_actor_steps=12 * 192,
        calibration_settlement_steps=12 * 96,
    )
    atomic_json(folder / "comparisons.json", record)
    return record
