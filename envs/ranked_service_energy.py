"""Frozen reward scales for price dispatch and one settlement per original due job."""

from envs.ranked_dispatch import due_outcomes

# Rounded-up largest absolute daily difference observed under strict work and inventory
# matching in the archived train-only 2h vs rule comparison. Shared by every date.
SCORE_PROTOCOL = dict(
    calibration_file="runs/ranked_dispatch_2h_D1_s0/metrics.parquet",
    calibration_sha256="319236a4dec6662d1408bb9aecc40c8ebf04a374502eb45aaa0316836a442e41",
    sgd_scale=6.0,
    kg_scale=17.0,
    bill_weight=0.5,
    carbon_weight=0.5,
    on_time_points=1.0,
    missed_points=-2.0,
)
BILL_POINTS_PER_SGD = SCORE_PROTOCOL["bill_weight"] / SCORE_PROTOCOL["sgd_scale"]
CARBON_POINTS_PER_KG = SCORE_PROTOCOL["carbon_weight"] / SCORE_PROTOCOL["kg_scale"]


def deadline_scores(due_tasks):
    deferred = due_outcomes(t for t in due_tasks if not t.requires_immediate_response)
    immediate = due_outcomes(t for t in due_tasks if t.requires_immediate_response)
    completed = sum(deferred.values())
    missed = len(deferred) - completed
    # Preserve the original denominator for immediate-response deadline violations.
    immediate_loss = -sum(not ok for ok in immediate.values()) / max(
        1, len(deferred) + len(immediate)
    )
    return dict(
        deferrable_on_time=completed,
        deferrable_missed=missed,
        completion_points=SCORE_PROTOCOL["on_time_points"] * completed,
        miss_points=SCORE_PROTOCOL["missed_points"] * missed,
        immediate_miss_points=immediate_loss,
    )
