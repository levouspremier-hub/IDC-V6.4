"""User-authorized rejected-B recovery; pure proof, no solve or point repair."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from contracts.task_dispatch import build_task_dispatch
from planning.certificates import (
    NUMERIC_CONTRACT_VERSION,
    certify_primary_objective,
    certify_witness,
)

RETAINED_PRIMARY_VERSION = "complete-original-B-certified-optimal-A-retention-v2"
RETAINED_PRIMARY_FAILURE = "stage_b_infeasible_certified_a"
UNVERIFIED_PRIMARY_FAILURE = "stage_b_unverified_certified_a"


def secondary_witness_rejected(certificate):
    """Only an explicit final original-witness rejection authorizes this scope."""
    return (isinstance(certificate, dict)
            and certificate.get("version") == NUMERIC_CONTRACT_VERSION
            and certificate.get("passed") is False
            and certificate.get("reason") in
            ("canonical_primal_infeasible", "semantic_primal_infeasible"))


def certify_retained_primary(
    *,
    snapshot,
    x,
    lb,
    ub,
    integrality,
    matrix,
    row_lower,
    row_upper,
    primary_result,
    primary_objective,
    tolerance,
    stage_a_status,
    stage_b_status,
    inventory_enabled,
    executor_consistent,
    task_validator,
    rejected_b_certificate=None,
):
    """Recheck an unchanged optimal A against complete original B and dispatch.

    The caller supplies the SAME complete B geometry used for final execution
    certification. Its SOC dynamics/initial/terminal, current measured power and
    primary offset band stay mandatory. No economic optimum is inferred from A.
    """
    proof = dict(
        version=RETAINED_PRIMARY_VERSION,
        passed=False,
        economic_optimality_proved=False,
        stage_a_status=stage_a_status,
        stage_b_status=stage_b_status,
    )
    if (
        inventory_enabled is not True
        or executor_consistent is not True
        or stage_a_status != "optimal"
        or not (stage_b_status == "infeasible" or
                (stage_b_status == "optimal" and
                 secondary_witness_rejected(rejected_b_certificate)))
        or snapshot.current_execution_power is None
    ):
        return None, {**proof, "reason": "outside_authorized_scope"}
    if stage_b_status == "optimal":
        proof["rejected_b_certificate"] = deepcopy(rejected_b_certificate)
    point, numeric = certify_witness(x, lb, ub, integrality, matrix, row_lower, row_upper)
    proof["complete_original_B"] = numeric
    if point is None or not np.array_equal(point, x):
        return None, {**proof, "reason": "original_B_or_unchanged_A_not_certified"}
    primary = certify_primary_objective(
        primary_result, point, primary_objective, tolerance=tolerance
    )
    proof["primary_optimality"] = primary
    if not primary["passed"]:
        return None, {**proof, "reason": "primary_optimality_not_certified"}
    task_check = task_validator(point.copy())
    proof["strict_tasks"] = {
        key: task_check[key]
        for key in ("passed", "reason", "semantics_version")
        if key in task_check
    }
    if task_check.get("passed") is not True:
        return None, {**proof, "reason": "strict_task_or_capacity_failure"}
    N, G, H = (
        len(snapshot.tasks),
        len(snapshot.group_work_capacity),
        snapshot.planning_horizon_steps,
    )
    base = N * G * H
    charge, discharge = point[base + 5 * H : base + 6 * H], point[base + 6 * H : base + 7 * H]
    if (
        np.any(charge < 0.0)
        or np.any(discharge < 0.0)
        or np.any((charge > 0.0) & (discharge > 0.0))
    ):
        return None, {**proof, "reason": "strict_storage_exclusion_failure"}
    storage = float(
        discharge[0] / snapshot.bess_discharge_power_max_kw
        - charge[0] / snapshot.bess_charge_power_max_kw
    )
    try:
        build_task_dispatch(
            snapshot, point[:base].reshape(N, G, H).transpose(2, 0, 1), storage_action=storage
        )
    except ValueError as error:
        return None, {
            **proof,
            "strict_dispatch": {"passed": False, "reason": str(error)},
            "reason": "strict_dispatch_failure",
        }
    proof["strict_dispatch"] = {"passed": True}
    return point, {**proof, "passed": True, "reason": "optimal_A_complete_B_certified"}


def retention_execution_proved(
    *,
    stage_a_status,
    stage_b_status,
    execution_source,
    inventory_audit,
    candidate_check,
    task_dispatch,
):
    """Require producer proof AND final execution checks at the corrector boundary."""
    p = inventory_audit.get("retained_primary_certificate", {})
    return bool(
        stage_a_status == "optimal"
        and p.get("stage_a_status") == stage_a_status
        and p.get("stage_b_status") == stage_b_status
        and (stage_b_status == "infeasible" or
             (stage_b_status == "optimal"
              and secondary_witness_rejected(p.get("rejected_b_certificate"))
              and inventory_audit.get("rejected_secondary_witness") == p["rejected_b_certificate"]
              and inventory_audit.get("execution_witness", {}).get("passed") is True))
        and execution_source == "stage_a"
        and task_dispatch is not None
        and candidate_check.get("passed") is True
        and p.get("version") == RETAINED_PRIMARY_VERSION
        and p.get("passed") is True
        and p.get("economic_optimality_proved") is False
        and all(
            p.get(key, {}).get("passed") is True
            for key in (
                "complete_original_B",
                "primary_optimality",
                "strict_tasks",
                "strict_dispatch",
            )
        )
    )
