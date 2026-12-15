"""Explicitly authorized bounded-primary degradation; pure original-model proofs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from contracts.task_dispatch import build_task_dispatch
from planning.certificates import certify_primary_objective, certify_witness

BOUNDED_PRIMARY_VERSION = "complete-original-AB-bounded-A-timeout-v1"
BOUNDED_PRIMARY_FAILURE = "stage_a_timeout_bounded_feasible"
BOUNDED_PRIMARY_ABSOLUTE_GAP = 0.005


def certify_bounded_primary_gap(result, witness, objective):
    """Certify the fixed allowed gap without claiming primary optimality."""
    proof = dict(
        version=BOUNDED_PRIMARY_VERSION,
        passed=False,
        allowed_absolute_gap=BOUNDED_PRIMARY_ABSOLUTE_GAP,
        primary_optimality_proved=False,
    )
    try:
        x, cost = np.asarray(witness), np.asarray(objective)
        if (
            x.ndim != 1
            or not x.size
            or cost.shape != x.shape
            or any(v.dtype.kind not in "fiub" or not np.isfinite(v).all() for v in (x, cost))
        ):
            return {**proof, "reason": "invalid_primary_candidate_or_objective"}
        for value in (getattr(result, "fun", None), getattr(result, "mip_dual_bound", None)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
            ):
                return {**proof, "reason": "missing_or_nonfinite_primary_bound"}
        checked = certify_primary_objective(result, x, cost, tolerance=BOUNDED_PRIMARY_ABSOLUTE_GAP)
        return {**proof, **checked}
    except (TypeError, ValueError, OverflowError):
        return {**proof, "reason": "invalid_primary_numeric_evidence"}


def certify_bounded_primary_execution(
    *,
    snapshot,
    x,
    lb,
    ub,
    integrality,
    a_matrix,
    a_lower,
    a_upper,
    b_lb,
    b_ub,
    b_matrix,
    b_lower,
    b_upper,
    primary_result,
    primary_objective,
    stage_a_status,
    stage_b_status,
    inventory_enabled,
    executor_consistent,
    task_validator,
):
    """Accept only the same A point rechecked against BOTH complete original models."""
    proof = dict(
        version=BOUNDED_PRIMARY_VERSION,
        passed=False,
        primary_optimality_proved=False,
        economic_optimality_proved=False,
        stage_a_status=stage_a_status,
        stage_b_status=stage_b_status,
        execution_source="stage_a",
    )
    if (
        inventory_enabled is not True
        or executor_consistent is not True
        or stage_a_status != "time_limit"
        or stage_b_status != "not_run"
        or snapshot.current_execution_power is None
    ):
        return None, {**proof, "reason": "outside_authorized_scope"}
    point, original_a = certify_witness(x, lb, ub, integrality, a_matrix, a_lower, a_upper)
    proof["complete_original_A"] = original_a
    if point is None or not np.array_equal(point, x):
        return None, {**proof, "reason": "unchanged_original_A_not_certified"}
    point, original_b = certify_witness(point, b_lb, b_ub, integrality, b_matrix, b_lower, b_upper)
    proof["complete_original_B"] = original_b
    if point is None or not np.array_equal(point, x):
        return None, {**proof, "reason": "unchanged_complete_original_B_not_certified"}
    gap = certify_bounded_primary_gap(primary_result, point, primary_objective)
    proof["primary_gap"] = gap
    if not gap["passed"]:
        return None, {**proof, "reason": "primary_gap_not_certified"}
    task_check = task_validator(point.copy())
    proof["strict_tasks"] = {
        k: task_check[k] for k in ("passed", "reason", "semantics_version") if k in task_check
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
    return point, {**proof, "passed": True, "reason": "bounded_A_complete_AB_certified"}


def bounded_primary_record_proved(row):
    """Verify serialized proof completeness and recompute its gap at every consumer."""
    audit = row.get("inventory_audit", {})
    p = audit.get("bounded_primary_certificate", {})
    gap = p.get("primary_gap", {})
    if any(
        audit.get(key, {}).get("passed") is False
        for key in (
            "reachability_witness",
            "native_stage_b_objective_certificate",
            "stage_b_objective_certificate",
            "polished_economic_objective_certificate",
        )
    ):
        return False
    if not (
        row.get("passed") is True
        and row.get("stage_a_status") == "time_limit"
        and row.get("stage_b_status") == "not_run"
        and row.get("execution_source") == "stage_a"
        and row.get("candidate_check", {}).get("passed") is True
        and p.get("version") == BOUNDED_PRIMARY_VERSION
        and p.get("passed") is True
        and p.get("primary_optimality_proved") is False
        and p.get("economic_optimality_proved") is False
        and p.get("stage_a_status") == "time_limit"
        and p.get("stage_b_status") == "not_run"
        and p.get("execution_source") == "stage_a"
        and all(
            p.get(k, {}).get("passed") is True
            for k in (
                "complete_original_A",
                "complete_original_B",
                "strict_tasks",
                "strict_dispatch",
            )
        )
        and all(
            audit.get(k, {}).get("passed") is True for k in ("stage_a_witness", "execution_witness")
        )
        and gap.get("version") == BOUNDED_PRIMARY_VERSION
        and gap.get("passed") is True
        and gap.get("primary_optimality_proved") is False
        and gap.get("allowed_absolute_gap") == BOUNDED_PRIMARY_ABSOLUTE_GAP
    ):
        return False
    checked = certify_bounded_primary_gap(
        SimpleNamespace(fun=gap.get("reported_objective"), mip_dual_bound=gap.get("lower_bound")),
        np.array([gap.get("objective")]),
        np.array([1.0]),
    )
    return bool(checked["passed"] and gap.get("absolute_gap") == checked.get("absolute_gap"))


def bounded_primary_execution_proved(
    *,
    stage_a_status,
    stage_b_status,
    execution_source,
    inventory_audit,
    candidate_check,
    task_dispatch,
):
    return task_dispatch is not None and bounded_primary_record_proved(
        dict(
            passed=True,
            stage_a_status=stage_a_status,
            stage_b_status=stage_b_status,
            execution_source=execution_source,
            inventory_audit=inventory_audit,
            candidate_check=candidate_check,
        )
    )
