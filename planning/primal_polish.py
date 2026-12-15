"""固定整数 LP 抛光职责（M6.P2C-AX 抽取）。

本模块包含**既有的一次固定整数 LP 抛光与储能模式选择**，最初原样自
``planning/numeric_contract.py``（提交 ``4e382fd``，文件 SHA
``bfc495c7f54c5caff612bec55eb582898ebf2cce6be597aefb00cf25f70897ce``）移出：
函数签名、默认值与模式选择沿用该抽取版本。KW 的 v5 在固定整数后仅省去
精确固定为零的列，显式指定单线程，返回后补全原坐标并使用原认证与语义检查。

- 认证职责仍由 ``planning.certificates`` 提供（本模块按同名绑定引用它们）；
- 本模块**不反向依赖** ``planning.numeric_contract``，避免循环；
- ``planning.numeric_contract`` 显式再导出同一批对象，旧导入继续可用。

职责分离与 v5 映射均不改变原模型、容差或模式选择，也不增加求解或重试。
"""

from __future__ import annotations

import numpy as np

from contracts.native_execution import NATIVE_SOLVER_THREADS
from planning.certificates import PRIMAL_WITNESS_TOLERANCE, certify_witness
from planning.fixed_zero_columns import compact_zero_fixed_columns

FIXED_INTEGER_POLISH_VERSION = 'capacity-supported-zero-mapped-single-thread-lp-v5'


def certify_or_polish_witness(x, lb, ub, integrality, matrix, row_lb, row_ub, *,
                              objective, remaining, storage_modes=None,
                              storage_requirements=(True, True), storage_required_power=None,
                              witness_validator=None, witness_normalizer=None):
    """One fixed-integer LP for a near-integer witness; never relax the original model.

    Exact admissible witnesses take no extra solve. A supplied original-semantics
    verifier may also reject a matrix-tolerated witness; it can trigger the same
    single LP, and its output must satisfy that verifier too. An explicit caller
    normalizer can construct an actual-debit witness for a rejected native point;
    it must pass the unchanged original matrix, objective and semantic checks.
    Raw native values are never mutated or accepted by clipping.
    An excessive integer deviation, nonfinite
    candidate, or expired shared deadline cannot trigger polishing. A required
    net inventory direction can select a storage mode consistent with a single
    positive flow; the resulting integer candidate is NOT itself accepted. LP output
    must pass the same strict original-matrix certificate as every other witness.
    """
    import time

    import scipy.optimize
    from scipy.sparse import vstack

    def validate(witness, certificate):
        if witness is None or witness_validator is None:
            return witness, certificate
        # The verifier owns a copy and cannot mutate a certified solver vector.
        proof = witness_validator(np.array(witness, copy=True))
        if not isinstance(proof, dict) or type(proof.get('passed')) is not bool:
            raise ValueError('witness_validator requires an explicit boolean proof')
        summary = {key: proof[key] for key in ('passed', 'reason', 'semantics_version')
                   if key in proof}
        checked = {**certificate, 'witness_validation': summary}
        if not proof['passed']:
            return None, {**checked, 'passed': False, 'reason': 'semantic_primal_infeasible',
                          'original_matrix_certificate': certificate}
        return witness, checked

    def certify(candidate):
        canonical, matrix_certificate = certify_witness(
            candidate, lb, ub, integrality, matrix, row_lb, row_ub)
        witness, checked = validate(canonical, matrix_certificate)
        if witness is not None or canonical is None or witness_normalizer is None:
            return witness, checked
        proposed, refinement = witness_normalizer(np.array(canonical, copy=True))
        if proposed is None:
            return witness, checked
        refined, certificate = validate(*certify_witness(
            proposed, lb, ub, integrality, matrix, row_lb, row_ub))
        if refined is None:
            return witness, {**checked, 'normalization_rejected': certificate}
        delta = float(np.asarray(objective) @ refined - np.asarray(objective) @ canonical)
        if not np.isfinite(delta) or abs(delta) > PRIMAL_WITNESS_TOLERANCE:
            return witness, {**checked, 'normalization_objective_delta': delta}
        return refined, {**certificate, 'task_ledger_normalization': {
            **refinement, 'objective_delta': delta}, 'original_certificate': checked}

    witness, original = certify(x)
    if witness is not None or original['reason'] not in (
            'canonical_primal_infeasible', 'semantic_primal_infeasible'):
        return witness, original
    if max(original['bound_residual'], original['row_residual']) > 1e-6:
        return None, original
    budget = remaining()
    if budget is not None:
        if isinstance(budget, (bool, np.bool_)) or not np.isfinite(float(budget)):
            raise ValueError(f"remaining budget 必须是有限数值，实际 {budget!r}")
        if budget <= 0.:
            return None, original
    started = time.perf_counter()
    mask = np.asarray(integrality) != 0
    assignment = np.rint(np.asarray(x))
    mode_changes = []
    support_needed = storage_requirements
    nearest_capacity = None
    if storage_modes is not None and storage_required_power is not None:
        import math
        modes, charges, discharges = storage_modes
        # Net energy demand alone does not require every positive ghost flow's
        # mode. Retain nearest integers when their ORIGINAL power bounds already
        # support that demand. Capacity is a necessary condition only; the sole
        # complete LP still has to certify every original row and objective.
        nearest_capacity = (
            float(np.nextafter(math.fsum(float(ub[c]) for z, c in
                  zip(modes, charges, strict=True) if assignment[z] == 1.), np.inf)),
            float(np.nextafter(math.fsum(float(ub[d]) for z, d in
                  zip(modes, discharges, strict=True) if assignment[z] == 0.), np.inf)))
        support_needed = tuple(bool(required and capacity < power) for
                               required, capacity, power in zip(
                                   storage_requirements, nearest_capacity,
                                   storage_required_power, strict=True))
    if storage_modes is not None:
        for mode, charge, discharge in zip(*storage_modes, strict=True):
            old = assignment[mode]
            selection_reason = 'required_inventory_positive_flow'
            if support_needed[0] and x[charge] > 0. and x[discharge] <= 0.:
                assignment[mode] = 1.
            elif support_needed[1] and x[discharge] > 0. and x[charge] <= 0.:
                assignment[mode] = 0.
            elif x[charge] == 0. and x[discharge] == 0. and x[mode] != old:
                # A fractional mode can support the inventory cover even with
                # zero local flow. Nearest rounding can remove that support and
                # leave an infeasible fixed pattern. Select the required domain
                # before the ONLY LP; this does not certify or accept the ghost.
                # Exact modes, opposite nonzero flows and neutral SOC are intact.
                selection_reason = 'required_inventory_fractional_zero_flow_support'
                if support_needed[0] and x[mode] > 0.:
                    assignment[mode] = 1.
                elif support_needed[1] and x[mode] < 1.:
                    assignment[mode] = 0.
            if assignment[mode] != old:
                mode_changes.append({'variable': int(mode), 'raw_mode': float(x[mode]),
                                     'nearest_integer': float(old),
                                     'selected_mode': float(assignment[mode]),
                                     'selection_reason': selection_reason,
                                     'charge_kw': float(x[charge]),
                                     'discharge_kw': float(x[discharge])})
    fixed = assignment[mask]
    lower, upper = np.array(lb, copy=True), np.array(ub, copy=True)
    if np.any(fixed < lower[mask]) or np.any(fixed > upper[mask]):
        return None, original
    lower[mask] = upper[mask] = fixed
    native = compact_zero_fixed_columns(
        np.asarray(objective), matrix, np.asarray(integrality),
        scipy.optimize.Bounds(lower, upper))
    native_matrix = native.matrix
    row_lower, row_upper = np.asarray(row_lb), np.asarray(row_ub)
    equal = np.isfinite(row_lower) & (row_lower == row_upper)
    finite_upper = np.isfinite(row_upper) & ~equal
    finite_lower = np.isfinite(row_lower) & ~equal
    inequalities = vstack([native_matrix[finite_upper], -native_matrix[finite_lower]],
                         format='csr')
    inequality_rhs = np.r_[row_upper[finite_upper], -row_lower[finite_lower]]
    options = {'primal_feasibility_tolerance': PRIMAL_WITNESS_TOLERANCE,
               'dual_feasibility_tolerance': PRIMAL_WITNESS_TOLERANCE,
               'random_seed': 0, 'parallel': False, 'threads': NATIVE_SOLVER_THREADS}
    budget = remaining()  # Assembly shares the same deadline too.
    if budget is not None:
        if isinstance(budget, (bool, np.bool_)) or not np.isfinite(float(budget)):
            raise ValueError(f"remaining budget 必须是有限数值，实际 {budget!r}")
        if budget <= 0.:
            return None, original
        options['time_limit'] = budget
    result = scipy.optimize.linprog(
        c=native.objective, A_eq=native_matrix[equal], b_eq=row_lower[equal],
        A_ub=inequalities, b_ub=inequality_rhs,
        bounds=np.column_stack([native.bounds.lb, native.bounds.ub]),
        method='highs-ds', options=options)
    polish = {'version': FIXED_INTEGER_POLISH_VERSION, 'attempted': True,
              'fixed_integer_count': int(np.count_nonzero(mask)), 'options': options,
              'storage_mode_changes': mode_changes,
              'net_charge_required': bool(storage_requirements[0]),
              'net_discharge_required': bool(storage_requirements[1]),
              'nearest_mode_capacity_kw': nearest_capacity,
              'required_inventory_power_kw': storage_required_power,
              'mode_support_needed': list(support_needed),
              'solver_status': int(result.status), 'message': result.message,
              'elapsed_s': time.perf_counter() - started,
              'native_column_map': native.audit,
              'original_certificate': original}
    if result.status != 0:
        return None, {**original, 'primal_polish': polish}
    try:
        expanded = native.expand(result.x)
    except (TypeError, ValueError) as error:
        polish['native_candidate_error'] = str(error)
        return None, {**original, 'primal_polish': polish}
    polished, certificate = certify(expanded)
    return polished, {**certificate, 'primal_polish': polish}
