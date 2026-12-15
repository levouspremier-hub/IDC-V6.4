"""纯认证函数：给定候选与模型，返回认证结果（M6.P2C-AW 抽取）。

本模块只做**认证**，不做求解、IO 或业务模式选择：

- 不调用 ``milp`` / ``linprog``，不导入 ``scipy``；
- 不导入 ``scenario`` / ``safe_rl_v2`` / ``scripts`` / 任何运行或诊断工具；
- 不读写文件、不访问 Git、不读输入资产。

三个函数与三个共享常量自 ``planning/numeric_contract.py``（提交
``318cf04``，文件 SHA ``c203513c5cf4c9517f3288ac4793ce2dbd314a474db598f1259682807d5e0443``）
**逐字**移出；参数、默认值、计算顺序、浮点运算、比较符号、异常/返回类型、
audit 字段与数值完全保持一致。``planning.numeric_contract`` 显式再导出同一批对象，
所有旧导入继续可用。

职责分离**不**意味着数值稳定性已修复；本模块不改变任何求解策略或容差。
CR：认证前拒绝模型界的 NaN/非法无穷及形状错误，合法模型的计算和容差保持。
"""

from __future__ import annotations

import numpy as np

INTEGER_REPRESENTATION_ULPS = 8
PRIMAL_WITNESS_TOLERANCE = 1e-10
NUMERIC_CONTRACT_VERSION = 'canonical-integer-lexicographic-v1'



def certify_witness(x, lb, ub, integrality, matrix, row_lb, row_ub):
    """Certify an exact integer assignment against the unchanged original model.

Continuous variables, model rows and bounds are never repaired or relaxed.
The supplied vector is not mutated. Numerical ghosts are rejected, not rounded
    into a different integer solution under the physical acceptance tolerance.
    Solver arithmetic outside the machine representation bound needs a full
    exact-assignment certificate and must remain below the frozen solver tolerance.
"""
    audit = {'version': NUMERIC_CONTRACT_VERSION, 'passed': False,
             'primal_tolerance': PRIMAL_WITNESS_TOLERANCE,
             'integer_representation_ulps': INTEGER_REPRESENTATION_ULPS}
    if x is None:
        return None, {**audit, 'reason': 'missing_shape_or_nonfinite'}
    x = np.asarray(x)
    if x.dtype.kind not in 'fiub':
        return None, {**audit, 'reason': 'invalid_candidate_numeric_domain'}
    lb, ub = np.asarray(lb), np.asarray(ub)
    row_lb, row_ub = np.asarray(row_lb), np.asarray(row_ub)
    integer = np.asarray(integrality)
    if any(value.dtype.kind not in 'fiub' for value in (lb, ub, row_lb, row_ub, integer)):
        return None, {**audit, 'reason': 'invalid_model_numeric_domain'}
    if x.shape != lb.shape or not np.all(np.isfinite(x)):
        return None, {**audit, 'reason': 'missing_shape_or_nonfinite'}
    if (lb.ndim != 1 or ub.shape != lb.shape or integer.shape != lb.shape
            or getattr(matrix, 'shape', None) != (row_lb.size, lb.size)
            or row_lb.ndim != 1 or row_ub.shape != row_lb.shape):
        return None, {**audit, 'reason': 'invalid_model_shape'}
    # ndarray.data is a typed memoryview; CSR/CSC/COO.data is a typed array.
    # Inspect either directly, without importing a solver or coercing complex data.
    coefficients = np.asarray(getattr(matrix, 'data', matrix))
    if coefficients.dtype.kind not in 'fiub' or not np.all(np.isfinite(coefficients)):
        return None, {**audit, 'reason': 'invalid_model_numeric_domain'}
    if (not np.all(np.isfinite(integer))
            or not np.all(np.isin(integer, (0, 1)))
            or any(np.any(np.isnan(v)) for v in (lb, ub, row_lb, row_ub))
            or any(np.any(np.isposinf(v)) for v in (lb, row_lb))
            or any(np.any(np.isneginf(v)) for v in (ub, row_ub))
            or np.any(lb > ub) or np.any(row_lb > row_ub)):
        reason = ('invalid_integrality_encoding' if
                  (not np.all(np.isfinite(integer)) or not np.all(np.isin(integer, (0, 1))))
                  else 'invalid_model_bounds_or_integrality')
        return None, {**audit, 'reason': reason}
    normalized = np.array(x, dtype=np.float64, copy=True)
    mask = integer != 0
    integers = normalized[mask]
    rounded = np.rint(integers)
    representation = INTEGER_REPRESENTATION_ULPS * np.spacing(np.maximum(abs(rounded), 1.))
    delta = np.abs(integers - rounded)
    audit['integer_residual_before'] = float(np.max(delta, initial=0.))
    audit['outside_machine_representation_bound'] = bool(np.any(delta > representation))
    if np.any((delta > representation) & (delta >= PRIMAL_WITNESS_TOLERANCE)):
        return None, {**audit, 'reason': 'noncanonical_integer'}
    normalized[mask] = rounded
    ax = np.asarray(matrix @ normalized).ravel()
    if not np.all(np.isfinite(ax)):
        return None, {**audit, 'reason': 'nonfinite_row_activity'}
    bound = float(max(np.max(np.maximum(lb - normalized, 0.), initial=0.),
                      np.max(np.maximum(normalized - ub, 0.), initial=0.)))
    row = float(max(np.max(np.maximum(row_lb - ax, 0.), initial=0.),
                    np.max(np.maximum(ax - row_ub, 0.), initial=0.)))
    audit.update(bound_residual=bound, row_residual=row, integer_residual_after=0.)
    if max(bound, row) > PRIMAL_WITNESS_TOLERANCE:
        return None, {**audit, 'reason': 'canonical_primal_infeasible'}
    return normalized, {**audit, 'passed': True, 'reason': 'certified'}


def certify_primary_objective(result, witness, objective, *, tolerance):
    """Use an attained feasible objective and independently check its lower bound."""
    value = float(np.asarray(objective) @ witness)
    reported = getattr(result, 'fun', None)
    lower = getattr(result, 'mip_dual_bound', None)
    audit = {'passed': False, 'objective': value, 'offset_tolerance': tolerance}
    if (isinstance(tolerance, (bool, np.bool_)) or not isinstance(
            tolerance, (int, float, np.integer, np.floating))
            or not np.isfinite(float(tolerance)) or float(tolerance) < 0.0):
        return {**audit, 'reason': 'invalid_tolerance'}
    if (reported is None or lower is None
            or not np.all(np.isfinite([value, reported, lower]))):
        return {**audit, 'reason': 'missing_or_nonfinite_objective_bound'}
    audit.update(reported_objective=float(reported), lower_bound=float(lower),
                 absolute_gap=float(value - lower))
    if abs(value - reported) > PRIMAL_WITNESS_TOLERANCE:
        return {**audit, 'reason': 'reported_objective_differs_from_witness'}
    if lower > value + PRIMAL_WITNESS_TOLERANCE or value - lower > tolerance:
        return {**audit, 'reason': 'unproven_primary_optimality'}
    return {**audit, 'passed': True, 'reason': 'certified'}


def certify_polished_objective(result, witness, objective):
    """Preserve the original MIP's incumbent gap after choosing a feasible LP mode."""
    value = float(np.asarray(objective) @ witness)
    reported = getattr(result, 'fun', None)
    lower = getattr(result, 'mip_dual_bound', None)
    if reported is None or lower is None or not np.all(np.isfinite([value, reported, lower])):
        return {'passed': False, 'reason': 'missing_or_nonfinite_objective_bound'}
    return {'passed': bool(lower <= value + PRIMAL_WITNESS_TOLERANCE
                           and value <= reported + PRIMAL_WITNESS_TOLERANCE),
            'objective': value, 'reported_incumbent': float(reported),
            'original_lower_bound': float(lower),
            'original_gap': float(reported - lower), 'polished_gap': float(value - lower),
            'tolerance': PRIMAL_WITNESS_TOLERANCE}
