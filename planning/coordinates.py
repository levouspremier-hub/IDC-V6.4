"""坐标平移与可逆缩放职责（M6.P2C-AY 抽取）。

本模块只包含**既有的坐标平移、原生阈值只读查询与可逆二进制缩放**，原样自
``planning/numeric_contract.py``（提交 ``a634f83``，文件 SHA
``ee9963c2308531142359710ff54a99a41a4685498b6f713b442c2cc1a7db7d1c``）移出：
函数签名、默认值、每个分支、numpy/scipy 稀疏装配顺序、浮点运算顺序、异常、
返回与 audit 字段、三个版本常量值全部逐字保持。

- 本模块只从 ``planning.certificates`` 取认证容差 ``PRIMAL_WITNESS_TOLERANCE``；
- 本模块**不反向依赖** ``planning.numeric_contract``，避免循环；
- ``planning.numeric_contract`` 显式再导出同一批对象，旧导入继续可用。

职责分离**不**改变任何约束、容差、offset、模式选择、求解次数或求解策略，
也不增加 fallback/retry。

M6.P2C-CN：功率单位 v7 新增局部精度守卫，避免全窗宏观极值掩盖小流/相邻状态差。
不改变原量、物理模型或认证容差；冻结 v6 参考及差异回归仍保留。
M6.P2C-EM：平移新增完整形状、有限输入与结果溢出守卫，合法输入运算保持不变。
"""

from __future__ import annotations

import numpy as np

from planning.certificates import PRIMAL_WITNESS_TOLERANCE

STAGE_B_COORDINATE_VERSION = 'physical-target-storage-state-origin-v3'
STAGE_B_ROW_SCALING_VERSION = (
    'reversible-power-of-two-row-equilibration-v4-original-material-guard')
STAGE_B_POWER_UNIT_VERSION = 'reversible-certified-window-storage-unit-v7-local-precision'


def translate_continuous_origin(anchor, integrality, bounds, matrix, row_lower, row_upper,
                                *, fraction=1., state_indices=None, state_origin=None,
                                zero_origin_indices=()):
    """Bijective x=y+anchor for continuous variables; leave integer domains intact."""
    from scipy.optimize import Bounds
    from scipy.sparse import issparse

    if fraction not in (1., .25):
        raise ValueError('unregistered continuous origin fraction')
    shift = np.asarray(anchor, dtype=float).copy()
    integer = np.asarray(integrality)
    shape = np.shape(matrix)
    if (shift.ndim != 1 or integer.shape != shift.shape
            or len(shape) != 2 or shape[1] != shift.size):
        raise ValueError('invalid coordinate translation shapes')
    try:
        lower = np.broadcast_to(np.asarray(bounds.lb), shift.shape)
        upper = np.broadcast_to(np.asarray(bounds.ub), shift.shape)
        row_lb = np.broadcast_to(np.asarray(row_lower), (shape[0],))
        row_ub = np.broadcast_to(np.asarray(row_upper), (shape[0],))
    except ValueError as exc:
        raise ValueError('invalid coordinate translation boundary shapes') from exc
    coefficients = matrix.data if issparse(matrix) else np.asarray(matrix)
    if (not np.all(np.isfinite(shift)) or not np.all(np.isfinite(integer))
            or not np.all(np.isfinite(coefficients))
            or any(np.any(np.isnan(value)) for value in (lower, upper, row_lb, row_ub))
            or any(np.any(np.isposinf(value)) for value in (lower, row_lb))
            or any(np.any(np.isneginf(value)) for value in (upper, row_ub))):
        raise ValueError('invalid finite coordinate translation inputs')
    if fraction == .25:
        with np.errstate(under='ignore'):
            quarter = np.ldexp(shift, -2)
        reversible = np.ldexp(quarter, 2) == shift
        shift[reversible] = quarter[reversible]
    shift[integer != 0] = 0.
    if (state_indices is None) != (state_origin is None):
        raise ValueError('state indices and origin must be supplied together')
    if state_indices is not None:
        indices = list(state_indices)
        origin = np.asarray(state_origin, dtype=float)
        if (origin.ndim != 0 or not np.isfinite(origin)
                or not indices or len(set(indices)) != len(indices)
                or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(shift)
                       or np.asarray(integrality)[i] != 0 for i in indices)):
            raise ValueError('invalid continuous state reference')
        # One declared physical reference cancels exactly in +/- SOC balance terms.
        shift[indices] = float(origin)
    zeros = list(zero_origin_indices)
    if (len(set(zeros)) != len(zeros)
            or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(shift)
                   or np.asarray(integrality)[i] != 0 for i in zeros)
            or (state_indices is not None and set(zeros).intersection(indices))):
        raise ValueError('invalid continuous zero origin indices')
    shift[zeros] = 0.
    with np.errstate(over='ignore', invalid='ignore'):
        row_shift = matrix @ shift
        changed_lower, changed_upper = lower - shift, upper - shift
        changed_row_lower, changed_row_upper = row_lb - row_shift, row_ub - row_shift
    if (not np.all(np.isfinite(row_shift))
            or any(np.any(np.isfinite(original) & ~np.isfinite(changed))
                   for original, changed in ((lower, changed_lower), (upper, changed_upper),
                                             (row_lb, changed_row_lower),
                                             (row_ub, changed_row_upper)))):
        raise ValueError('coordinate translation overflow')
    return (shift, Bounds(changed_lower, changed_upper), changed_row_lower, changed_row_upper)


def native_small_matrix_value():
    """Read the locked backend default; never override production solver options."""
    from scipy.optimize._highspy._core import HighsOptions
    value = float(HighsOptions().small_matrix_value)
    if not np.isfinite(value) or value <= 0.:
        raise ValueError('invalid native small matrix threshold')
    return value


def scale_storage_power_columns(matrix, bounds, objective, integrality, power_indices,
                                *, reference_indices=None, reference_row_bounds=None,
                                state_indices=(), certified_power_reference=None):
    """Precondition one SOC-coupled power block, preserving physical certificates.

    Current free bounds AND certified full-window flows select the common unit. Future
    powers and SOC states share that unit. Fixed NONZERO flows remain physical constants; fixed
    zero columns may share the block unit. Never create new solver-discarded
    material coefficients or lose binary64 matrix/objective/bound information.
    """
    from scipy.optimize import Bounds
    columns = matrix.tocsc(copy=True)
    size = columns.shape[1]
    lower, upper = np.asarray(bounds.lb), np.asarray(bounds.ub)
    cost = np.asarray(objective, dtype=float)
    integer = np.asarray(integrality)
    indices = list(power_indices)
    states = list(state_indices)
    coordinates = indices + states
    refs = indices if reference_indices is None else list(reference_indices)
    if (lower.shape != (size,) or upper.shape != (size,) or cost.shape != (size,)
            or integer.shape != (size,) or len(set(coordinates)) != len(coordinates)
            or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= size
                   or integer[i] != 0 for i in coordinates)
            or any(i not in indices for i in refs)):
        raise ValueError('power units require valid continuous column indices and shapes')
    if (not np.all(np.isfinite(columns.data)) or not np.all(np.isfinite(cost))
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper))):
        raise ValueError('invalid power unit matrix, objective or bounds')
    reference_extent, reference_hash = 0., None
    state_span = None
    local_precision_guard = False
    if certified_power_reference is not None:
        reference = np.asarray(certified_power_reference, dtype=float)
        if reference.shape != (size,) or not np.all(np.isfinite(reference)):
            raise ValueError('invalid finite complete power reference')
        import hashlib
        flows = np.ascontiguousarray(reference[indices])
        reference_extent = float(np.max(abs(flows), initial=0.))
        reference_hash = hashlib.sha256(flows.tobytes()).hexdigest()
        if states:
            state_span = float(np.ptp(reference[states]))
        # A macroscopic flow elsewhere in the window must not hide local
        # quantities inside the original certification precision. Scaling the
        # entire block would amplify these during native bound substitution.
        # Keep their physical values, bounds and rows intact; never round them.
        local = np.concatenate((abs(flows), abs(np.diff(reference[states]))))
        local_precision_guard = bool(np.any(
            (local > 0.) & (local <= PRIMAL_WITNESS_TOLERANCE)))
    threshold = native_small_matrix_value()
    free_refs = [i for i in refs if lower[i] != upper[i]]
    finite_refs = all(np.isfinite(lower[i]) and np.isfinite(upper[i]) for i in free_refs)
    extent = min((max(abs(lower[i]), abs(upper[i])) for i in free_refs), default=0.)
    # The certified A trajectory may REQUIRE a macroscopic flow later in the
    # window. A tiny opposite current mode must not set its entire state unit.
    extent = max(extent, reference_extent)
    power = min(int(np.frexp(extent)[1])-1, 0) if extent > 0. and finite_refs else 0
    # Do not turn original subcertificate stationary differences into native
    # variable-bound violations. Keep all physical values and rows unchanged.
    stationary_guard = (state_span is not None
                        and state_span <= PRIMAL_WITNESS_TOLERANCE
                        and reference_extent <= PRIMAL_WITNESS_TOLERANCE)
    if stationary_guard or local_precision_guard:
        power = 0
    # Use ACTUAL baseline row guards. Final material-reference checks remain
    # necessary because column scaling can release an earlier subnormal guard.
    reference_bounds = (np.full(matrix.shape[0], -np.inf),
                        np.full(matrix.shape[0], np.inf)) if reference_row_bounds is None else (
                            reference_row_bounds)
    baseline, _, _, baseline_audit = scale_constraint_rows(
        matrix, *reference_bounds, preserve_infeasible_intervals=True)
    baseline = baseline.tocsc()
    material = []
    for i in coordinates:
        values = abs(baseline.data[baseline.indptr[i]:baseline.indptr[i+1]])
        material.extend(values[values > threshold])
    if material:
        minimum = min(material)
        ratio = np.nextafter(threshold/minimum, np.inf)
        mantissa, exponent = np.frexp(ratio)
        floor = int(exponent)-int(mantissa == .5)
        power = max(power, min(floor, 0))
        while power < 0 and np.ldexp(minimum, power) <= threshold:
            power += 1
    scales = np.ones(size)
    exponents = np.zeros(size, dtype=np.int32)
    guarded, fixed, unbounded = [], [], []
    eligible = []
    for i in coordinates:
        if i in indices and lower[i] == upper[i] and lower[i] != 0.:
            fixed.append(i)
            continue
        if not np.isfinite(lower[i]) or not np.isfinite(upper[i]):
            unbounded.append(i)
            continue
        eligible.append(i)
    if unbounded:
        power = 0
    # Exponent zero is the exact identity for every already validated finite
    # coefficient/bound. A failed nonzero roundtrip may reach zero; it needs
    # no final per-column verification pass either.
    while power != 0:
        failures = []
        for i in eligible:
            values = np.append(columns.data[columns.indptr[i]:columns.indptr[i+1]], cost[i])
            finite = np.array([lower[i], upper[i]])
            with np.errstate(under='ignore', over='ignore'):
                changed = np.ldexp(values, power)
                changed_bounds = np.ldexp(finite, -power)
                reversible = (np.array_equal(np.ldexp(changed, -power), values)
                              and np.all(np.isfinite(changed_bounds))
                              and np.array_equal(np.ldexp(changed_bounds, power), finite))
            if not reversible:
                failures.append(i)
        guarded.extend(i for i in failures if i not in guarded)
        if not failures:
            break
        # Relax the representation of the ENTIRE state block, never a single
        # guard column. At exponent zero this is the finite original input.
        power += 1
    if power != 0:
        for i in eligible:
            scales[i], exponents[i] = float(np.ldexp(1., power)), power
    if np.any(exponents):
        columns.data = np.ldexp(columns.data, np.repeat(exponents, np.diff(columns.indptr)))
        result_bounds = Bounds(np.ldexp(lower, -exponents), np.ldexp(upper, -exponents))
        result_cost = np.ldexp(cost, exponents)
    else:
        result_bounds = Bounds(lower.copy(), upper.copy())
        result_cost = cost.copy()
    return (scales, columns.tocsr(), result_bounds, result_cost,
            {'version': STAGE_B_POWER_UNIT_VERSION,
             'rule': 'max(current mode domain, certified window flow); joint state binary unit',
             'certified_power_extent': reference_extent,
             'certified_state_span': state_span,
             'stationary_precision_guard': stationary_guard,
             'local_precision_guard': local_precision_guard,
             'original_witness_tolerance': PRIMAL_WITNESS_TOLERANCE,
             'certified_power_reference_sha256': reference_hash,
             'reference_columns': refs, 'native_small_matrix_value': threshold,
             'common_binary_exponent': power,
             'coefficient_reference_row_factors': baseline_audit['factors'],
             'power_columns': indices, 'scaled_columns': int(np.count_nonzero(exponents)),
             'state_columns': states,
             'guarded_columns': guarded, 'unbounded_columns': unbounded,
             'fixed_columns': fixed, 'binary_exponents': exponents[coordinates].tolist(),
             'exact_binary64_roundtrip': True, 'integer_domains_unchanged': True})


def scale_constraint_rows(matrix, row_lower, row_upper, *, preserve_infeasible_intervals=False,
                          material_reference=None, material_threshold=None):
    """Scale only solver rows, using exactly reversible binary exponents.

    Ordinary reciprocal norms round unrelated coefficients and finite bounds
    independently. Powers of two preserve their binary64 ratios exactly. If a
    subnormal would lose any information, retain that entire original row.
    Original coordinates/matrix/target certificates remain authoritative.

    Three disjoint guards retain an entire row (coefficients AND bounds) instead
    of applying the factor, in this order: exact binary64 roundtrip, external
    material reference, and the native original-material threshold. The last one
    keeps a row whenever an entry that is material in **this input row**
    (``abs > native_small_matrix_value()``) would be pushed to or below that
    backend threshold, where the solver would discard it.
    """
    import hashlib

    rows = matrix.tocsr(copy=True)
    lower = np.asarray(row_lower, dtype=np.float64)
    upper = np.asarray(row_upper, dtype=np.float64)
    if (lower.shape != (rows.shape[0],) or upper.shape != lower.shape
            or not np.all(np.isfinite(rows.data))
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper))
            or (not preserve_infeasible_intervals and np.any(lower > upper))):
        raise ValueError('invalid row scaling matrix or bounds')
    reference = None if material_reference is None else material_reference.tocsr()
    if (reference is None) != (material_threshold is None):
        raise ValueError('material reference and threshold must be supplied together')
    if reference is not None and (
            reference.shape != rows.shape or not np.array_equal(reference.indptr, rows.indptr)
            or not np.array_equal(reference.indices, rows.indices)
            or not np.all(np.isfinite(reference.data))
            or not np.isfinite(material_threshold) or material_threshold <= 0.):
        raise ValueError('invalid matching material coefficient reference')
    count = rows.shape[0]
    lengths = np.diff(rows.indptr)
    nonempty = np.flatnonzero(lengths)
    starts = rows.indptr[nonempty]

    def row_any(flags):
        result = np.zeros(count, dtype=bool)
        if nonempty.size:
            result[nonempty] = np.logical_or.reduceat(flags, starts)
        return result

    absolute = np.abs(rows.data)
    # Read the locked backend default once, before per-row material validation
    # just as in the frozen loop. Never set or change it.
    native_threshold = native_small_matrix_value()
    material = None if reference is None else abs(reference.data) > material_threshold
    if material is not None and np.any(absolute[material] <= material_threshold):
        raise ValueError('column transform lost a reference material coefficient')
    maxima = np.zeros(count)
    if nonempty.size:
        maxima[nonempty] = np.maximum.reduceat(absolute, starts)
    mantissa, powers = np.frexp(maxima)
    powers = powers - (mantissa == .5)
    candidates = maxima > 1.
    exponents = np.where(candidates, -powers, 0).astype(np.int32)
    entry_exponents = np.repeat(exponents, lengths)
    with np.errstate(under='ignore'):
        transformed = np.ldexp(rows.data, entry_exponents)
        changed_lower = np.ldexp(lower, exponents)
        changed_upper = np.ldexp(upper, exponents)
    roundtrip_guard = row_any(np.ldexp(transformed, -entry_exponents) != rows.data)
    roundtrip_guard |= (np.isfinite(lower) & (np.ldexp(changed_lower, -exponents) != lower))
    roundtrip_guard |= (np.isfinite(upper) & (np.ldexp(changed_upper, -exponents) != upper))
    # Preserve the old disjoint guard priority, including its audit counters.
    guarded_mask = candidates & roundtrip_guard
    external_guard = np.zeros(count, dtype=bool)
    if material is not None:
        external_guard = row_any(material & (abs(transformed) <= material_threshold))
    material_mask = candidates & ~guarded_mask & external_guard
    original_guard = row_any((absolute > native_threshold)
                             & (abs(transformed) <= native_threshold))
    original_mask = candidates & ~guarded_mask & ~material_mask & original_guard
    guarded = int(np.count_nonzero(guarded_mask))
    material_guarded = int(np.count_nonzero(material_mask))
    original_material_guarded = int(np.count_nonzero(original_mask))
    exponents[guarded_mask | material_mask | original_mask] = 0
    scales = np.ldexp(np.ones(count), exponents)
    scaled = rows.copy()
    scaled.data = np.ldexp(rows.data, np.repeat(exponents, np.diff(rows.indptr)))
    scaled_lower = np.ldexp(lower, exponents)
    scaled_upper = np.ldexp(upper, exponents)

    def binding(m, lo, hi):
        h = hashlib.sha256()
        for values in (np.array(m.shape, dtype=np.int64), m.data, m.indices, m.indptr, lo, hi):
            h.update(np.ascontiguousarray(values).tobytes())
        return h.hexdigest()

    return (scaled, scaled_lower, scaled_upper,
            {'version': STAGE_B_ROW_SCALING_VERSION, 'rows': int(rows.shape[0]),
             'scaled_rows': int(np.count_nonzero(scales != 1.)),
             'underflow_guarded_rows': guarded, 'material_guarded_rows': material_guarded,
             'original_material_guarded_rows': original_material_guarded,
             'original_material_threshold': native_threshold,
             'material_threshold': material_threshold,
             'material_reference_matrix_sha256': None if reference is None else (
                 binding(reference, np.array([]), np.array([]))), 'factors': scales.tolist(),
             'binary_exponents': exponents.tolist(), 'exact_binary64_roundtrip': True,
             'inverted_intervals_preserved': int(np.count_nonzero(lower > upper)),
             'original_input_sha256': binding(rows, lower, upper),
             'scaled_input_sha256': binding(scaled, scaled_lower, scaled_upper),
             'minimum_factor': float(np.min(scales, initial=1.)),
             'maximum_factor': float(np.max(scales, initial=1.))})
