"""Certificates for solver witnesses used by lexicographic inventory planning.

Physical acceptance is intentionally separate from numerical optimization
acceptance. A subphysical residual must not define the next stage's feasible set.
"""
from __future__ import annotations

import numpy as np

# AW 卡：纯认证职责已移到 planning.certificates；此处**显式再导出同一批对象**，
# 使 `from planning.numeric_contract import certify_witness` 等全部旧导入保持可用。
# 不新增双实现、影子常量或动态 getattr。F401 是刻意的：这几个名字是**再导出**，
# 不是本模块内部使用（`certify_witness` 另被 certify_or_polish_witness 调用）。
from planning.certificates import (  # noqa: F401
    INTEGER_REPRESENTATION_ULPS,
    NUMERIC_CONTRACT_VERSION,
    PRIMAL_WITNESS_TOLERANCE,
    certify_polished_objective,
    certify_primary_objective,
    certify_witness,
)

# AY 卡：坐标平移与可逆二进制缩放职责已移到 planning.coordinates，同样显式再导出
# 同一批对象。不新增双实现、影子常量或动态 getattr。F401 是刻意的：这些名字是**再导出**，
# 本模块内部不再使用它们。
from planning.coordinates import (  # noqa: F401
    STAGE_B_COORDINATE_VERSION,
    STAGE_B_POWER_UNIT_VERSION,
    STAGE_B_ROW_SCALING_VERSION,
    native_small_matrix_value,
    scale_constraint_rows,
    scale_storage_power_columns,
    translate_continuous_origin,
)

# AW/AX 卡：抛光职责已移到 planning.primal_polish，同样显式再导出同一批对象。
from planning.primal_polish import (  # noqa: F401
    FIXED_INTEGER_POLISH_VERSION,
    certify_or_polish_witness,
)

ONE_STEP_STORAGE_BOUND_VERSION = 'soc-balance-exclusion-one-step-v1'
COUPLED_CHARGE_DOMAIN_VERSION = 'reserve-headroom-conserved-backlog-domain-v2'
INVENTORY_MODE_COVER_VERSION = 'soc-balance-essential-integer-power-cover-v2'
PROJECTION_STORAGE_DOMAIN_VERSION = 'encoded-projection-storage-power-domain-v1'
PROJECTION_POWER_CUT_MAX_COEFFICIENT = 1e8

FAILURE_SNAPSHOT_SCHEMA = 'original-native-b-replay-v3'
_FAILURE_ARRAY_KEYS = frozenset(
    [f'{prefix}_{key}' for prefix in ('original', 'native') for key in (
        'matrix_data', 'matrix_indices', 'matrix_indptr', 'matrix_shape',
        'lower', 'upper', 'lb', 'ub', 'objective')]
    + ['integrality', 'anchor', 'shift', 'scales', 'native_solution'])


_MAPPED_FAILURE_ARRAY_KEYS = _FAILURE_ARRAY_KEYS | {'native_kept_columns', 'native_integrality'}


def _validate_failure_arrays(values, *, legacy=False, mapped=False):
    required = (_MAPPED_FAILURE_ARRAY_KEYS if mapped else
                _FAILURE_ARRAY_KEYS - {'native_solution'} if legacy else _FAILURE_ARRAY_KEYS)
    if set(values) != required:
        raise ValueError('incomplete solver failure snapshot arrays')
    for prefix in ('original', 'native'):
        shape = values[prefix+'_matrix_shape']
        if (shape.shape != (2,) or not np.issubdtype(shape.dtype, np.integer)
                or np.any(shape < 0) or shape[1] < 1):
            raise ValueError('invalid solver failure snapshot matrix shape')
        rows, size = map(int, shape)
        data, indices, indptr = (values[prefix+'_matrix_'+key]
                                for key in ('data', 'indices', 'indptr'))
        if (data.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or not np.issubdtype(indptr.dtype, np.integer)
                or indices.shape != data.shape or indptr.shape != (rows+1,)
                or indptr[0] != 0 or indptr[-1] != len(data) or np.any(np.diff(indptr) < 0)
                or np.any(indices < 0) or np.any(indices >= size) or not np.isfinite(data).all()):
            raise ValueError('invalid solver failure snapshot CSR arrays')
        for key, count in (('lower', rows), ('upper', rows), ('lb', size), ('ub', size),
                           ('objective', size)):
            value = values[prefix+'_'+key]
            if value.shape != (count,) or np.isnan(value).any():
                raise ValueError('invalid solver failure snapshot bounds or objective')
        if not np.isfinite(values[prefix+'_objective']).all():
            raise ValueError('invalid solver failure snapshot objective')
    full_size = int(values['original_matrix_shape'][1])
    native_size = int(values['native_matrix_shape'][1])
    if not mapped and not np.array_equal(
            values['original_matrix_shape'], values['native_matrix_shape']):
        raise ValueError('solver failure snapshot original/native shape mismatch')
    for key in ('integrality', 'anchor', 'shift', 'scales'):
        if values[key].shape != (full_size,) or not np.isfinite(values[key]).all():
            raise ValueError('invalid solver failure snapshot state vectors')
    if (not legacy and (values['native_solution'].shape not in ((0,), (native_size,))
                        or not np.isfinite(values['native_solution']).all())):
        raise ValueError('invalid solver failure snapshot native solution')
    if np.any(values['scales'] <= 0.):
        raise ValueError('invalid solver failure snapshot scales')
    if mapped:
        columns, integer = values['native_kept_columns'], values['native_integrality']
        if (columns.shape != (native_size,) or columns.dtype.kind not in 'iu'
                or np.any(columns < 0) or np.any(columns >= full_size)
                or np.any(np.diff(columns.astype(np.int64)) <= 0)
                or not np.isin(values['integrality'], (0, 1)).all()
                or integer.shape != (native_size,)
                or not np.array_equal(integer, values['integrality'][columns])):
            raise ValueError('invalid solver failure snapshot native column map or integrality')


def _validate_failure_metadata(metadata):
    import re
    required = {'options', 'primary_objective_certificate', 'coordinate_version',
                'solver_version', 'platform', 'source_file_hashes', 'dependency_lock_sha256',
                'native_result', 'objective_constant', 'capture_reason'}
    def bad():
        raise ValueError('incomplete or invalid solver failure snapshot metadata')
    def sha(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None
    if not isinstance(metadata, dict) or not required <= metadata.keys():
        bad()
    for key in ('options', 'primary_objective_certificate', 'solver_version',
                'source_file_hashes', 'native_result'):
        if not isinstance(metadata[key], dict):
            bad()
    for key in ('coordinate_version', 'platform', 'capture_reason'):
        if not isinstance(metadata[key], str) or not metadata[key]:
            bad()
    if (not sha(metadata['dependency_lock_sha256'])
            or not {'model.py', 'numeric_contract.py'} <= metadata['source_file_hashes'].keys()
            or not all(sha(v) for v in metadata['source_file_hashes'].values())):
        bad()
    versions = metadata['solver_version']
    if not {'scipy', 'numpy', 'highs'} <= versions.keys():
        bad()
    if any(not isinstance(versions[k], str) or not versions[k] for k in versions):
        bad()
    result = metadata['native_result']
    if (not {'status', 'message', 'fun_hex', 'dual_hex'} <= result.keys()
            or type(result['status']) is not int or not isinstance(result['message'], str)):
        bad()
    for key in ('fun_hex', 'dual_hex'):
        if result[key] is not None:
            try:
                float.fromhex(result[key])
            except (TypeError, ValueError):
                bad()
    if (type(metadata['primary_objective_certificate'].get('passed')) is not bool
            or not isinstance(metadata['objective_constant'], (int, float))
            or not np.isfinite(metadata['objective_constant'])):
        bad()
    options = metadata['options']
    if not {'presolve', 'random_seed', 'parallel', 'primal_feasibility_tolerance',
            'dual_feasibility_tolerance', 'mip_feasibility_tolerance'} <= options.keys():
        bad()
    if type(options['presolve']) is not bool or type(options['parallel']) is not bool:
        bad()
    for key in ('primal_feasibility_tolerance', 'dual_feasibility_tolerance',
                'mip_feasibility_tolerance', 'time_limit'):
        if key in options and (not isinstance(options[key], (int, float))
                               or not np.isfinite(options[key]) or options[key] <= 0.):
            bad()


def encode_solver_failure_snapshot(arrays, metadata):
    """Lossless failure-only math; never an alternate solution or solver retry."""
    import base64
    import hashlib
    import io
    import json

    _validate_failure_metadata(metadata)
    values = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.kind not in 'fiub' for value in values.values()):
        raise ValueError('nonnumeric arrays are invalid in a solver failure snapshot')
    mapped = bool({'native_kept_columns', 'native_integrality'} & values.keys())
    _validate_failure_arrays(values, mapped=mapped)
    if mapped:
        from planning.fixed_zero_columns import FIXED_ZERO_COLUMN_VERSION
        if (not isinstance(metadata, dict)
                or metadata.get('native_column_version') != FIXED_ZERO_COLUMN_VERSION):
            raise ValueError('invalid solver failure snapshot native column version')
    buffer = io.BytesIO()
    metadata_json = json.dumps(metadata, sort_keys=True, allow_nan=False)
    np.savez_compressed(buffer, **values,
                        metadata_json=np.array(metadata_json))
    payload = buffer.getvalue()
    return {'schema': (FAILURE_SNAPSHOT_SCHEMA if mapped else 'original-native-b-replay-v2'),
            'encoding': 'npz-base64-v1',
            'sha256': hashlib.sha256(payload).hexdigest(),
            'payload': base64.b64encode(payload).decode('ascii')}


def decode_solver_failure_snapshot(snapshot):
    """Reject corrupted/incomplete data rather than inventing missing fields."""
    import base64
    import hashlib
    import io
    import json

    legacy = snapshot.get('schema') == 'original-native-b-replay-v1'
    mapped = snapshot.get('schema') == FAILURE_SNAPSHOT_SCHEMA
    if (snapshot.get('schema') not in (FAILURE_SNAPSHOT_SCHEMA, 'original-native-b-replay-v1',
                                       'original-native-b-replay-v2')
            or snapshot.get('encoding') != 'npz-base64-v1'):
        raise ValueError('invalid solver failure snapshot schema')
    try:
        payload = base64.b64decode(snapshot['payload'], validate=True)
    except (KeyError, ValueError) as exc:
        raise ValueError('invalid solver failure snapshot payload') from exc
    if hashlib.sha256(payload).hexdigest() != snapshot.get('sha256'):
        raise ValueError('solver failure snapshot hash mismatch')
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        required = (_MAPPED_FAILURE_ARRAY_KEYS if mapped else
                    _FAILURE_ARRAY_KEYS - {'native_solution'} if legacy else _FAILURE_ARRAY_KEYS)
        if set(data.files) != required | {'metadata_json'}:
            raise ValueError('incomplete solver failure snapshot arrays')
        arrays = {key: data[key].copy() for key in required}
        metadata = json.loads(str(data['metadata_json']))
    if any(value.dtype.kind not in 'fiub' for value in arrays.values()):
        raise ValueError('nonnumeric arrays in solver failure snapshot')
    _validate_failure_arrays(arrays, legacy=legacy, mapped=mapped)
    if mapped:
        from planning.fixed_zero_columns import FIXED_ZERO_COLUMN_VERSION
        if (not isinstance(metadata, dict)
                or metadata.get('native_column_version') != FIXED_ZERO_COLUMN_VERSION):
            raise ValueError('invalid solver failure snapshot native column version')
    if legacy:
        if not isinstance(metadata, dict) or not isinstance(metadata.get('options'), dict):
            raise ValueError('incomplete legacy solver failure snapshot metadata')
    else:
        _validate_failure_metadata(metadata)
    return {'arrays': arrays, 'metadata': metadata,
            'schema': snapshot['schema'], 'complete_provenance': not legacy}


def projection_storage_power_bounds(raw_compute, encoded_inverse_caps, remaining_work,
                                    primary_upper, encoded_compute_weight, raw_storage,
                                    encoded_inverse_charge, encoded_inverse_discharge):
    """Integer-equivalent B bounds implied by ORIGINAL encoded projection rows.

    Total current task work cannot exceed total remaining work. Minimizing L1
    distance under that upper bound is a fractional knapsack: retain raw actions
    in descending inverse-capacity order. Going above a raw action cannot improve
    L1 or satisfy an upper work bound. Zero-capacity actions remain fixed at zero.
    In charge mode, e>=raw_storage+inverse_charge*C; in discharge mode,
    e>=-raw_storage+inverse_discharge*D. Combine with the original B offset row.
    Exact binary64 row rationals, outward bounds and downward cut coefficients
    preserve the original domain, including arbitrarily small positive powers.
    """
    from fractions import Fraction
    f = Fraction.from_float
    work = sum((f(float(w)) for w in remaining_work), Fraction(0))
    raw = [f(float(u)) for u in raw_compute]
    retained = Fraction(0)
    for inverse, action in sorted(
            ((f(float(inv)), u) for inv, u in zip(encoded_inverse_caps, raw, strict=True)
             if inv > 0.), reverse=True):
        take = min(action, work * inverse)
        retained += take
        work -= take / inverse
    minimum = (sum(raw) - retained) * f(float(encoded_compute_weight))
    available = f(float(primary_upper)) - minimum
    charge = (available - f(float(raw_storage))) / f(float(encoded_inverse_charge))
    discharge = (available + f(float(raw_storage))) / f(float(encoded_inverse_discharge))

    def upper(value):
        return float(np.nextafter(float(value), np.inf)) if value > 0 else 0.

    def coefficient(bound):
        return min(float(np.nextafter(1. / bound, 0.)),
                   PROJECTION_POWER_CUT_MAX_COEFFICIENT) if bound > 0. else 0.

    c, d = upper(charge), upper(discharge)
    return {'version': PROJECTION_STORAGE_DOMAIN_VERSION,
            'arithmetic': 'exact binary64 encoded row rationals',
            'minimum_compute_offset': float(np.nextafter(float(minimum), -np.inf)),
            'charge_upper_kw': c, 'discharge_upper_kw': d,
            'charge_mode_forbidden': charge < 0, 'discharge_mode_forbidden': discharge < 0,
            'charge_cut_coefficient': coefficient(c),
            'discharge_cut_coefficient': coefficient(d)}


def aggregate_service_floor(previous_lower, arrivals, next_upper):
    """Original queue balance and bounds imply this nonnegative service floor."""
    import math
    required = math.fsum([previous_lower, arrivals, -next_upper])
    return max(float(np.nextafter(required, -np.inf)), 0.) if required > 0. else 0.


def inventory_mode_cover(initial, final_lower, final_upper, dt, eta_c, eta_d,
                         charge_upper, discharge_upper):
    """Integer-valid cover of a positive net energy requirement, with coefficients <=1.

    sum(power)>=R and power[k]<=U[k]*mode[k] imply sum(min(U[k]/R,1)*mode[k])>=1:
    an active U>=R alone covers R; otherwise truncation changes no active bound.
    Round the redundant requirements down and cover coefficients outward.
    """
    import math
    charge = max((final_lower - initial) / (eta_c * dt), 0.)
    discharge = max((initial - final_upper) / (dt / eta_d), 0.)
    charge = float(np.nextafter(charge, 0.)) if charge > 0. else 0.
    discharge = float(np.nextafter(discharge, 0.)) if discharge > 0. else 0.
    def weights(upper, required):
        if required == 0.:
            return [0.] * len(upper)
        return [1. if u >= required else float(np.nextafter(u / required, np.inf))
                if u > 0. else 0. for u in upper]
    charge_weights = weights(charge_upper, charge)
    discharge_weights = weights(discharge_upper, discharge)
    def essential(upper, required):
        # Use a downward requirement and outward sum. A mode is indispensable
        # only if even ALL other slots at their original upper bounds fall short.
        return [k for k, u in enumerate(upper) if required > 0. and u > 0.
                and float(np.nextafter(math.fsum(
                    value for j, value in enumerate(upper) if j != k), np.inf)) < required]
    return {'version': INVENTORY_MODE_COVER_VERSION,
            'charge_required_kw': charge, 'discharge_required_kw': discharge,
            'charge_weights': charge_weights, 'discharge_weights': discharge_weights,
            'essential_charge_modes': essential(charge_upper, charge),
            'essential_discharge_modes': essential(discharge_upper, discharge),
            'discharge_mode_upper': float(np.nextafter(
                math.fsum(discharge_weights) - 1., np.inf))}


def coupled_charge_domain_upper(hardware_max, encoded_headroom, minimum_service_power):
    """Valid in both binary domains; round a new redundant upper bound outward."""
    available = encoded_headroom - minimum_service_power
    return min(hardware_max, float(np.nextafter(available, np.inf))) if available > 0. else 0.


def one_step_storage_bounds(initial_energy, final_lower, final_upper, dt, eta_c, eta_d):
    """Bounds implied by one-step SOC balance AND exact charging exclusion.

    In the charging domain, discharge=0 and delta_E=eta_c*dt*charge.
    In the discharging domain, charge=0 and delta_E=-dt/eta_d*discharge.
    Taking their union gives these bounds without changing the feasible domain.
    Use strict signs: a subnanowatt flow is physical input, not an epsilon zero.
    """
    lower = final_lower - initial_energy
    upper = final_upper - initial_energy
    return {'version': ONE_STEP_STORAGE_BOUND_VERSION,
            'initial_energy_kwh': initial_energy, 'final_lower_kwh': final_lower,
            'final_upper_kwh': final_upper,
            'charge_lower_kw': max(lower, 0.) / (eta_c * dt),
            'charge_upper_kw': max(upper, 0.) / (eta_c * dt),
            'discharge_lower_kw': max(-upper, 0.) * eta_d / dt,
            'discharge_upper_kw': max(-lower, 0.) * eta_d / dt,
            'mode_lower': 1. if lower > 0. else 0.,
            'mode_upper': 0. if upper < 0. else 1.}
