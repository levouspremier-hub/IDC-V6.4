"""Construct original full-supply equations, then actual task-tail debits.

This proposes a new witness, never accepts a native point by clipping. The caller
must certify the complete original matrix, task semantics and objective again.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from contracts.models import CurrentExecutionPowerEnvelope
from planning.certificates import PRIMAL_WITNESS_TOLERANCE
from planning.task_ledger_witness import (
    normalize_group_capacity,
    normalize_task_completion,
    normalize_zero_supported_completion,
)

EXECUTION_WITNESS_VERSION = 'same-realized-soc-current-boundary-and-full-work-v8'
STORAGE_BOUNDARY_WITNESS_VERSION = 'original-affected-row-same-realized-soc-current-boundary-v3'
PROJECTION_DEVIATION_WITNESS_VERSION = 'original-paired-absolute-deviation-construction-v1'
_POWER_NAMES = ('pgrid', 'pv', 'wind', 'curtail', 'pidc', 'charge', 'discharge')


def construct_projection_deviation_witness(snapshot, x, lb, ub, *, original_task_rows):
    """Derive a negative absolute-deviation auxiliary from its original paired rows.

    All allocations, physical flows, SOC and integer coordinates stay unchanged.
    Nonnegative auxiliaries are never reoptimized. Exact row verification and
    upward encoding propose a new point; full original certificates stay required.
    """
    audit = {'version': PROJECTION_DEVIATION_WITNESS_VERSION, 'changes': []}
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)
        raw, lower, upper = np.asarray(x), np.asarray(lb), np.asarray(ub)
        H, N, G = (snapshot.planning_horizon_steps, len(snapshot.tasks),
                   len(snapshot.group_work_capacity))
        base = N*G*H
        first = base+9*H+1+2*N
        require(type(H) is int and H > 0 and raw.ndim == 1 and first+G < raw.size
                and lower.shape == upper.shape == raw.shape
                and all(v.dtype == np.float64 for v in (raw, lower, upper))
                and np.isfinite(raw).all() and not np.isnan(lower).any()
                and not np.isnan(upper).any() and np.all(lower <= upper),
                'original_projection_deviation_domain')
        rows, names, lo, hi = (original_task_rows[k] for k in ('rows','names','lower','upper'))
        require(len(rows) == len(names) == len(lo) == len(hi)
                and len(set(names)) == len(names), 'original_projection_deviation_rows')
        index = {name:j for j,name in enumerate(names)}
        candidate = raw.copy()
        for g in range(G+1):
            coordinate = first+g
            if raw[coordinate] >= 0.:
                continue
            require(lower[coordinate] == 0.
                    and abs(raw[coordinate]) <= PRIMAL_WITNESS_TOLERANCE,
                    'original_deviation_construction_scale')
            if g < G:
                capacity = snapshot.group_work_capacity[g]
                require(math.isfinite(capacity) and capacity >= 0., 'original_group_capacity')
                terms = ({(i*G+g)*H: -1./capacity for i in range(N)} if capacity > 0. else {})
                ge, le = f'proj_ge[{g}]', f'proj_le[{g}]'
            else:
                cm, dm = snapshot.bess_charge_power_max_kw, snapshot.bess_discharge_power_max_kw
                require(all(math.isfinite(v) and v > 0. for v in (cm, dm)),
                        'original_storage_action_scales')
                terms = {base+6*H: -1./dm, base+5*H: 1./cm}
                ge, le = 'proj_ge_storage', 'proj_le_storage'
            r, t = index[ge], index[le]
            require(rows[r] == {coordinate:1., **terms}
                    and rows[t] == {coordinate:1., **{c:-v for c,v in terms.items()}}
                    and np.isposinf(hi[r]) and np.isposinf(hi[t])
                    and np.isfinite(lo[r]) and lo[r] == -lo[t], 'original_absolute_deviation_pair')
            activity = sum((Fraction(v)*Fraction(float(candidate[c]))
                            for c,v in terms.items()), Fraction())
            exact = abs(Fraction(float(lo[r]))-activity)
            encoded = float(exact)
            if Fraction(encoded) < exact:
                encoded = float(np.nextafter(encoded, np.inf))
            require(math.isfinite(encoded) and encoded <= upper[coordinate]
                    and abs(encoded-raw[coordinate]) <= PRIMAL_WITNESS_TOLERANCE,
                    'unproved_nearby_projection_deviation')
            candidate[coordinate] = encoded
            audit['changes'].append(dict(coordinate=coordinate, old=float(raw[coordinate]),
                new=encoded, original_rows=[ge,le], exact_absolute_value=[
                    exact.numerator,exact.denominator],
                basis='verified_original_absolute_deviation_rows'))
        return (candidate if audit['changes'] else None), audit
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def construct_storage_boundary_witness(snapshot, x, lb, ub, *, power_offsets, original_task_rows):
    """Propose storage boundaries and certify EVERY affected original row.

    Negative numerical flow may propose its original nonnegative boundary.
    Positive flow may move to zero only if the original canonical mode forbids
    it. A negative CURRENT flow may also propose zero when both new current
    flows are zero, initial/next SOC equal the actual snapshot EXACTLY, and the
    encoded measured current power row is checked with exact arithmetic.
    Zero is not claimed uniquely forced for an allowed negative future flow.
    No SOC, integer mode or work changes. Full original model and
    objective/strict task certificates remain mandatory outside this proposal.
    """
    audit = {'version': STORAGE_BOUNDARY_WITNESS_VERSION, 'changes': [],
             'feasibility_claimed': False}
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)
        raw, lower, upper = np.asarray(x), np.asarray(lb), np.asarray(ub)
        H, N, G = (snapshot.planning_horizon_steps, len(snapshot.tasks),
                   len(snapshot.group_work_capacity))
        mode = N*G*H+8*H+1+2*N
        require(type(H) is int and H > 0 and raw.ndim == 1
                and lower.shape == upper.shape == raw.shape
                and all(v.dtype == np.float64 for v in (raw, lower, upper))
                and np.isfinite(raw).all() and not np.isnan(lower).any()
                and not np.isnan(upper).any() and np.all(lower <= upper)
                and mode+H <= raw.size, 'original_storage_boundary_domain')
        rows, names, lo, hi = (original_task_rows[k] for k in ('rows','names','lower','upper'))
        require(len(rows) == len(names) == len(lo) == len(hi)
                and len(set(names)) == len(names), 'original_storage_boundary_rows')
        index = {name:j for j,name in enumerate(names)}
        candidate = raw.copy()
        current_same_soc = False
        for kind, maximum, blocked_mode, coefficient, rhs in (
                ('charge', snapshot.bess_charge_power_max_kw, 0., -1., 0.),
                ('discharge', snapshot.bess_discharge_power_max_kw, 1., 1., 1.)):
            start = power_offsets[kind]
            require(type(start) is int and start >= 0 and start+H <= mode
                    and math.isfinite(maximum) and maximum > 0., 'original_storage_coordinates')
            for k in range(H):
                column, selector = start+k, mode+k
                current_allowed_negative = (k == 0 and raw[selector] != blocked_mode
                                            and raw[column] < 0.)
                if k == 0 and raw[selector] != blocked_mode and not current_allowed_negative:
                    continue
                if (raw[column] == 0.
                        or (raw[column] > 0. and raw[selector] != blocked_mode)):
                    continue
                require(lower[column] == 0. and abs(raw[column]) <= PRIMAL_WITNESS_TOLERANCE
                        and raw[selector] in (0., 1.)
                        and 0. <= lower[selector] <= raw[selector] <= upper[selector] <= 1.,
                        'original_mode_or_construction_scale')
                name = f'storage_excl_{kind}[{k}]'
                r = index[name]
                require(rows[r] == {column:1., selector:coefficient*maximum}
                        and np.isneginf(lo[r]) and hi[r] == rhs*maximum,
                        'original_storage_exclusion_row')
                candidate[column] = 0.
                current_same_soc |= current_allowed_negative
                audit['changes'].append(dict(coordinate=column, old=float(raw[column]), new=0.,
                    step=snapshot.step+k, variable=kind, original_row=name,
                    canonical_mode=float(raw[selector]), basis=(
                        'original_current_boundary_same_realized_soc'
                        if current_allowed_negative else
                        'original_current_fixed_mode_unique_zero' if k == 0 else
                        'original_nonnegative_boundary_candidate' if raw[column] < 0.
                        else 'original_fixed_mode_unique_zero')))
        if not audit['changes']:
            return None, audit
        if current_same_soc:
            charge, discharge = power_offsets['charge'], power_offsets['discharge']
            soc = N*G*H+7*H
            require(candidate[charge] == candidate[discharge] == 0.
                    and raw[soc] == raw[soc+1] == snapshot.soc_kwh,
                    'current_boundary_must_preserve_exact_realized_SOC')
            context = snapshot.current_execution_power
            require(context is not None, 'original_measured_current_power_required')
            context = CurrentExecutionPowerEnvelope.model_validate(context.model_dump())
            require(context is not None and context.observed_step == snapshot.step
                    and context.delta_t_hours == snapshot.delta_t_hours
                    and len(context.group_power_coeff_kw_per_work) == G,
                    'original_measured_current_power_required')
            expected = {(i*G+g)*H: float(value) for i in range(N)
                        for g, value in enumerate(context.group_power_coeff_kw_per_work) if value}
            expected.update({charge: 1., discharge: -1.})
            r = index['current_execution_power[0]']
            headroom = math.fsum([snapshot.access_limit_kw, context.pv_available_kw,
                                 context.wind_available_kw, -context.base_idc_power_kw])
            require(rows[r] == expected and np.isneginf(lo[r]) and hi[r] == headroom,
                    'original_measured_current_power_encoding')
            activity = sum((Fraction(float(value))*Fraction(float(candidate[column]))
                            for column, value in rows[r].items()), Fraction())
            require(activity <= Fraction(headroom), 'strict_measured_current_power_failure')
            audit['current_same_realized_soc_boundary'] = dict(
                passed=True, actual_initial_soc=snapshot.soc_kwh,
                unchanged_planned_next_soc=float(raw[soc+1]), actual_current_action=0.)
            audit['current_measured_power_exact'] = dict(
                passed=True, row='current_execution_power[0]',
                activity=[activity.numerator, activity.denominator],
                headroom=[Fraction(headroom).numerator, Fraction(headroom).denominator])
        changed = {item['coordinate'] for item in audit['changes']}
        tolerance = Fraction(PRIMAL_WITNESS_TOLERANCE)
        checked, residual = [], Fraction()
        for r, row in enumerate(rows):
            if not any(c in row for c in changed):
                continue
            require(all(math.isfinite(v) for v in row.values())
                    and not np.isnan(lo[r]) and not np.isnan(hi[r]) and lo[r] <= hi[r],
                    'invalid_affected_original_row')
            activity = sum((Fraction(float(v))*Fraction(float(candidate[c]))
                            for c,v in row.items()), Fraction())
            excess = max(Fraction(),
                Fraction(float(lo[r]))-activity if np.isfinite(lo[r]) else Fraction(),
                activity-Fraction(float(hi[r])) if np.isfinite(hi[r]) else Fraction())
            require(excess <= tolerance, 'affected_original_row_not_certified:'+names[r])
            checked.append(r)
            residual = max(residual, excess)
        require(checked and all(lower[c] <= candidate[c] <= upper[c] for c in changed),
                'original_boundary_variable_bounds')
        return candidate, {**audit, 'affected_original_rows_certified': checked,
                           'max_exact_affected_row_residual': float(residual),
                           'original_certificate_tolerance': PRIMAL_WITNESS_TOLERANCE}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def normalize_execution_witness(snapshot, x, lb, ub, *, power_offsets, pv_available,
                                wind_available, task_domain=None, original_task_rows=None):
    """Use a nearby full-supply boundary only when native curtailment is negative.

    PV/wind availability is the caller's original visible planning input. Both
    native renewable uses must already be nonnegative and within eight binary64
    spacings of full supply; this guard selects a construction, not a physical
    acceptance tolerance. Grid is derived from original demand and unchanged
    storage. A separate original-row capacity construction may transfer an
    actual task debit to its existing later positive support. A separate exact
    storage boundary proposal independently checks every affected original row;
    current flow changes only at a proved original mode-forced boundary or at
    a zero-current boundary with EXACTLY identical realized next SOC and exact
    measured-power verification.
    SOC and integer variables remain unchanged. The caller
    recertifies everything.
    """
    audit = {'version': EXECUTION_WITNESS_VERSION,
             'renewable_boundary': {'changes': []}, 'task_tail': {'changes': []}}
    raw, lower, upper = np.asarray(x), np.asarray(lb), np.asarray(ub)
    H = snapshot.planning_horizon_steps
    pv, wind = np.asarray(pv_available), np.asarray(wind_available)
    if (raw.ndim != 1 or raw.dtype != np.float64 or lower.shape != raw.shape
            or upper.shape != raw.shape or lower.dtype != np.float64
            or upper.dtype != np.float64 or not np.isfinite(raw).all()
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper)
            or type(H) is not int or H < 1 or pv.shape != (H,) or wind.shape != (H,)
            or pv.dtype.kind not in 'fi' or wind.dtype.kind not in 'fi'
            or not np.isfinite(pv).all() or not np.isfinite(wind).all()
            or np.any(pv < 0.) or np.any(wind < 0.)
            or not isinstance(power_offsets, dict) or set(power_offsets) != set(_POWER_NAMES)):
        return None, {**audit, 'reason': 'invalid_original_power_domain'}
    indices = []
    for name in _POWER_NAMES:
        offset = power_offsets[name]
        if type(offset) is not int or offset < 0 or offset+H > raw.size:
            return None, {**audit, 'reason': 'invalid_original_power_indices'}
        indices.extend(range(offset, offset+H))
    service_size = len(snapshot.tasks)*len(snapshot.group_work_capacity)*H
    if len(set(indices)) != len(indices) or min(indices) < service_size:
        return None, {**audit, 'reason': 'overlapping_original_power_indices'}
    candidate = raw.copy()
    projection_candidate = None
    if original_task_rows is not None:
        projection_candidate, projection_audit = construct_projection_deviation_witness(
            snapshot, candidate, lower, upper, original_task_rows=original_task_rows)
        audit['projection_deviation'] = projection_audit
        if projection_candidate is not None:
            candidate = projection_candidate
    storage_candidate = None
    if original_task_rows is not None:
        storage_candidate, storage_audit = construct_storage_boundary_witness(
            snapshot, candidate, lower, upper, power_offsets=power_offsets,
            original_task_rows=original_task_rows)
        audit['storage_boundary'] = storage_audit
        if storage_candidate is not None:
            candidate = storage_candidate
    capacity_candidate = None
    if task_domain is not None and original_task_rows is not None:
        capacity_candidate, capacity_audit = normalize_group_capacity(
            snapshot, candidate, lower, upper, task_domain=task_domain,
            original_task_rows=original_task_rows)
        audit['group_capacity'] = capacity_audit
        if capacity_candidate is not None:
            candidate = capacity_candidate
    for k in range(H):
        j = {name: power_offsets[name]+k for name in _POWER_NAMES}
        curtail = float(raw[j['curtail']])
        supply = (float(pv[k]), float(wind[k]))
        flows = (float(raw[j['pv']]), float(raw[j['wind']]))
        spacing = tuple(float(np.spacing(max(abs(v), 1.))) for v in supply)
        if (curtail >= 0. or -curtail > 8.*math.fsum(spacing)
                or any(flow < 0. or abs(flow-available) > 8.*ulp
                       for flow, available, ulp in zip(flows, supply, spacing, strict=True))
                or any(lower[j[name]] != 0. or upper[j[name]] != available
                       for name, available in zip(('pv', 'wind'), supply, strict=True))
                or lower[j['curtail']] != 0.):
            continue
        try:
            grid = math.fsum((float(raw[j['pidc']]), float(candidate[j['charge']]),
                              -float(candidate[j['discharge']]), -supply[0], -supply[1]))
        except OverflowError:
            return None, {**audit, 'reason': 'nonfinite_original_energy_construction'}
        if not math.isfinite(grid):
            return None, {**audit, 'reason': 'nonfinite_original_energy_construction'}
        # Choose the original full-supply boundary and derive its grid flow.
        # These are new equation values, not min/max projections of native values.
        for name, value in zip(('pgrid', 'pv', 'wind', 'curtail'),
                               (grid, *supply, 0.), strict=True):
            index = j[name]
            if candidate[index] != value:
                audit['renewable_boundary']['changes'].append({
                    'step': snapshot.step+k, 'coordinate': index, 'variable': name,
                    'old': float(candidate[index]), 'new': value})
                candidate[index] = value
    if original_task_rows is None:
        tail, tail_audit = normalize_task_completion(
            snapshot, candidate, lower, upper, task_domain=task_domain)
    else:
        tail, tail_audit = normalize_zero_supported_completion(
            snapshot, candidate, lower, upper, task_domain=task_domain,
            original_task_rows=original_task_rows)
    audit['task_tail'] = tail_audit
    if tail is not None:
        candidate = tail
    if (not audit['renewable_boundary']['changes'] and tail is None
            and capacity_candidate is None and storage_candidate is None
            and projection_candidate is None):
        return None, audit
    if (not np.isfinite(candidate).all() or np.any(candidate < lower)
            or np.any(candidate > upper) or tail_audit.get('reason')):
        return None, {**audit, 'reason': 'exact_original_domain_construction_failed'}
    return candidate, audit
