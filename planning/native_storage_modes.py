"""Choose objective-neutral binary representatives, certified against every original row."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds

from planning.certificates import PRIMAL_WITNESS_TOLERANCE

ZERO_CHARGE_MODE_VERSION = 'original-row-certified-zero-charge-mode-map-v1'
TERMINAL_DISCHARGE_BOUND_VERSION = 'original-terminal-energy-current-storage-bound-v2'


def verified_terminal_discharge_bound(*, snapshot, matrix, row_names, row_lower,
                                      row_upper, bounds, integrality):
    """Tighten disposable current discharge using original integer exclusivity.

    At z0=0, C0=0. Summing original SOC equalities and dropping nonnegative
    future discharge gives b*D0 <= SOC0-SOCH_lower+a*sum(C_future_upper).
    At z0=1, original exclusivity gives D0=0. Both cases therefore obey one
    unconditional bound. A strictly positive lower bound on current charge is
    also derived when the verified terminal energy deficit requires it; original
    binary exclusivity then forces current charge mode. Exact binary64 rationals
    and conservative original residual/rounding guards never relax original rows.
    """
    lb, ub = np.asarray(bounds.lb), np.asarray(bounds.ub)
    original = Bounds(lb.copy(), ub.copy())
    audit = dict(version=TERMINAL_DISCHARGE_BOUND_VERSION, verified=False,
                 feasibility_claimed=False, optimality_claimed=False,
                 original_bounds_unchanged=True, applied=False)
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)

        s = snapshot
        H, N, G = s.planning_horizon_steps, len(s.tasks), len(s.group_work_capacity)
        require(type(H) is int and 1 <= H <= 96 and lb.ndim == 1
                and ub.shape == lb.shape == np.asarray(integrality).shape
                and matrix.shape == (len(row_names), lb.size)
                and np.asarray(row_lower).shape == np.asarray(row_upper).shape == (len(row_names),)
                and not any(np.isnan(v).any() for v in (lb, ub, row_lower, row_upper))
                and np.all(lb <= ub) and matrix.has_canonical_format
                and np.isfinite(matrix.data).all(), 'original_terminal_energy_domain')
        charge, discharge, soc = (N*G*H+j*H for j in (5, 6, 7))
        mode = soc+H+1+2*N
        require(mode < lb.size and soc+H < lb.size, 'original_terminal_energy_coordinates')
        dt, ec, ed = s.delta_t_hours, s.bess_charge_efficiency, s.bess_discharge_efficiency
        require(math.isfinite(dt) and dt > 0. and all(math.isfinite(v) and 0. < v <= 1.
                for v in (ec, ed)), 'original_storage_energy_scales')
        a, b = ec*dt, dt/ed
        require(math.isfinite(a) and math.isfinite(b) and min(a, b) > 0.,
                'representable_original_energy_coefficients')
        index = {name: i for i, name in enumerate(row_names)}
        require(len(index) == len(row_names), 'unique_original_row_names')

        def row(name, expected, lower, upper):
            r = index[name]
            actual = matrix.getrow(r)
            encoded = {int(c): float(v) for c, v in zip(
                actual.indices, actual.data, strict=True) if v}
            require(encoded == expected and row_lower[r] == lower and row_upper[r] == upper,
                    'original_terminal_energy_row:'+name)

        for k in range(H):
            row(f'soc_dynamics[{k}]', {soc+k+1: 1., soc+k: -1.,
                charge+k: -a, discharge+k: b}, 0., 0.)
        row('soc_initial', {soc: 1.}, s.soc_kwh, s.soc_kwh)
        cm, dm = s.bess_charge_power_max_kw, s.bess_discharge_power_max_kw
        require(all(math.isfinite(v) and v > 0. for v in (cm, dm)),
                'positive_original_storage_power')
        row('storage_excl_charge[0]', {charge: 1., mode: -cm}, -np.inf, 0.)
        row('storage_excl_discharge[0]', {discharge: 1., mode: dm}, -np.inf, dm)
        require(integrality[mode] == 1 and 0. <= lb[mode] <= ub[mode] <= 1.
                and np.all(lb[charge:discharge+H] >= 0.)
                and np.isfinite(ub[charge+1:charge+H]).all()
                and math.isfinite(s.soc_kwh) and math.isfinite(lb[soc+H]),
                'original_integer_nonnegative_storage_domain')
        future = sum((Fraction(float(v)) for v in ub[charge+1:charge+H]), Fraction())
        exact = (Fraction(s.soc_kwh)-Fraction(float(lb[soc+H]))+Fraction(a)*future)/Fraction(b)
        tolerance = Fraction(PRIMAL_WITNESS_TOLERANCE)
        # H dynamics, initial/terminal bounds, charge-upper/C0-exclusion
        # residuals, and future discharge lower-bound residuals. Mode1 permits
        # only its original D0 exclusion residual. No original row is relaxed.
        guard = (H+4+(H+1)*Fraction(a)+(H-1)*Fraction(b))*tolerance/Fraction(b)+tolerance
        limit = max(tolerance, exact+guard)
        encoded = float(limit)
        if Fraction(encoded) < limit:
            encoded = float(np.nextafter(encoded, np.inf))
        upper = min(float(ub[discharge]), encoded)
        require(upper >= lb[discharge], 'positive_original_discharge_lower')
        native = Bounds(lb.copy(), ub.copy())
        native.ub[discharge] = upper
        charge_proof = {'verified': False, 'reason': 'finite_storage_box_required'}
        # Sum the SAME verified original dynamics in the opposite direction:
        # a*C0 >= terminal_lower - initial - a*sum(future_charge_upper).
        # Include each original residual AND a conservative floating dot-product
        # error over the finite physical box. This bound can only remove modes
        # that cannot meet the unchanged original terminal energy requirement.
        storage_lb, storage_ub = lb[charge:soc+H+1], ub[charge:soc+H+1]
        if np.isfinite(storage_lb).all() and np.isfinite(storage_ub).all():
            magnitude = [max(abs(Fraction(float(low))), abs(Fraction(float(high))))+tolerance
                         for low, high in zip(storage_lb, storage_ub, strict=True)]
            epsilon = Fraction(float(np.finfo(np.float64).eps))
            gamma = 8*epsilon/(1-8*epsilon)
            round_guard = gamma*sum((magnitude[2*H+k+1]+magnitude[2*H+k]
                +Fraction(a)*magnitude[k]+Fraction(b)*magnitude[H+k]
                for k in range(H)), Fraction())
            energy_guard = (H+2+(H-1)*Fraction(a)+H*Fraction(b))*tolerance+round_guard
            charge_lower = (Fraction(float(lb[soc+H]))-Fraction(s.soc_kwh)
                            -Fraction(a)*future-energy_guard)/Fraction(a)
            charge_proof = {'verified': False, 'reason': 'no_strict_positive_current_charge',
                'exact_guarded_lower': [charge_lower.numerator, charge_lower.denominator],
                'floating_dot_energy_guard': [round_guard.numerator, round_guard.denominator]}
            if charge_lower > tolerance and ub[mode] == 1.:
                encoded_lower = float(charge_lower)
                if Fraction(encoded_lower) > charge_lower:
                    encoded_lower = float(np.nextafter(encoded_lower, -np.inf))
                if encoded_lower <= ub[charge]:
                    native.lb[charge] = max(float(lb[charge]), encoded_lower)
                    native.lb[mode] = 1.
                    charge_proof.update(verified=True, reason='original_terminal_deficit',
                        native_current_charge_lower_kw=float(native.lb[charge]),
                        current_mode_fixed_to_charge=True,
                        all_original_integer_points_preserved=True)
        return native, {**audit, 'current_charge_bound': charge_proof, 'verified': True,
            'applied': bool(upper < ub[discharge] or charge_proof['verified']),
            'all_original_integer_points_preserved': True,
            'noncharging_exact_upper': [exact.numerator, exact.denominator],
            'derived_only_numeric_guard': [guard.numerator, guard.denominator],
            'native_current_discharge_upper_kw': upper, 'checked_soc_equalities': H,
            'initial_soc_and_terminal_lower_preserved': True}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return original, {**audit, 'reason': str(error)}


def verified_zero_charge_mode_bounds(
    *, matrix, row_lower, row_upper, bounds, integrality, objectives,
    charge_columns, mode_columns,
):
    """Map a free mode to zero only when original rows prove the map feasible.

    No power or state is changed: charge must already be exactly fixed to zero.
    Reducing z relaxes a row's upper side for a positive coefficient, and its
    lower side for a negative coefficient. Any adverse finite side must hold at
    z=0 for the entire original box of other variables. Exact rational arithmetic
    certifies those sides; no tolerance, assumed row name or solver is used.
    Each individually proved map preserves all three objectives and composes
    with the others. Full original certification remains mandatory downstream.
    """
    lb, ub = np.asarray(bounds.lb), np.asarray(bounds.ub)
    n = lb.size
    if (lb.shape != (n,) or ub.shape != (n,) or matrix.shape[1] != n
            or np.asarray(integrality).shape != (n,) or not objectives
            or any(np.asarray(c).shape != (n,) for c in objectives)
            or len(charge_columns) != len(mode_columns)
            or np.asarray(row_lower).shape != (matrix.shape[0],)
            or np.asarray(row_upper).shape != (matrix.shape[0],)):
        raise ValueError('invalid zero-charge original model shapes')
    columns = [*charge_columns, *mode_columns]
    if (any(type(k) is not int or not 0 <= k < n for k in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError('invalid original charge/mode columns')
    rows = matrix.tocsr(copy=True)
    if (not rows.has_canonical_format or not np.isfinite(rows.data).all()
            or any(np.isnan(v).any() for v in (lb, ub, row_lower, row_upper))
            or any(not np.isfinite(c).all() for c in objectives)):
        raise ValueError('invalid zero-charge original numerical domain')
    by_column = rows.tocsc()
    chosen, proofs = [], []
    free_count = 0
    candidates = 0
    for charge, mode in zip(charge_columns, mode_columns, strict=True):
        if not (lb[mode] == 0. and ub[mode] == 1. and integrality[mode] == 1):
            continue
        free_count += 1
        if lb[charge] != 0. or ub[charge] != 0.:
            continue
        candidates += 1
        if any(c[mode] != 0. for c in objectives):
            continue
        start, stop = by_column.indptr[mode:mode+2]
        affected = by_column.indices[start:stop]
        coefficients = by_column.data[start:stop]
        checks = []
        verified = True
        for r, coefficient in zip(affected, coefficients, strict=True):
            if coefficient == 0.:
                continue
            lower_side = coefficient > 0.
            bound = row_lower[r] if lower_side else row_upper[r]
            if (lower_side and np.isneginf(bound)) or (not lower_side and np.isposinf(bound)):
                continue
            if not np.isfinite(bound):
                verified = False
                break
            extreme = Fraction(0)
            for p in range(rows.indptr[r], rows.indptr[r+1]):
                col, value = rows.indices[p], rows.data[p]
                if col == mode or value == 0.:
                    continue
                # Minimum for an adverse lower side; maximum for an upper side.
                endpoint = lb[col] if (value > 0.) == lower_side else ub[col]
                if not np.isfinite(endpoint):
                    verified = False
                    break
                extreme += Fraction(float(value)) * Fraction(float(endpoint))
            if not verified:
                break
            limit = Fraction(float(bound))
            if (lower_side and extreme < limit) or (not lower_side and extreme > limit):
                verified = False
                break
            checks.append(dict(row=int(r), side='lower' if lower_side else 'upper',
                               extreme=[extreme.numerator, extreme.denominator],
                               original_bound=[limit.numerator, limit.denominator]))
        if verified:
            chosen.append(mode)
            proofs.append(dict(mode_column=mode, charge_column=charge,
                               affected_rows=[int(r) for r in affected], adverse_sides=checks))
    native_upper = ub.copy()
    native_upper[chosen] = 0.
    return Bounds(lb.copy(), native_upper), {
        'version': ZERO_CHARGE_MODE_VERSION, 'original_free_modes': free_count,
        'exact_zero_charge_candidates': candidates, 'verified_mode_columns': chosen,
        'all_affected_original_rows_verified': True, 'proofs': proofs,
        'original_bounds_unchanged': True, 'physical_power_and_state_unchanged': True,
        'all_objectives_unchanged': True,
    }
