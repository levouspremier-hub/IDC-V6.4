"""An integer-equivalent current reserve row, derived only from verified original rows."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

CURRENT_RESERVE_HULL_VERSION = 'original-service-bound-current-reserve-row-v1'
CURRENT_MODE_OBJECTIVE_BOUND_VERSION = 'original-L1-mode-objective-bound-v1'
CURRENT_GROUP_COST_VERSION = 'original-single-group-work-dual-cost-hull-v1'


def _fraction(value):
    return Fraction(float(value))


def _upper(value):
    encoded = float(value)
    return float(np.nextafter(encoded, np.inf)) if _fraction(encoded) < value else encoded


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified_current_reserve_cut(
    *, snapshot, rows, names, row_lower, row_upper, lb, ub, integrality, offsets,
):
    """Preserve z=0 and z=1 exactly while strengthening the fractional domain.

    The original reserve is charge+service+M*z <= R. Put h=R-M exactly.
    Original business/rate rows and the queue balance imply service <= U.
    Hardware exclusion implies charge=0 at z=0, so a valid new M is
    max(U-h, 0). At z=1 the original reserve supplies the bound. Both the
    new M and RHS are encoded upwards; original rows remain authoritative.
    Any missing or unequal original template suppresses the cut.
    """
    audit = dict(version=CURRENT_RESERVE_HULL_VERSION, verified=False, native_extra_rows=0)
    try:
        _require(len(rows) == len(names) == len(row_lower) == len(row_upper), 'row_shapes')
        _require(len(set(names)) == len(names), 'duplicate_row_names')
        indices = {name: i for i, name in enumerate(names)}
        H, G, N = (snapshot.planning_horizon_steps, len(snapshot.group_work_capacity),
                   len(snapshot.tasks))
        guard = snapshot.service_guard
        _require(guard is not None and guard.version == 'arrived-service-reserve-v3', 'guard')
        charge, mode, aggregate, backlog, business = (
            offsets[k] for k in ('charge', 'mode', 'aggregate', 'backlog', 'business'))
        _require(lb[mode] == 0. and ub[mode] == 1. and integrality[mode] == 1, 'free_binary')
        _require(lb[charge] >= 0., 'nonnegative_charge')
        def allocation(i, g, k):
            return (i*G+g)*H+k
        known = Fraction(0)
        task_proofs = []
        for i, task in enumerate(snapshot.tasks):
            b = indices[f'business_balance[{i}]']
            rate = indices[f'task_rate[{i},0]']
            all_columns = [allocation(i, g, k) for g in range(G) for k in range(H)]
            current = [allocation(i, g, 0) for g in range(G)]
            _require(rows[b] == {business+i: 1., **{c: 1. for c in all_columns}}
                     and row_lower[b] == row_upper[b] == task.remaining_work
                     and lb[business+i] >= 0. and np.all(lb[all_columns] >= 0.), 'business')
            _require(rows[rate] == {c: 1. for c in current} and np.isneginf(row_lower[rate])
                     and row_upper[rate] == task.max_rate_work_per_step, 'rate')
            limits = [_fraction(task.remaining_work), _fraction(task.max_rate_work_per_step)]
            _require(np.all(ub[current] >= lb[current]), 'current_domain')
            if np.isfinite(ub[current]).all():
                limits.append(sum((_fraction(x) for x in ub[current]), Fraction(0)))
            maximum = min(limits)
            _require(maximum >= 0, 'negative_work')
            known += maximum
            task_proofs.append(dict(task=i, business_row=b, rate_row=rate,
                                    current_work_upper=[maximum.numerator, maximum.denominator]))
        queue = indices['aggregate_backlog_balance[0]']
        arrival = guard.aggregate_arrival_work[0]
        _require(rows[queue] == {backlog+1: 1., backlog: -1., aggregate: 1.}
                 and row_lower[queue] == row_upper[queue] == arrival, 'queue')
        aggregate_upper = min(_fraction(ub[aggregate]),
                              _fraction(ub[backlog])+_fraction(arrival)-_fraction(lb[backlog+1]))
        _require(aggregate_upper >= 0 and lb[aggregate] >= 0., 'aggregate_domain')
        exclusion = indices['storage_excl_charge[0]']
        cmax = float(snapshot.bess_charge_power_max_kw)
        _require(cmax >= 0. and rows[exclusion] == {charge: 1., mode: -cmax}
                 and np.isneginf(row_lower[exclusion]) and row_upper[exclusion] == 0., 'exclusion')
        reserve = indices['schedule_coupled_charging_reserve[0]']
        coefficients = guard.reserve_power_coefficients_kw_per_work[0]
        _require(len(coefficients) == G and np.isfinite(coefficients).all()
                 and min(coefficients) >= 0., 'reserve_coefficients')
        peak = max(coefficients)
        original_M = cmax + sum(c*w for c, w in zip(
            coefficients, snapshot.group_work_capacity, strict=True))
        original_M += peak * sum(snapshot.group_work_capacity)
        original_rhs = max(snapshot.access_limit_kw-guard.reserve_base_power_kw[0], 0.) + original_M
        expected = {charge: 1., aggregate: peak, mode: original_M,
                    **{allocation(i, g, 0): coefficients[g] for i in range(N) for g in range(G)}}
        _require(rows[reserve] == expected and np.isneginf(row_lower[reserve])
                 and row_upper[reserve] == original_rhs, 'original_reserve')
        service_upper = _fraction(peak) * (known+aggregate_upper)
        headroom = _fraction(original_rhs)-_fraction(original_M)
        new_M = _upper(max(Fraction(0), service_upper-headroom))
        rhs = _upper(headroom+_fraction(new_M))
        _require(0. <= new_M < original_M and _fraction(rhs) >= service_upper
                 and _fraction(rhs)-_fraction(new_M) >= headroom, 'no_verified_strengthening')
        row = dict(rows[reserve])
        row[mode] = new_M
        return row, {**audit, 'verified': True, 'native_extra_rows': 1, 'row_upper': rhs,
                     'original_M': original_M, 'new_M': new_M, 'task_upper_proofs': task_proofs,
                     'queue_row': queue, 'exclusion_row': exclusion, 'reserve_row': reserve,
                     'exact_headroom': [headroom.numerator, headroom.denominator],
                     'service_power_upper': [service_upper.numerator, service_upper.denominator],
                     'both_original_integer_cases_preserved': True}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def _fractional_benefit_upper(items, budget):
    """Exact fractional knapsack; each item is (resource, benefit, maximum)."""
    _require(budget >= 0 and all(min(item) >= 0 for item in items), 'knapsack_domain')
    total = sum((profit*limit for weight, profit, limit in items if weight == 0), Fraction())
    positive = [item for item in items if item[0] > 0]
    for weight, profit, limit in sorted(positive, key=lambda item: item[1]/item[0], reverse=True):
        amount = min(limit, budget/weight)
        total += profit*amount
        budget -= weight*amount
    return total


def _lower(value):
    encoded = float(value)
    return float(np.nextafter(encoded, -np.inf)) if _fraction(encoded) > value else encoded


def verified_current_reserve_cuts(*, proposal, objective, task_domain=None, **original):
    """Return the reserve cut and an independently checked L1 objective cut.

    For each binary charge mode, upper-bound the reduction of the original
    L1 objective from zero service/power. In mode 0 the verified work bound
    limits compute benefit. In mode 1 the original reserve limits combined
    compute/charge benefit. Exact fractional knapsacks relax these domains;
    their benefits are upper bounds, so the resulting objectives are lower
    bounds. Downward encoding retains both original integer cases. No
    objective coefficient or original row/bound is changed.
    """
    reserve, reserve_audit = verified_current_reserve_cut(**original)
    audit = dict(version=CURRENT_MODE_OBJECTIVE_BOUND_VERSION, verified=False, native_extra_rows=0)
    try:
        _require(reserve_audit['verified'], 'original_reserve_proof')
        snapshot, offsets = original['snapshot'], original['offsets']
        rows, names = original['rows'], original['names']
        lower, upper, lb, ub = (original[k] for k in ('row_lower', 'row_upper', 'lb', 'ub'))
        indices = {name: i for i, name in enumerate(names)}
        H, G, N = (snapshot.planning_horizon_steps, len(snapshot.group_work_capacity),
                   len(snapshot.tasks))
        charge, discharge, mode, deviation, storage_deviation = (
            offsets[k] for k in ('charge', 'discharge', 'mode', 'deviation', 'storage_deviation'))
        special = [charge, discharge, mode, storage_deviation, *range(deviation, deviation+G)]
        _require(len(set(special)) == len(special) and min(special) >= N*G*H
                 and max(special) < len(lb), 'distinct_columns')
        _require(np.all(np.asarray(lb)[special] >= 0.), 'nonnegative_domains')
        expected = np.zeros(len(lb))
        expected[deviation:deviation+G], expected[storage_deviation] = 1/G, 1.
        _require(np.array_equal(objective, expected), 'original_objective')
        _require(len(proposal.compute_actions) == G, 'raw_shape')
        compute, power, baseline = [], [], Fraction()
        weight = _fraction(1/G)
        coefficients = snapshot.service_guard.reserve_power_coefficients_kw_per_work[0]
        for g, raw in enumerate(proposal.compute_actions):
            _require(np.isfinite(raw) and 0. <= raw <= 1., 'raw_compute')
            capacity = snapshot.group_work_capacity[g]
            _require(np.isfinite(capacity) and capacity > 0., 'group_capacity')
            inverse = 1/capacity
            current = [(i*G+g)*H for i in range(N)]
            ge, le = indices[f'proj_ge[{g}]'], indices[f'proj_le[{g}]']
            _require(rows[ge] == {deviation+g: 1., **{c: -inverse for c in current}}
                     and lower[ge] == -raw and np.isposinf(upper[ge])
                     and rows[le] == {deviation+g: 1., **{c: inverse for c in current}}
                     and lower[le] == raw and np.isposinf(upper[le]), 'original_compute_L1')
            maximum, profit = _fraction(raw)/_fraction(inverse), weight*_fraction(inverse)
            compute.append((Fraction(1), profit, maximum))
            power.append((_fraction(coefficients[g]), profit, maximum))
            baseline += weight*_fraction(raw)
        cmax, dmax = snapshot.bess_charge_power_max_kw, snapshot.bess_discharge_power_max_kw
        _require(np.isfinite([cmax, dmax]).all() and min(cmax, dmax) > 0., 'power_scales')
        raw = proposal.storage_action
        _require(np.isfinite(raw) and -1. <= raw <= 1., 'raw_storage')
        exclusion = indices['storage_excl_discharge[0]']
        _require(rows[exclusion] == {discharge: 1., mode: dmax}
                 and np.isneginf(lower[exclusion]) and upper[exclusion] == dmax,
                 'original_discharge_exclusion')
        ge, le = indices['proj_ge_storage'], indices['proj_le_storage']
        _require(rows[ge] == {storage_deviation: 1., discharge: -1/dmax, charge: 1/cmax}
                 and lower[ge] == -raw and np.isposinf(upper[ge])
                 and rows[le] == {storage_deviation: 1., discharge: 1/dmax, charge: -1/cmax}
                 and lower[le] == raw and np.isposinf(upper[le]), 'original_storage_L1')
        baseline += abs(_fraction(raw))
        work = sum((Fraction(*p['current_work_upper']) for p in reserve_audit['task_upper_proofs']),
                   Fraction())
        compute_benefit = _fractional_benefit_upper(compute, work)
        benefit0 = compute_benefit
        if raw > 0.:
            _require(ub[discharge] >= 0., 'discharge_upper')
            benefit0 += min(_fraction(raw), _fraction(1/dmax)*_fraction(ub[discharge]))
        if raw < 0.:
            power.append((Fraction(1), _fraction(1/cmax),
                          min(_fraction(ub[charge]), abs(_fraction(raw))/_fraction(1/cmax))))
        headroom = Fraction(*reserve_audit['exact_headroom'])
        benefit1 = _fractional_benefit_upper(power, headroom)
        l0, l1 = baseline-benefit0, baseline-benefit1
        beta = _lower(l0)
        alpha = _lower(l1-_fraction(beta))
        _require(np.isfinite([beta, alpha]).all() and _fraction(beta) <= l0
                 and _fraction(beta)+_fraction(alpha) <= l1, 'downward_encoding')
        row = {c: float(value) for c, value in enumerate(objective) if value != 0.}
        row[mode] = -alpha
        group_rows, group_proof = _verified_group_cost_cuts(
            original, task_domain, reserve_audit, objective, compute, work, compute_benefit, l0, l1)
        return reserve, reserve_audit, row, {**audit, 'verified': True, 'native_extra_rows': 1,
            'row_lower': beta, 'mode_slope': alpha,
            'exact_noncharging_lower': [l0.numerator, l0.denominator],
            'exact_charging_lower': [l1.numerator, l1.denominator],
            'original_storage_raw': float(raw), 'original_discharge_inverse': float(1/dmax),
            'both_original_integer_cases_preserved': True,
            'group_cost_cuts': group_rows, 'group_cost_proof': group_proof}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, ZeroDivisionError) as error:
        return reserve, reserve_audit, None, {**audit, 'reason': str(error)}


def _work_shadow_price(items, work, benefit):
    """Certify a supporting dual of the exact unit-resource work knapsack."""
    _require(work >= 0 and all(w == 1 and p >= 0 and q >= 0 for w, p, q in items),
             'work_knapsack_domain')
    remaining, shadow = work, Fraction()
    for _, profit, limit in sorted(items, key=lambda item: item[1], reverse=True):
        if limit == 0:
            continue
        if remaining <= limit:
            shadow = profit
            break
        remaining -= limit
    dual = shadow*work + sum((q*max(p-shadow, Fraction()) for _, p, q in items), Fraction())
    _require(dual == benefit, 'work_knapsack_primal_dual')
    return shadow


def _verified_group_cost_cuts(original, domain, reserve, objective, items, work, benefit, l0, l1):
    """C >= L0+lambda*(W-T), plus original integer single-group support.

    If m tasks select this group, their total service is at most its capacity.
    Other tasks retain their verified work upper bounds. The m smallest task
    bounds therefore give a lower bound on W-T. For r fully fitting smallest
    bounds, choose delta <= (prefix[m]-capacity)/(m-r) for every m>r.
    This proves C >= L0+lambda*delta*(sum(y)-r) at z=0. At z=1 the L1
    bound supplies a valid mode coefficient. Every encoded coefficient is
    rounded down in its affine lower-bound form; no original row is relaxed.
    """
    audit = dict(version=CURRENT_GROUP_COST_VERSION, verified=False, native_extra_rows=0)
    try:
        snapshot = original['snapshot']
        _require(domain is not None and domain.snapshot is snapshot
                 and domain.n_variables == len(original['lb']), 'original_task_domain')
        H, G, N = (snapshot.planning_horizon_steps, len(snapshot.group_work_capacity),
                   len(snapshot.tasks))
        bounds = {p['task']: Fraction(*p['current_work_upper'])
                  for p in reserve['task_upper_proofs']}
        tasks = [i for i in domain.single if bounds[i] > 0]
        _require(tasks and len(set(tasks)) == len(tasks), 'eligible_single_tasks')
        shadow = _work_shadow_price(items, work, benefit)
        _require(shadow > 0, 'no_positive_work_shadow_price')
        keys = ('rows', 'names', 'row_lower', 'row_upper', 'lb', 'ub', 'integrality')
        rows, names, lo, hi, lb, ub, integer = (original[k] for k in keys)
        index = {name: i for i, name in enumerate(names)}
        selectors = [domain.group(i, g, 0) for i in tasks for g in range(G)]
        mode = original['offsets']['mode']
        _require(len(set(selectors)) == len(selectors) and mode not in selectors
                 and min(selectors) >= N*G*H and max(selectors) < len(lb), 'distinct_selectors')
        _require(all(integer[c] == 1 and 0. <= lb[c] <= ub[c] <= 1. and objective[c] == 0.
                     for c in selectors), 'original_selector_domain')
        for i in tasks:
            r = index[f'task_single_group[{i},0]']
            _require(rows[r] == {domain.group(i, g, 0): 1. for g in range(G)}
                     and np.isneginf(lo[r]) and hi[r] == 1., 'original_single_group')
            for g in range(G):
                r = index[f'task_group_support[{i},{g},0]']
                maximum = min(snapshot.tasks[i].remaining_work,
                              snapshot.tasks[i].max_rate_work_per_step,
                              snapshot.group_work_capacity[g])
                _require(rows[r] == {(i*G+g)*H: 1., domain.group(i, g, 0): -maximum}
                         and np.isneginf(lo[r]) and hi[r] == 0., 'original_group_support')
        prefix = [Fraction()]
        for value in sorted(bounds[i] for i in tasks):
            prefix.append(prefix[-1]+value)
        cuts, proofs = [], []
        objective_row = {c: float(v) for c, v in enumerate(objective) if v != 0.}
        for g, capacity in enumerate(snapshot.group_work_capacity):
            r = index[f'group_capacity[{g},0]']
            _require(rows[r] == {(i*G+g)*H: 1. for i in range(N)}
                     and np.isneginf(lo[r]) and hi[r] == capacity, 'original_group_capacity')
            number = max(m for m, value in enumerate(prefix) if value <= _fraction(capacity))
            if number == len(tasks):
                continue
            delta = min((prefix[m]-_fraction(capacity))/(m-number)
                        for m in range(number+1, len(tasks)+1))
            d = shadow*delta
            beta, gamma = _lower(l0-number*d), _lower(d)
            alpha = _lower(l1-_fraction(beta)-len(tasks)*_fraction(gamma))
            _require(np.isfinite([beta, gamma, alpha]).all() and gamma >= 0.
                     and _fraction(beta) <= l0-number*d and _fraction(gamma) <= d
                     and _fraction(beta)+len(tasks)*_fraction(gamma)+_fraction(alpha) <= l1,
                     'group_cost_downward_encoding')
            if gamma == 0.:
                continue
            row = objective_row.copy()
            row.update({domain.group(i, g, 0): -gamma for i in tasks})
            row[mode] = -alpha
            cuts.append(dict(group=g, row=row, row_lower=beta))
            proofs.append(dict(group=g, fitting_prefix_count=number,
                exact_work_deficit_per_excess_selector=[delta.numerator, delta.denominator],
                exact_cost_per_excess_selector=[d.numerator, d.denominator],
                encoded_lower=beta, encoded_selector_slope=gamma, encoded_mode_slope=alpha))
        return cuts, {**audit, 'verified': True, 'native_extra_rows': len(cuts), 'tasks': tasks,
            'exact_shadow_price': [shadow.numerator, shadow.denominator],
            'exact_primal_dual_equality': True, 'all_original_support_capacity_rows_verified': True,
            'group_proofs': proofs, 'all_original_integer_points_preserved': True}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, AttributeError) as error:
        return [], {**audit, 'reason': str(error)}
