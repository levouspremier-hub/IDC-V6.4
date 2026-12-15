"""Certified two-step planning proposals and conditional current-cost exclusions."""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
from scipy.optimize import Bounds

from contracts.task_execution import validate_task_execution_schedule
from planning.certificates import PRIMAL_WITNESS_TOLERANCE, certify_witness
from planning.charging_reserve_cuts import _fractional_benefit_upper, _work_shadow_price
from planning.current_capacity_domain import CurrentCapacityFacts

COUPLED_PRIMAL_VERSION = 'certified-supported-two-step-coupled-primal-v2'
COUPLED_COST_DOMAIN_VERSION = 'all-assignment-two-mode-current-objective-domain-v3'


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _up(value):
    encoded = float(value)
    return float(np.nextafter(encoded, np.inf)) if F(encoded) < value else encoded


def _down(value):
    encoded = float(value)
    return float(np.nextafter(encoded, -np.inf)) if F(encoded) > value else encoded


def _context(values, facts):
    _require(isinstance(facts, CurrentCapacityFacts) and facts.matches(**values),
             'current_original_capacity_facts_required')
    s, d, p = values['snapshot'], values['task_domain'], values['proposal']
    N, G, H = len(s.tasks), d.G, d.H
    o = {key: N*G*H+j*H for j, key in enumerate(
        ('pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc'))}
    business = o['soc']+H+1
    o['mode'] = business+2*N
    deviation, storage = o['mode']+H, o['mode']+H+G
    aggregate = storage+2
    cost = np.asarray(values['objective'])
    expected = np.zeros(d.n_variables)
    expected[deviation:deviation+G], expected[storage] = 1/G, 1.
    tolerance = values['offset_tolerance']
    _require(np.array_equal(cost, expected) and cost.dtype == np.float64,
             'original_current_L1_objective')
    _require(type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance >= 0.,
             'finite_original_offset_allowance')
    raw = np.asarray(p.compute_actions)
    _require(raw.shape == (G,) and np.isfinite(raw).all() and np.all((raw >= 0) & (raw <= 1))
             and math.isfinite(p.storage_action) and -1. <= p.storage_action <= 0.,
             'supported_original_raw_action')
    index = {name: i for i, name in enumerate(values['row_names'])}
    A, lo, hi = values['matrix'], values['row_lower'], values['row_upper']

    def row(name, expected_row=None, lower=None, upper=None, columns=None):
        r = index[name]
        matrix_row = A.getrow(r)
        selected = None if columns is None else set(columns)
        encoded = {int(c): F(float(v)) for c, v in zip(
            matrix_row.indices, matrix_row.data, strict=True)
            if v and (selected is None or int(c) in selected)}
        if expected_row is not None:
            _require(encoded == {c: F(float(v)) for c, v in expected_row.items() if v}, name)
        _require((lower is None or lo[r] == lower) and (upper is None or hi[r] == upper),
                 name+'_interval')
        return r, encoded

    inverse = [F(float(1/c)) for c in s.group_work_capacity]
    weight = F(float(1/G))
    for g in range(G):
        columns = [(i*G+g)*H for i in range(N)]
        row(f'proj_ge[{g}]', {deviation+g: 1., **{c: -float(inverse[g]) for c in columns}},
            -p.compute_actions[g], np.inf)
        row(f'proj_le[{g}]', {deviation+g: 1., **{c: float(inverse[g]) for c in columns}},
            p.compute_actions[g], np.inf)
    q, qd = F(float(1/s.bess_charge_power_max_kw)), F(float(1/s.bess_discharge_power_max_kw))
    row('proj_ge_storage', {storage: 1., o['discharge']: -float(qd), o['charge']: float(q)},
        -p.storage_action, np.inf)
    row('proj_le_storage', {storage: 1., o['discharge']: float(qd), o['charge']: -float(q)},
        p.storage_action, np.inf)
    row('storage_excl_charge[0]', {o['charge']: 1., o['mode']: -s.bess_charge_power_max_kw},
        -np.inf, 0.)
    row('storage_excl_discharge[0]',
        {o['discharge']: 1., o['mode']: s.bess_discharge_power_max_kw},
        -np.inf, s.bess_discharge_power_max_kw)
    r, reserve = row('schedule_coupled_charging_reserve[0]', upper=None)
    coefficients = [F(float(v)) for v in
                    s.service_guard.reserve_power_coefficients_kw_per_work[0]]
    expected_reserve = {o['charge']: F(1), o['mode']: reserve[o['mode']],
        aggregate: max(coefficients), **{(i*G+g)*H: coefficients[g]
                                        for i in range(N) for g in range(G)}}
    _require(reserve == {c: v for c, v in expected_reserve.items() if v}
             and np.isneginf(lo[r]) and np.isfinite(hi[r]), 'original_current_reserve')
    bounds = values['bounds']
    _require(np.all(bounds.lb <= bounds.ub) and np.all(bounds.lb[
        [o['charge'], o['discharge'], aggregate]] >= 0.)
        and values['integrality'][o['mode']] == 1
        and 0 <= bounds.lb[o['mode']] <= bounds.ub[o['mode']] <= 1,
        'original_current_storage_domain')
    return SimpleNamespace(**values, facts=facts, N=N, G=G, H=H, offsets=o,
        business=business, deadline=business+N, deviation=deviation, storage=storage,
        aggregate=aggregate, backlog=aggregate+H, busy=aggregate+2*H+1,
        raw=tuple(F(float(v)) for v in raw), weight=weight, inverse=tuple(inverse),
        charge_inverse=q, discharge_inverse=qd, coefficients=tuple(coefficients),
        headroom=F(float(hi[r]))-reserve[o['mode']], row=row, select_row=row, index=index)


def _curves(c):
    """Independent saving duals deliberately allow double-counted helpful service."""
    f = c.facts
    budget = sum((u for i, u in enumerate(f.work_upper) if i not in f.large), F())
    demand = [min(raw/inverse, cap+f.margin) for raw, inverse, cap in
              zip(c.raw, c.inverse, f.capacities, strict=True)]
    baseline = sum((c.weight*r for r in c.raw), F())+F(abs(c.proposal.storage_action))
    modes = []
    for charging in (False, True):
        power = [v*c.charge_inverse if charging else F() for v in c.coefficients]
        profit = [max(c.weight*v-p, F()) for v, p in zip(c.inverse, power, strict=True)]
        items = [(F(1), p, q) for p, q in zip(profit, demand, strict=True)]
        benefit = _fractional_benefit_upper(items, budget)
        price = _work_shadow_price(items, budget, benefit)
        modes.append((baseline-(c.headroom*c.charge_inverse if charging else F())-benefit,
                      power, price, benefit))
    slope = max(c.weight*v for v in c.inverse)+max(c.coefficients)*c.charge_inverse
    guard = 10*f.margin*slope+F(PRIMAL_WITNESS_TOLERANCE)*(
        1+c.G*c.weight+c.charge_inverse+c.discharge_inverse
        +(c.N+c.G)*max(c.coefficients)*c.charge_inverse)
    records = []
    minima = {}
    for selection in f.survivors:
        bounds = []
        for mode, (base, power, _, _) in enumerate(modes):
            value = base
            for i, g in zip(f.large, selection, strict=True):
                low, high = f.work_lower[i], min(f.work_upper[i], f.capacities[g]+f.margin)
                if low > high:
                    value = None
                    break
                key = (mode, i, g)
                if key not in minima:
                    target = max(low, min(high, c.raw[g]/c.inverse[g]))

                    def term(work, inverse=c.inverse[g], raw=c.raw[g], power=power[g]):
                        return c.weight*abs(inverse*work-raw)+power*work

                    minima[key] = min(term(low), term(high), term(target))-c.weight*c.raw[g]
                value += minima[key]
            if value is None:
                bounds = []
                break
            bounds.append(value-guard)
        records.append((selection, min(bounds) if bounds else None))
    return records, guard, modes


def _check_point(c, point):
    _require(np.asarray(point).shape == (c.task_domain.n_variables,)
             and np.asarray(point).dtype == np.float64, 'original_primal_coordinates')
    canonical, certificate = certify_witness(point, c.bounds.lb, c.bounds.ub, c.integrality,
                                             c.matrix, c.row_lower, c.row_upper)
    _require(canonical is not None and certificate['passed'], 'uncertified_original_primal')
    trace = validate_task_execution_schedule(c.task_domain.states,
        point[:c.N*c.G*c.H].reshape(c.N, c.G, c.H).transpose(2, 0, 1),
        step=c.snapshot.step, horizon_steps=c.H, n_groups=c.G,
        semantics_version=c.snapshot.task_execution_semantics_version)
    return certificate, trace


def _future_geometry(c, anchor, pending, group):
    """Backward admissible SOC images for one proposed remaining known schedule."""
    s, o, H = c.snapshot, c.offsets, c.H
    known = np.zeros((H, c.G))
    known[1, group] = sum(pending.values())
    pidc = np.asarray(s.planning_forecast.base_idc_power)+known@np.asarray(
        s.group_power_coeff_kw_per_work)
    caps, increments = [], [None]*H
    for k in range(H):
        # Only these coefficients enter this optional future-image proposal.
        # Complete original rows still certify every returned full point.
        columns = [o['charge']+k, o['mode']+k, c.aggregate+k]
        if k == 1:
            columns.extend((i*c.G+group)*H+k for i in pending)
        name = f'schedule_coupled_charging_reserve[{k}]'
        r, row = (c.select_row(name, columns=columns) if hasattr(c, 'select_row')
                  else c.row(name))
        _require(row.get(o['charge']+k) == 1 and o['mode']+k in row,
                 'original_future_reserve_coordinates')
        resource = F(float(c.row_upper[r]))-row[o['mode']+k]
        resource -= row.get(c.aggregate+k, F())*F(float(anchor[c.aggregate+k]))
        resource -= sum((row.get((i*c.G+group)*H+k, F())*F(float(amount))
                         for i, amount in pending.items()), F()) if k == 1 else F()
        cap = min(float(c.bounds.ub[o['charge']+k]), s.bess_charge_power_max_kw,
                  max(float(resource), 0.))
        if c.bounds.ub[o['mode']+k] == 0.:
            cap = 0.
        if k:
            supply = s.access_limit_kw+s.planning_forecast.pv[k]+s.planning_forecast.wind[k]
            forced = max(pidc[k]-supply, 0.)
            maximum_d = min(s.bess_discharge_power_max_kw,
                            float(c.bounds.ub[o['discharge']+k]), max(pidc[k], 0.))
            if c.bounds.lb[o['mode']+k] == 1.:
                maximum_d = 0.
            _require(forced <= maximum_d, 'future_physical_supply_subset')
            charge = min(cap, max(supply-pidc[k], 0.))
            increments[k] = (-maximum_d*s.delta_t_hours/s.bess_discharge_efficiency,
                -forced*s.delta_t_hours/s.bess_discharge_efficiency if forced else
                charge*s.delta_t_hours*s.bess_charge_efficiency)
        caps.append(cap)
    reachable = [None]*(H+1)
    target = float(anchor[o['soc']+H])
    reachable[H] = (target, target)
    for k in range(H-1, 0, -1):
        following = reachable[k+1]
        delta = increments[k]
        low = max(float(c.bounds.lb[o['soc']+k]), following[0]-delta[1])
        high = min(float(c.bounds.ub[o['soc']+k]), following[1]-delta[0])
        _require(low <= high, 'future_SOC_subset_certificate_unavailable')
        reachable[k] = (low, high)
    return known, pidc, caps, increments, reachable


def propose_coupled_current_witness(*, facts, anchor, **values):
    audit = dict(version=COUPLED_PRIMAL_VERSION, verified=False, trials=0,
                 checked_candidates=0, optimality_claimed=False)
    try:
        c = _context(values, facts)
        _check_point(c, anchor)
        s, d, o = c.snapshot, c.task_domain, c.offsets
        positive = [i for i, state in enumerate(d.states) if state.remaining_work > 0.]
        others = [i for i in positive if i not in facts.large]
        _require(c.H >= 2 and len(others) <= 2 and all(i in d.single for i in positive)
                 and all(state.remaining_work <= state.max_rate_work_per_step
                         for state in d.states)
                 and all(s.tasks[i].deadline-s.step in (1, 2) for i in positive),
                 'unsupported_two_step_original_task_class')
        ranked, _, _ = _curves(c)
        ranked.sort(key=lambda v: (float(v[1]) if v[1] is not None else -np.inf, v[0]))
        baseline = sum((F(float(v))*F(float(x)) for v, x in
                        zip(c.objective, anchor, strict=True) if v), F())
        prefix = float(c.row_lower[c.index['arrived_service_prefix_floor']])
        for groups, _ in ranked[:4]:
            current_work = {i: d.states[i].remaining_work for i in others}
            limits = {}
            for i, g in zip(facts.large, groups, strict=True):
                low = max(float(facts.work_lower[i]), float(c.row_lower[c.index[
                    f'known_service_progress_bounds[{i},0]']]))
                high = min(d.states[i].remaining_work, s.group_work_capacity[g],
                           float(c.bounds.ub[(i*c.G+g)*c.H]))
                _require(low <= high, 'current_candidate_interval')
                current_work[i] = max(low, min(high, float(c.raw[g]/c.inverse[g])))
                limits[i] = high
            remaining = max(prefix-math.fsum(current_work.values()), 0.)
            for i, _group in sorted(zip(facts.large, groups, strict=True), key=lambda item:
                float(c.weight*c.inverse[item[1]]+c.charge_inverse*c.coefficients[item[1]])):
                amount = min(remaining, limits[i]-current_work[i])
                current_work[i] += amount
                remaining -= amount
            if remaining > 1e-12:
                continue
            pending = {i: d.states[i].remaining_work-current_work[i] for i in facts.large}
            future_work = math.fsum(pending.values())
            eligible = [g for g in range(c.G) if future_work <= s.group_work_capacity[g]
                        and all(amount <= c.bounds.ub[(i*c.G+g)*c.H+1]
                                for i, amount in pending.items())]
            if not eligible:
                continue
            future_group = min(eligible, key=lambda g:
                s.service_guard.reserve_power_coefficients_kw_per_work[1][g])
            known, future_pidc, caps, increments, reachable = _future_geometry(
                c, anchor, pending, future_group)
            plans = []
            available = [g for g in range(c.G) if g not in groups]
            for small_groups in itertools.product(available, repeat=len(others)):
                if audit['trials'] >= 4096:
                    break
                audit['trials'] += 1
                current = np.zeros((c.N, c.G))
                for i, g in zip((*facts.large, *others), (*groups, *small_groups), strict=True):
                    current[i, g] = current_work[i]
                used = current.sum(axis=0)
                if np.any(used > s.group_work_capacity):
                    continue
                power = float(np.dot(c.coefficients, used.astype(object)))
                cap = min(caps[0], float(c.headroom)-power-float(anchor[c.aggregate])*
                    max(s.service_guard.reserve_power_coefficients_kw_per_work[0]))
                pidc = math.fsum([s.planning_forecast.base_idc_power[0], *(
                    s.group_power_coeff_kw_per_work[g]*used[g] for g in range(c.G))])
                cap = min(cap, s.access_limit_kw+s.planning_forecast.pv[0]
                          +s.planning_forecast.wind[0]-pidc)
                if cap < 0.:
                    continue
                factor = s.delta_t_hours*s.bess_charge_efficiency
                low = max(s.soc_kwh+factor*float(c.bounds.lb[o['charge']]),
                          float(c.bounds.lb[o['soc']+1]), reachable[1][0])
                high = min(s.soc_kwh+factor*cap,
                           float(c.bounds.ub[o['soc']+1]), reachable[1][1])
                if low > high:
                    continue
                energy1 = min(max(s.soc_kwh-factor*s.bess_charge_power_max_kw*
                                  c.proposal.storage_action, low), high)
                score = float(np.mean(np.abs(used/np.asarray(s.group_work_capacity)
                                            -np.asarray(c.proposal.compute_actions))))
                score += abs(-(energy1-s.soc_kwh)/factor/s.bess_charge_power_max_kw
                             -c.proposal.storage_action)
                plans.append((score, small_groups, current, energy1))
            for _, _, current, energy1 in sorted(plans, key=lambda v: (v[0], v[1]))[:8]:
                if audit['checked_candidates'] >= 8:
                    break
                audit['checked_candidates'] += 1
                point = np.array(anchor, copy=True)
                allocation = point[:c.N*c.G*c.H].reshape(c.N, c.G, c.H)
                allocation[:] = 0.
                allocation[:, :, 0] = current
                for i, amount in pending.items():
                    allocation[i, future_group, 1] = amount
                energies = [s.soc_kwh, energy1]
                for k in range(1, c.H):
                    low = max(reachable[k+1][0], energies[-1]+increments[k][0])
                    high = min(reachable[k+1][1], energies[-1]+increments[k][1])
                    if low > high:
                        break
                    energies.append(min(max(energies[-1], low), high))
                if len(energies) != c.H+1:
                    continue
                changes = np.diff(energies)
                charge = np.maximum(changes, 0.)/(s.delta_t_hours*s.bess_charge_efficiency)
                discharge = np.maximum(-changes, 0.)*s.bess_discharge_efficiency/s.delta_t_hours
                point[o['soc']:o['soc']+c.H+1] = energies
                point[o['charge']:o['charge']+c.H] = charge
                point[o['discharge']:o['discharge']+c.H] = discharge
                point[o['mode']:o['mode']+c.H] = np.maximum(
                    charge > 0., c.bounds.lb[o['mode']:o['mode']+c.H])
                work = allocation.sum(axis=0)
                pidc = np.asarray(s.planning_forecast.base_idc_power)+np.asarray(
                    s.group_power_coeff_kw_per_work)@work
                demand = pidc+charge-discharge
                pv = np.minimum(s.planning_forecast.pv, np.maximum(demand, 0.))
                wind = np.minimum(s.planning_forecast.wind, np.maximum(demand-pv, 0.))
                for key, value in (('pidc', pidc), ('pgrid', demand-pv-wind), ('pv', pv),
                    ('wind', wind), ('curtail', np.asarray(s.planning_forecast.pv)
                     +np.asarray(s.planning_forecast.wind)-pv-wind)):
                    point[o[key]:o[key]+c.H] = value
                d.fill_witness(point)
                for i, task in enumerate(s.tasks):
                    point[c.business+i] = task.remaining_work-math.fsum(allocation[i].ravel())
                    due = max(0, min(c.H, task.deadline-s.step))
                    point[c.deadline+i] = max(task.remaining_work-math.fsum(
                        allocation[i, :, :due].ravel()), 0.)
                for g in range(c.G):
                    point[c.deviation+g] = _up(abs(c.inverse[g]*sum(
                        (F(float(v)) for v in current[:, g]), F())-c.raw[g]))
                point[c.storage] = _up(abs(c.discharge_inverse*F(float(discharge[0]))
                    -c.charge_inverse*F(float(charge[0]))-F(c.proposal.storage_action)))
                try:
                    certificate, trace = _check_point(c, point)
                    _require(all(trace[-1][i] == 0. for i in positive), 'all_known_work_conserved')
                except ValueError:
                    continue
                value = sum((F(float(v))*F(float(x)) for v, x in
                             zip(c.objective, point, strict=True) if v), F())
                if value < baseline:
                    return point, {**audit, 'verified': True, 'objective': float(value),
                        'objective_upper': _up(value+F(c.offset_tolerance)),
                        'original_certificate': certificate, 'strict_task_execution_verified': True,
                        'actual_initial_soc_preserved': bool(energies[0] == s.soc_kwh),
                        'future_service_replanned_without_work_loss': True}
        return None, {**audit, 'reason': 'no_certified_coupled_current_improvement'}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def derive_coupled_current_cost_domain(*, facts, primal, **values):
    original = Bounds(np.array(values['bounds'].lb, copy=True),
                      np.array(values['bounds'].ub, copy=True))
    audit = dict(version=COUPLED_COST_DOMAIN_VERSION, verified=False,
                 optimality_claimed=False, native_lower_row_enabled=False)
    try:
        c = _context(values, facts)
        _check_point(c, primal)
        value = sum((F(float(v))*F(float(x)) for v, x in
                     zip(c.objective, primal, strict=True) if v), F())
        upper = _up(value+F(c.offset_tolerance))
        records, guard, _ = _curves(c)
        survivors = [v for v, lower in records if lower is None or lower <= F(upper)]
        _require(survivors, 'empty_optional_cost_assignment_domain')
        possible = [sorted({v[j] for v in survivors}) for j in range(len(facts.large))]
        native = Bounds(original.lb.copy(), original.ub.copy())
        pruned = []
        for j, i in enumerate(facts.large):
            for g in range(c.G):
                if g in possible[j]:
                    continue
                columns = [(i*c.G+g)*c.H, c.task_domain.group(i, g, 0)]
                _require(np.all(native.lb[columns] == 0.), 'positive_original_cost_pruned_lower')
                native.ub[columns] = 0.
                pruned.append(dict(task=i, group=g))
        objective_row = {i: float(v) for i, v in enumerate(c.objective) if v}
        cuts = [dict(row=objective_row, row_upper=upper)]
        lower_proof = dict(global_lower_omitted_reason='unknown_assignment_lower')
        if records and all(isinstance(lower, F) for _, lower in records):
            # Every original supported assignment is represented, including all
            # assignments later excluded by the certified sublevel. Each exact
            # guarded record bounds both storage modes. Their minimum is a
            # global original current-cost lower; native still proves its own gap.
            minimum = max(min(lower for _, lower in records), F())
            lower = _down(minimum)
            _require(math.isfinite(lower) and lower <= upper,
                     'global_lower_exceeds_certified_primal')
            cuts.append(dict(row=dict(objective_row), row_lower=lower, row_upper=np.inf))
            lower_proof = dict(native_lower_row_enabled=True, objective_lower=lower,
                exact_objective_lower=[minimum.numerator, minimum.denominator],
                bounded_assignment_count=len(records), all_assignments_and_both_modes_bounded=True,
                lower_source='minimum_of_all_source_bound_guarded_two_mode_duals')
        return native, cuts, {**audit, **lower_proof, 'verified': True, 'objective_upper': upper,
            'upper_source': 'complete_original_primal_certificate',
            'both_charge_modes_bounded': True, 'mandatory_large_tasks': list(facts.large),
            'surviving_assignments': len(survivors), 'possible_groups_by_task': possible,
            'pruned_task_group_pairs': pruned,
            'derived_only_cost_uncertainty': [guard.numerator, guard.denominator],
            'encoded_original_charge_inverse_used': True,
            'all_better_original_integer_points_preserved': True}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        return original, [], {**audit, 'reason': str(error)}
