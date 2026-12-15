"""Certified current-service candidates and logically necessary sparse cost bounds."""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds

from contracts.task_execution import (
    TASK_EXECUTION_SEMANTICS_VERSION,
    validate_task_execution_schedule,
)
from planning.certificates import PRIMAL_WITNESS_TOLERANCE, certify_witness
from planning.charging_reserve_cuts import (
    CURRENT_GROUP_COST_VERSION,
    CURRENT_MODE_OBJECTIVE_BOUND_VERSION,
    CURRENT_RESERVE_HULL_VERSION,
)

CERTIFIED_PRIMAL_DOMAIN_VERSION = 'certified-current-reassignment-sparse-cost-domain-v1'


def _f(value):
    return Fraction(float(value))


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _down(value):
    encoded = float(value)
    return float(np.nextafter(encoded, -np.inf)) if _f(encoded) > value else encoded


def _up(value):
    encoded = float(value)
    return float(np.nextafter(encoded, np.inf)) if _f(encoded) < value else encoded


def propose_current_projection_witness(
    *, snapshot, proposal, anchor, lb, ub, integrality, matrix, row_lower, row_upper,
    objective, task_domain, power_offsets, projection_offsets, base_power_kw,
    pv_available, wind_available, primary_offset_tolerance,
):
    """Reassign already complete CURRENT service; certify before bounding anything.

    Future positive service is never removed. Storage/SOC and all future
    coordinates stay unchanged. At most 64 deterministic assignment trials and
    eight original-model checks construct a feasible primal, not an optimum.
    No native solver or environment is called. Failure simply suppresses this
    optional bound and leaves the original optimizer authoritative.
    """
    audit = dict(version=CERTIFIED_PRIMAL_DOMAIN_VERSION, verified=False, trials=0,
                 checked_candidates=0, optimality_claimed=False)
    try:
        raw = np.asarray(anchor)
        lower, upper, cost = np.asarray(lb), np.asarray(ub), np.asarray(objective)
        domain = task_domain
        H, G, N = (snapshot.planning_horizon_steps, len(snapshot.group_work_capacity),
                   len(snapshot.tasks))
        _require(domain is not None and domain.snapshot is snapshot and raw.ndim == 1
                 and raw.dtype == np.float64 and domain.n_variables == raw.size
                 and lower.shape == upper.shape == cost.shape == raw.shape
                 and np.isfinite(raw).all() and np.isfinite(cost).all()
                 and 1 <= G <= 64 and H >= 1, 'original_candidate_domain')
        allocation = raw[:N*G*H].reshape(N, G, H)
        _require(np.all(allocation >= 0.) and np.all(allocation[:, :, 1:] == 0.),
                 'positive_future_or_negative_service')
        _require(all(math.fsum(allocation[i, :, 0]) == state.remaining_work
                     and state.remaining_work <= state.max_rate_work_per_step
                     for i, state in enumerate(domain.states)), 'incomplete_current_service')
        current_columns = [(i*G+g)*H for i in range(N) for g in range(G)]
        _require(np.all(lower[current_columns] == 0.), 'fixed_current_service')
        positive = [i for i, state in enumerate(domain.states) if state.remaining_work > 0.]
        parallel = [i for i in positive if domain.states[i].parallelizable]
        single = [i for i in positive if not domain.states[i].parallelizable]
        _require(len(parallel) <= 1 and len(single) <= 8 and positive
                 and all(i in domain.single for i in single), 'unsupported_complete_service_class')
        _require(len(proposal.compute_actions) == G
                 and np.isfinite(proposal.compute_actions).all()
                 and np.all(np.asarray(proposal.compute_actions) >= 0.)
                 and np.all(np.asarray(proposal.compute_actions) <= 1.)
                 and np.isfinite(proposal.storage_action) and abs(proposal.storage_action) <= 1.
                 and np.isfinite([base_power_kw, pv_available, wind_available]).all()
                 and pv_available >= 0. and wind_available >= 0.
                 and np.isfinite([snapshot.bess_charge_power_max_kw,
                                  snapshot.bess_discharge_power_max_kw]).all()
                 and snapshot.bess_charge_power_max_kw > 0.
                 and snapshot.bess_discharge_power_max_kw > 0.
                 and not isinstance(primary_offset_tolerance, (bool, np.bool_))
                 and np.isfinite(primary_offset_tolerance) and primary_offset_tolerance >= 0.,
                 'invalid_original_projection_inputs')
        required = {'pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc', 'mode'}
        _require(set(power_offsets) == required
                 and set(projection_offsets) == {'compute', 'storage'},
                 'original_projection_offsets')
        spans = []
        for key, offset in power_offsets.items():
            count = H+1 if key == 'soc' else H
            _require(type(offset) is int and offset >= N*G*H and offset+count <= raw.size,
                     'original_power_indices')
            spans.extend(range(offset, offset+count))
        deviation, storage_deviation = (projection_offsets[k] for k in ('compute', 'storage'))
        _require(type(deviation) is int and type(storage_deviation) is int
                 and min(deviation, storage_deviation) >= N*G*H, 'original_deviation_indices')
        spans.extend(range(deviation, deviation+G))
        spans.append(storage_deviation)
        _require(len(set(spans)) == len(spans) and max(spans) < raw.size, 'distinct_power_indices')
        expected = np.zeros(raw.size)
        expected[deviation:deviation+G], expected[storage_deviation] = 1/G, 1.
        _require(np.array_equal(cost, expected), 'original_projection_objective')
        base, base_certificate = certify_witness(
            raw, lower, upper, integrality, matrix, row_lower, row_upper)
        _require(base is not None and base_certificate['passed'], 'uncertified_original_anchor')
        _require(base.tobytes() == raw.tobytes(), 'anchor_must_already_be_canonical')
        capacities = [_f(c) for c in snapshot.group_work_capacity]
        _require(all(c > 0 for c in capacities), 'positive_capacities')
        targets = [_f(proposal.compute_actions[g])/_f(1/snapshot.group_work_capacity[g])
                   for g in range(G)]
        groups = []
        for i in single:
            support = np.flatnonzero(allocation[i, :, 0] > 0.)
            _require(support.size == 1, 'original_single_support')
            groups.append(int(support[0]))
        plans = {}

        def plan(selection):
            audit['trials'] += 1
            current = np.zeros((N, G))
            occupied = [Fraction() for _ in range(G)]
            for i, g in zip(single, selection, strict=True):
                work = domain.states[i].remaining_work
                if work > upper[(i*G+g)*H]:
                    return None
                current[i, g] = work
                occupied[g] += _f(work)
            if any(occupied[g] > capacities[g] for g in range(G)):
                return None
            if parallel:
                i = parallel[0]
                remaining = _f(domain.states[i].remaining_work)
                room, segments = [], []
                for g in range(G):
                    maximum = capacities[g]-occupied[g]
                    bound = upper[(i*G+g)*H]
                    maximum = min(maximum, _f(bound)) if np.isfinite(bound) else maximum
                    if maximum < 0:
                        return None
                    room.append(maximum)
                    good = max(min(targets[g]-occupied[g], maximum), Fraction())
                    slope = (1/G)/snapshot.group_work_capacity[g]
                    segments.extend([(-slope, g, good), (slope, g, maximum-good)])
                values = [Fraction() for _ in range(G)]
                for _, g, limit in sorted(segments):
                    amount = min(remaining, limit)
                    values[g] += amount
                    remaining -= amount
                if remaining > 0:
                    return None
                current[i] = [_down(q) for q in values]
                for g in sorted(range(G), key=lambda g: room[g]-_f(current[i, g]), reverse=True):
                    tail = domain.states[i].remaining_work-math.fsum(
                        current[i, j] for j in range(G) if j != g)
                    if tail <= 0. or _f(tail) > room[g]:
                        continue
                    previous, current[i, g] = current[i, g], tail
                    if math.fsum(current[i]) == domain.states[i].remaining_work:
                        break
                    current[i, g] = previous
                else:
                    return None
            total = current.sum(axis=0)
            score = float(np.mean(np.abs(total/np.asarray(snapshot.group_work_capacity)
                                         - np.asarray(proposal.compute_actions))))
            plans[tuple(selection)] = (score, current)
            return score

        score = plan(groups)
        _require(score is not None, 'initial_current_reassignment_failed')
        for position in range(len(single)):
            for g in range(G):
                if audit['trials'] >= 64:
                    break
                trial = list(groups)
                trial[position] = g
                value = plan(trial)
                if value is not None and value < score:
                    groups, score = trial, value
            if audit['trials'] >= 64:
                break
        for i in range(len(single)):
            for j in range(i+1, len(single)):
                if audit['trials'] >= 64:
                    break
                trial = list(groups)
                trial[i], trial[j] = trial[j], trial[i]
                value = plan(trial)
                if value is not None and value < score:
                    groups, score = trial, value
        baseline_cost = sum((_f(c)*_f(x) for c, x in zip(cost, base, strict=True) if c), Fraction())
        failures = []
        for selection, (_, current) in sorted(plans.items(), key=lambda item: (
                item[1][0], item[0]))[:8]:
            audit['checked_candidates'] += 1
            candidate = base.copy()
            for i in range(N):
                for g in range(G):
                    candidate[(i*G+g)*H] = current[i, g]
            for i in single:
                for g in range(G):
                    candidate[domain.group(i, g, 0)] = float(current[i, g] > 0.)
            p = power_offsets
            candidate[p['pidc']] = math.fsum([base_power_kw, *(
                snapshot.group_power_coeff_kw_per_work[g]*math.fsum(current[:, g])
                for g in range(G))])
            charge, discharge = candidate[p['charge']], candidate[p['discharge']]
            demand = math.fsum([candidate[p['pidc']], charge, -discharge])
            pv = min(pv_available, max(demand, 0.))
            wind = min(wind_available, max(demand-pv, 0.))
            candidate[p['pv']], candidate[p['wind']] = pv, wind
            candidate[p['pgrid']] = demand-pv-wind
            candidate[p['curtail']] = pv_available+wind_available-pv-wind
            for g in range(G):
                service = sum((_f(x) for x in current[:, g]), Fraction())
                candidate[deviation+g] = _up(abs(_f(1/snapshot.group_work_capacity[g])*service
                                                 - _f(proposal.compute_actions[g])))
            candidate[storage_deviation] = _up(abs(
                _f(1/snapshot.bess_discharge_power_max_kw)*_f(discharge)
                - _f(1/snapshot.bess_charge_power_max_kw)*_f(charge)
                - _f(proposal.storage_action)))
            if any(sum((_f(x) for x in current[:, g]), Fraction()) > capacities[g]
                   for g in range(G)):
                failures.append('exact_current_capacity')
                continue
            point, certificate = certify_witness(
                candidate, lower, upper, integrality, matrix, row_lower, row_upper)
            if point is None:
                failures.append(certificate['reason'])
                continue
            try:
                schedule = point[:N*G*H].reshape(N, G, H).transpose(2, 0, 1)
                trace = validate_task_execution_schedule(
                    domain.states, schedule, step=snapshot.step,
                    horizon_steps=H, n_groups=G, semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
                _require(all(trace[-1][i] == 0. for i in positive), 'actual_work_not_completed')
            except ValueError as error:
                failures.append(str(error))
                continue
            value = sum((_f(c)*_f(x) for c, x in zip(cost, point, strict=True) if c), Fraction())
            if value >= baseline_cost:
                failures.append('no_primal_improvement')
                continue
            bound = _up(value+_f(primary_offset_tolerance))
            return point, {**audit, 'verified': True, 'objective': float(value),
                'exact_objective': [value.numerator, value.denominator], 'objective_upper': bound,
                'offset_allowance': float(primary_offset_tolerance),
                'original_certificate': certificate,
                'baseline_objective': float(baseline_cost), 'single_task_groups': list(selection),
                'strict_task_execution_verified': True, 'exact_current_capacity_verified': True,
                'future_and_storage_soc_unchanged': True,
                'original_primal_sha256': hashlib.sha256(point.tobytes()).hexdigest()}
        return None, {**audit, 'reason': 'no_certified_current_reassignment',
                      'candidate_failures': failures}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, AttributeError) as error:
        return None, {**audit, 'reason': str(error)}


def derive_sparse_cost_domain(
    *, snapshot, task_domain, bounds, objective_upper, reserve_proof, mode_proof, offsets,
):
    """Necessary native integer bounds CONDITIONAL on an authoritative cost upper.

    The caller supplies either a fully certified primal upper (A), or B's
    ORIGINAL offset row upper. The full original domain remains the final
    certificate. This method asserts neither feasibility nor optimality.
    """
    original = Bounds(np.array(bounds.lb, copy=True), np.array(bounds.ub, copy=True))
    audit = dict(version=CERTIFIED_PRIMAL_DOMAIN_VERSION, enabled=False,
                 feasibility_claimed=False, optimality_claimed=False)
    try:
        _require(original.lb.ndim == 1 and original.ub.shape == original.lb.shape
                 and not np.isnan(original.lb).any() and not np.isnan(original.ub).any()
                 and not np.isposinf(original.lb).any() and not np.isneginf(original.ub).any()
                 and np.all(original.lb <= original.ub), 'valid_original_native_bounds')
        _require(not isinstance(objective_upper, (bool, np.bool_))
                 and np.isfinite(objective_upper), 'finite_objective_upper')
        _require(reserve_proof.get('verified') is True
                 and reserve_proof.get('version') == CURRENT_RESERVE_HULL_VERSION
                 and mode_proof.get('verified') is True
                 and mode_proof.get('version') == CURRENT_MODE_OBJECTIVE_BOUND_VERSION,
                 'unverified_original_cost_proof')
        l0, l1 = (Fraction(*mode_proof[k]) for k in
                  ('exact_noncharging_lower', 'exact_charging_lower'))
        upper = _f(objective_upper)
        _require(upper >= l0, 'upper_conflicts_with_original_lower')
        # Suppress uncertain OPTIONAL pruning near original certificate/IEEE
        # precision. This allowance weakens only derived bounds; the original
        # cost upper, model rows and witness tolerance remain unchanged.
        H, G, N = (snapshot.planning_horizon_steps, len(snapshot.group_work_capacity),
                   len(snapshot.tasks))
        tolerance, epsilon = _f(PRIMAL_WITNESS_TOLERANCE), _f(np.finfo(float).eps)
        caps = [_f(value) for value in snapshot.group_work_capacity]
        coefficients = snapshot.service_guard.reserve_power_coefficients_kw_per_work[0]
        profits = [_f(1/G)*_f(1/float(cap)) for cap in caps]
        work_scale = 1+sum(caps, Fraction())+sum(
            (_f(t.remaining_work) for t in snapshot.tasks), Fraction())
        work_guard = max(2, G)*(N+1)*tolerance
        work_guard += 4*max(H*G+1, N*G+3)*epsilon*work_scale
        power_density = max([_f(1/snapshot.bess_charge_power_max_kw), *(
            profit/_f(c) for profit, c in zip(profits, coefficients, strict=True) if c > 0.)])
        power_scale = (1+_f(snapshot.bess_charge_power_max_kw)
                       +abs(_f(reserve_proof['original_M']))
                       +Fraction(*reserve_proof['service_power_upper']))
        power_guard = (1+max(_f(c) for c in coefficients))*tolerance
        power_guard += 4*(N*G+3)*epsilon*power_scale
        objective_guard = (1+G*_f(1/G)+_f(1/snapshot.bess_charge_power_max_kw)
                           +_f(1/snapshot.bess_discharge_power_max_kw))*tolerance
        objective_guard += 4*(N*G+1)*epsilon*(G+1)
        guard = objective_guard+max(max(profits)*work_guard, power_density*power_guard)
        inference_upper = upper+guard
        audit['derived_only_uncertainty'] = [guard.numerator, guard.denominator]
        audit['original_cost_upper_unchanged'] = True
        if inference_upper >= l1:
            return original, [], {**audit, 'reason': 'charging_mode_not_excluded'}
        charge, mode = offsets['charge'], offsets['mode']
        _require(original.lb[charge] == 0. and original.lb[mode] == 0.
                 and original.ub[charge] >= 0. and original.ub[mode] >= 0., 'mode_domain')
        native = Bounds(original.lb.copy(), original.ub.copy())
        native.ub[charge], native.ub[mode] = 0., 0.
        if mode_proof.get('original_storage_raw', 1.) <= 0.:
            inverse = _f(mode_proof['original_discharge_inverse'])
            _require(inverse > 0, 'original_discharge_scale')
            discharge = offsets['discharge']
            bound = min(native.ub[discharge], _up((inference_upper-l0)/inverse))
            _require(bound >= native.lb[discharge], 'cost_bound_conflicts_with_discharge_lower')
            native.ub[discharge] = bound
        group = mode_proof.get('group_cost_proof', {})
        cuts, facts, pruned = [], [], []
        if group.get('verified') is True:
            _require(group.get('version') == CURRENT_GROUP_COST_VERSION
                     and group.get('exact_primal_dual_equality') is True
                     and task_domain.snapshot is snapshot
                     and task_domain.n_variables == original.lb.size, 'original_group_cost_proof')
            shadow = Fraction(*group['exact_shadow_price'])
            _require(shadow > 0., 'positive_shadow_price')
            work = {p['task']: Fraction(*p['current_work_upper'])
                    for p in reserve_proof['task_upper_proofs']}
            tasks = group['tasks']
            _require(tasks and len(set(tasks)) == len(tasks)
                     and all(i in task_domain.single and work[i] > 0 for i in tasks), 'group_tasks')
            prefix = [Fraction()]
            for value in sorted(work[i] for i in tasks):
                prefix.append(prefix[-1]+value)
            deficit = (inference_upper-l0)/shadow
            for i, maximum in work.items():
                minimum = _down(max(maximum-deficit, Fraction()))
                if minimum > 0.:
                    cuts.append(dict(kind='current_work_lower',
                        row={(i*G+g)*H: 1. for g in range(G)}, row_lower=minimum))
            for g, capacity in enumerate(snapshot.group_work_capacity):
                maximum = max(m for m, value in enumerate(prefix)
                              if l0+shadow*max(value-_f(capacity), Fraction()) <= inference_upper)
                if maximum == len(tasks):
                    continue
                selectors = [task_domain.group(i, g, 0) for i in tasks]
                _require(sum(original.lb[c] for c in selectors) <= maximum,
                         'cost_bound_conflicts_with_original_binary_lower')
                cuts.append(dict(kind='group_cardinality', row={c: 1. for c in selectors},
                                 row_upper=float(maximum)))
                facts.append(dict(group=g, task_indices=list(tasks), maximum_selected=maximum))
                if maximum == 0:
                    for i, selector in zip(tasks, selectors, strict=True):
                        column = (i*G+g)*H
                        _require(original.lb[column] == 0., 'original_service_lower')
                        native.ub[column], native.ub[selector] = 0., 0.
                        pruned.append(dict(task=i, group=g, allocation_column=column,
                                           selector_column=selector))
        return native, cuts, {**audit, 'enabled': True, 'objective_upper': float(objective_upper),
            'mode_zero_proved': True, 'charge_zero_proved': True,
            'group_cardinality_bounds': facts, 'pruned_current_groups': pruned,
            'native_extra_rows': len(cuts), 'original_bounds_unchanged': True,
            'all_original_integer_points_within_cost_upper_preserved': True}
    except (ValueError, KeyError, IndexError, TypeError, OverflowError,
            AttributeError, ZeroDivisionError) as error:
        return original, [], {**audit, 'reason': str(error)}
