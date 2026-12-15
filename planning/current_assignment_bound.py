"""Outward lower bounds for a certified conditional current-task relaxation."""
from __future__ import annotations

import hashlib
import itertools
import math
from fractions import Fraction

import numpy as np

from planning.charging_reserve_cuts import (
    CURRENT_GROUP_COST_VERSION,
    CURRENT_MODE_OBJECTIVE_BOUND_VERSION,
    CURRENT_RESERVE_HULL_VERSION,
)
from planning.primal_projection import CERTIFIED_PRIMAL_DOMAIN_VERSION

CURRENT_ASSIGNMENT_BOUND_VERSION = 'outward-exhaustive-current-assignment-supported-domain-v2'


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _down(value):
    encoded = float(value)
    return float(np.nextafter(encoded, -np.inf)) if Fraction(encoded) > value else encoded


def _up(value):
    encoded = float(value)
    return float(np.nextafter(encoded, np.inf)) if Fraction(encoded) < value else encoded


def outward_assignment_lower_bound(
    *, capacities, inverses, raw, weight, task_upper, task_lower, allowed_groups,
    parallel_budget, storage_lower, conditional_upper=None,
):
    """Enclose EVERY assignment's relaxed minimum from below; never solve a MILP.

    Inputs are exact rationals of original encoded rows or proved bounds. A
    selected single task can supply free current work between its lower/upper;
    all other tasks share only their current-work upper. Future and other
    physics are relaxed solely to obtain a lower bound.

    For a fixed distinct-group assignment, move free service toward the L1
    target, then fractionally allocate parallel work by decreasing benefit.
    Exact rational preprocessing encloses cost deltas down, demand/profits up.
    Each vector add/multiply/subtract rounds outward. Increasing a demand,
    profit, resource budget or fractional-greedy residual can only increase
    the relaxed benefit, so its enclosure is an upper bound. Subtracting it
    from an enclosed baseline gives a lower bound for every enumerated case.
    """
    audit = dict(version=CURRENT_ASSIGNMENT_BOUND_VERSION, verified=False,
                 feasibility_claimed=False, optimality_claimed=False)
    try:
        G, K = len(capacities), len(task_upper)
        _require(1 <= G <= 32 and 1 <= K <= 4 and len(inverses) == len(raw) == G
                 and len(task_lower) == len(allowed_groups) == K, 'assignment_shapes')
        exact = [*capacities, *inverses, *raw, weight, *task_upper, *task_lower,
                 parallel_budget, storage_lower]
        _require(all(isinstance(v, Fraction) for v in exact)
                 and min(capacities) > 0 and min(inverses) > 0 and weight > 0
                 and min(raw) >= 0 and max(raw) <= 1 and parallel_budget >= 0
                 and storage_lower >= 0 and all(0 < lo <= hi for lo, hi in
                    zip(task_lower, task_upper, strict=True)), 'exact_assignment_domain')
        _require(all(groups and len(set(groups)) == len(groups)
                     and all(type(g) is int and 0 <= g < G
                             and task_lower[i] <= capacities[g] for g in groups)
                     for i, groups in enumerate(allowed_groups)), 'eligible_assignment_groups')
        trial_count = math.prod(map(len, allowed_groups))
        _require(trial_count <= 4096, 'assignment_enumeration_limit')
        assignments = [v for v in itertools.product(*allowed_groups) if len(set(v)) == K]
        _require(assignments, 'no_complete_relaxed_assignment')
        selected = np.asarray(assignments, dtype=np.int64)
        targets = [min(r/iv, cap) for r, iv, cap in zip(raw, inverses, capacities, strict=True)]
        base = sum((weight*r for r in raw), Fraction())
        profits = np.array([_up(weight*iv) for iv in inverses])
        demand = np.tile(np.array([_up(t) for t in targets]), (len(assignments), 1))
        cost = np.full(len(assignments), _down(base))
        indices = np.arange(len(assignments))
        for i in range(K):
            delta, remaining = np.zeros(G), np.zeros(G)
            for g in allowed_groups[i]:
                service = max(min(task_upper[i], targets[g]), task_lower[i])
                delta[g] = _down(weight*abs(inverses[g]*service-raw[g])-weight*raw[g])
                remaining[g] = _up(max(targets[g]-service, Fraction()))
            chosen = selected[:, i]
            cost = np.nextafter(cost+delta[chosen], -np.inf)
            demand[indices, chosen] = remaining[chosen]
        cost = np.nextafter(cost+_down(storage_lower), -np.inf)
        budget = np.full(len(assignments), _up(parallel_budget))
        benefit = np.zeros(len(assignments))
        with np.errstate(over='ignore', invalid='ignore'):
            for g in sorted(range(G), key=lambda g: profits[g], reverse=True):
                take = np.minimum(budget, demand[:, g])
                gain = np.nextafter(profits[g]*take, np.inf)
                benefit = np.nextafter(benefit+gain, np.inf)
                budget = np.nextafter(budget-take, np.inf)
            lower = np.nextafter(cost-benefit, -np.inf)
        _require(np.isfinite(lower).all(), 'nonfinite_assignment_enclosure')
        _require(conditional_upper is None or isinstance(conditional_upper, Fraction),
                 'exact_conditional_assignment_upper')
        survivors = (selected if conditional_upper is None else
                     selected[lower <= _up(conditional_upper)])
        _require(len(survivors) > 0, 'no_surviving_optional_assignment')
        possible = [np.unique(survivors[:, i]).tolist() for i in range(K)]
        return float(np.min(lower)), {**audit, 'verified': True,
            'surviving_assignments': len(survivors), 'possible_groups_by_task': possible,
            'conditional_upper': None if conditional_upper is None else _up(conditional_upper),
            'cartesian_trials': trial_count, 'enumerated_assignments': len(assignments),
            'all_assignments_enclosed': True, 'rational_preprocessing': True,
            'outward_operations': True,
            'enclosure_sha256': hashlib.sha256(lower.tobytes()).hexdigest()}
    except (ValueError, IndexError, TypeError, OverflowError, ZeroDivisionError) as error:
        return None, {**audit, 'reason': str(error)}


def verified_current_assignment_lower_bound(
    *, snapshot, proposal, task_domain, objective, reserve_proof, mode_proof, sparse_proof,
):
    """Bind the relaxation to original row proofs and a certified cost domain.

    An unverified or unsupported domain simply omits this optional native row.
    The original primary MILP must still prove optimality; full original
    matrix/task/objective certificates remain authoritative.
    """
    audit = dict(version=CURRENT_ASSIGNMENT_BOUND_VERSION, verified=False,
                 feasibility_claimed=False, optimality_claimed=False)
    try:
        _require(reserve_proof.get('verified') is True
                 and reserve_proof.get('version') == CURRENT_RESERVE_HULL_VERSION
                 and mode_proof.get('verified') is True
                 and mode_proof.get('version') == CURRENT_MODE_OBJECTIVE_BOUND_VERSION
                 and sparse_proof.get('enabled') is True
                 and sparse_proof.get('version') == CERTIFIED_PRIMAL_DOMAIN_VERSION
                 and sparse_proof.get('mode_zero_proved') is True
                 and sparse_proof.get('charge_zero_proved') is True
                 and sparse_proof.get('original_cost_upper_unchanged') is True,
                 'unverified_original_conditional_domain')
        G, N = len(snapshot.group_work_capacity), len(snapshot.tasks)
        _require(task_domain is not None and task_domain.snapshot is snapshot
                 and task_domain.n_variables == len(objective), 'original_task_domain')
        group = mode_proof.get('group_cost_proof', {})
        _require(group.get('verified') is True
                 and group.get('version') == CURRENT_GROUP_COST_VERSION
                 and group.get('exact_primal_dual_equality') is True
                 and group.get('all_original_support_capacity_rows_verified') is True,
                 'unverified_original_single_support')
        weight = Fraction(float(1/G))
        active_cost = np.asarray(objective)[np.flatnonzero(objective)]
        _require(len(active_cost) == G+1 and np.all(active_cost[:G] == float(weight))
                 and active_cost[-1] == 1., 'original_L1_objective')
        raw_storage = proposal.storage_action
        _require(np.isfinite(raw_storage) and -1. <= raw_storage <= 0.
                 and raw_storage == mode_proof.get('original_storage_raw'),
                 'noncharging_storage_lower')
        work_records = reserve_proof['task_upper_proofs']
        work = {p['task']: Fraction(*p['current_work_upper']) for p in work_records}
        _require(len(work) == len(work_records) == N and set(work) == set(range(N))
                 and min(work.values()) >= 0, 'original_task_work_upper')
        tasks = group['tasks']
        _require(tasks == [i for i in task_domain.single if work[i] > 0]
                 and 1 <= len(tasks) <= 4, 'complete_positive_single_tasks')
        facts = sparse_proof['group_cardinality_bounds']
        maximum = {p['group']: p['maximum_selected'] for p in facts}
        _require(len(maximum) == len(facts) == G and set(maximum) == set(range(G))
                 and all(p['task_indices'] == tasks for p in facts)
                 and all(type(v) is int and v in (0, 1) for v in maximum.values()),
                 'verified_distinct_group_cardinality')
        l0 = Fraction(*mode_proof['exact_noncharging_lower'])
        shadow = Fraction(*group['exact_shadow_price'])
        guard = Fraction(*sparse_proof['derived_only_uncertainty'])
        upper = Fraction(float(sparse_proof['objective_upper']))
        _require(shadow > 0 and guard >= 0 and upper >= l0, 'original_work_deficit_dual')
        deficit = (upper+guard-l0)/shadow
        lower = [Fraction(_down(max(work[i]-deficit, Fraction()))) for i in tasks]
        _require(min(lower) > 0, 'positive_current_single_service_not_proved')
        caps = [Fraction(float(c)) for c in snapshot.group_work_capacity]
        allowed = [[g for g in range(G) if maximum[g] == 1 and lower[j] <= caps[g]]
                   for j in range(len(tasks))]
        value, proof = outward_assignment_lower_bound(
            capacities=caps, inverses=[Fraction(float(1/c)) for c in snapshot.group_work_capacity],
            raw=[Fraction(float(v)) for v in proposal.compute_actions], weight=weight,
            task_upper=[work[i] for i in tasks], task_lower=lower, allowed_groups=allowed,
            parallel_budget=sum((w for i, w in work.items() if i not in tasks), Fraction()),
            storage_lower=Fraction(float(abs(raw_storage))), conditional_upper=upper+guard)
        if value is None:
            return None, {**audit, 'reason': proof['reason']}
        # Only weaken the derived lower near original certificate/IEEE noise.
        # Original upper, tolerances, native options and objectives are unchanged.
        bound = _down(Fraction(value)-guard)
        _require(Fraction(bound) > l0 and bound <= float(upper), 'no_conservative_strengthening')
        pruned = [dict(task=tasks[j], group=g) for j, groups in enumerate(allowed)
                  for g in groups if g not in proof['possible_groups_by_task'][j]]
        return bound, {**proof, 'row_lower': bound, 'outward_relaxation_lower': value,
            'pruned_current_group_pairs': pruned, 'native_lower_row_enabled': False,
            'conditional_objective_upper': float(upper),
            'derived_only_uncertainty': [guard.numerator, guard.denominator],
            'original_cost_and_physics_unchanged': True,
            'all_better_original_integer_points_preserved': True}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return None, {**audit, 'reason': str(error)}
