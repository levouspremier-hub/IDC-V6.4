"""Original hard-row implications for mandatory large current single-group jobs."""
from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.optimize import Bounds

CURRENT_CAPACITY_DOMAIN_VERSION = 'verified-exhaustive-current-capacity-covers-v1'


@dataclass(frozen=True)
class CurrentCapacityFacts:
    """Process-local checked premises; never deserialize this as external evidence."""
    snapshot: Any
    task_domain: Any
    matrix: Any
    row_names: tuple
    row_lower: np.ndarray
    row_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    integrality: np.ndarray
    scoped_columns: np.ndarray
    checked_rows: tuple
    capacities: tuple
    work_lower: tuple
    work_upper: tuple
    large: tuple
    survivors: tuple
    uncertainty: Fraction
    margin: Fraction
    snapshot_sha256: str

    def matches(self, *, snapshot, task_domain, matrix, row_names, row_lower, row_upper,
                bounds, integrality, **unused):
        if (snapshot is not self.snapshot or task_domain is not self.task_domain
                or matrix is not self.matrix or tuple(row_names) != self.row_names
                or not np.array_equal(row_lower, self.row_lower)
                or not np.array_equal(row_upper, self.row_upper)
                or tuple(Fraction(float(c)) for c in snapshot.group_work_capacity)
                != self.capacities
                or hashlib.sha256(snapshot.model_dump_json().encode()).hexdigest()
                != self.snapshot_sha256
                or not np.array_equal(integrality, self.integrality)):
            return False
        columns = self.scoped_columns
        if (np.shape(bounds.lb) != self.lower.shape or np.shape(bounds.ub) != self.upper.shape
                or not np.all(bounds.lb[columns] >= self.lower[columns])
                or not np.all(bounds.ub[columns] <= self.upper[columns])):
            return False
        for r, indices, values in self.checked_rows:
            row = matrix.getrow(r)
            if row.indices.tobytes() != indices or row.data.tobytes() != values:
                return False
        return True


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified_current_capacity_domain(
    *, snapshot, task_domain, matrix, row_names, row_lower, row_upper, bounds,
    integrality, max_cartesian_trials=4096, fact_sink=None,
):
    """Return optional native bounds/covers; full original certificates stay required.

    Every selected job must have positive current service exceeding half the
    largest group capacity, including conservative certificate uncertainty.
    Therefore these jobs occupy distinct groups. Enumerate ALL eligible choices;
    their service plus all other work uppers must cover the original current
    floor. An assignment with an insufficient rational upper cannot occur in
    the original integer model. Unsupported task/group pairs and minimal group
    sets absent from every surviving choice give necessary bounds/covers.

    Only small integer selector rows are emitted, never an objective lower row.
    Future allocations and original arrays are not modified. An unsupported or
    empty optional proof leaves the caller's original domain unchanged.
    """
    original = Bounds(np.array(bounds.lb, copy=True), np.array(bounds.ub, copy=True))
    audit = dict(version=CURRENT_CAPACITY_DOMAIN_VERSION, verified=False, native_only=True,
                 feasibility_claimed=False, optimality_claimed=False, native_extra_rows=0)
    try:
        d = task_domain
        N, G, H = (len(snapshot.tasks), len(snapshot.group_work_capacity),
                   snapshot.planning_horizon_steps)
        lower, upper = original.lb, original.ub
        integer = np.asarray(integrality)
        lo, hi = np.asarray(row_lower), np.asarray(row_upper)
        _require(d is not None and d.snapshot is snapshot and 1 <= N <= 128
                 and 1 <= G <= 32 and 1 <= H <= 96 and lower.ndim == 1
                 and lower.shape == upper.shape == integer.shape
                 and d.n_variables == lower.size and matrix.shape == (len(row_names), lower.size)
                 and lo.shape == hi.shape == (len(row_names),), 'original_domain_shapes')
        _require(type(max_cartesian_trials) is int and 1 <= max_cartesian_trials <= 4096,
                 'bounded_assignment_enumeration')
        _require(all(v.dtype == np.float64 for v in (lower, upper, lo, hi, matrix.data))
                 and matrix.has_canonical_format and np.isfinite(matrix.data).all()
                 and not any(np.isnan(v).any() for v in (lower, upper, lo, hi))
                 and np.all(lower <= upper), 'original_numerical_domain')
        business = N*G*H+8*H+1
        _require(business+N <= lower.size and np.all(lower[:N*G*H] >= 0.)
                 and np.all(lower[business:business+N] >= 0.), 'nonnegative_original_work')
        index = {name: i for i, name in enumerate(row_names)}
        _require(len(index) == len(row_names), 'unique_original_row_names')
        checked = {}

        def a(i, g):
            return (i*G+g)*H

        def row(name, expected, row_lo=None, row_hi=None):
            r = index[name]
            actual = matrix.getrow(r)
            encoded = {int(c): float(v) for c, v in zip(actual.indices, actual.data, strict=True)
                       if v != 0.}
            _require(encoded == {c: v for c, v in expected.items() if v != 0.}, name)
            _require((row_lo is None or lo[r] == row_lo)
                     and (row_hi is None or hi[r] == row_hi), name+'_interval')
            checked[r] = (r, actual.indices.tobytes(), actual.data.tobytes())
            return r

        prefix = row('arrived_service_prefix_floor',
                     {a(i, g): 1. for i in range(N) for g in range(G)}, row_hi=np.inf)
        _require(np.isfinite(lo[prefix]) and lo[prefix] >= 0., 'finite_current_floor')
        # Unverified progress intervals may only establish that this optional
        # proof is unsupported. Every original row is still verified below
        # before any bound, cover or process-local fact can be emitted.
        required = []
        for i in range(N):
            r = index[f'known_service_progress_bounds[{i},0]']
            _require(np.isfinite(lo[r]) and lo[r] >= 0., 'finite_task_progress_floor')
            required.append(float(lo[r]))
        # Reuse the existing conservative inference on disposable buffers, rather
        # than trusting a caller-supplied proof dictionary or changing original rows.
        proof = d.strengthen_current_group_domain(
            lower.copy(), upper.copy(), lambda *unused: None,
            lambda i, g, k: (i*G+g)*H+k, total_lower=float(lo[prefix]), task_lower=required)
        caps = [Fraction(float(c)) for c in snapshot.group_work_capacity]
        _require(min(caps) > 0, 'positive_group_capacities')
        work_upper = [Fraction(*v) for v in proof['task_upper']]
        work_lower = [Fraction(*v) for v in proof['task_lower']]
        uncertainty = Fraction(*proof['derivation_uncertainty'])
        margin = (N+2*G+3)*uncertainty
        large = [i for i in d.single if work_lower[i] > max(caps)/2+margin]
        _require(2 <= len(large) <= 4, 'unsupported_large_current_task_count')
        for i, task in enumerate(snapshot.tasks):
            row(f'business_balance[{i}]', {business+i: 1., **{
                a(i, g)+k: 1. for g in range(G) for k in range(H)}},
                task.remaining_work, task.remaining_work)
            row(f'task_rate[{i},0]', {a(i, g): 1. for g in range(G)},
                -np.inf, task.max_rate_work_per_step)
            r = row(f'known_service_progress_bounds[{i},0]', {a(i, g): 1. for g in range(G)})
            _require(np.isfinite(lo[r]) and lo[r] >= 0., 'finite_task_progress_floor')
        for g, capacity in enumerate(snapshot.group_work_capacity):
            row(f'group_capacity[{g},0]', {a(i, g): 1. for i in range(N)}, -np.inf, capacity)
        # Every nonparallel task contributes a single-group current upper,
        # including jobs outside the mandatory-large subset.
        for i in d.single:
            row(f'task_single_group[{i},0]', {d.group(i, g, 0): 1. for g in range(G)},
                -np.inf, 1.)
            for g in range(G):
                selector = d.group(i, g, 0)
                _require(integer[selector] == 1 and 0. <= lower[selector]
                         <= upper[selector] <= 1., 'original_binary_selector')
                maximum = min(snapshot.tasks[i].remaining_work,
                              snapshot.tasks[i].max_rate_work_per_step,
                              snapshot.group_work_capacity[g])
                row(f'task_group_support[{i},{g},0]', {a(i, g): 1., selector: -maximum},
                    -np.inf, 0.)

        def allocation_upper(i, g):
            return (Fraction(float(upper[a(i, g)])) if np.isfinite(upper[a(i, g)])
                    else caps[g]+margin)

        other = sum((v for i, v in enumerate(work_upper) if i not in large), Fraction())
        needed = Fraction(float(lo[prefix]))-uncertainty
        allowed = [[g for g in range(G) if upper[d.group(i, g, 0)] > 0.
                    and allocation_upper(i, g)+margin >= work_lower[i]] for i in large]
        trials = math.prod(map(len, allowed))
        _require(0 < trials <= max_cartesian_trials, 'assignment_enumeration_limit')
        groups = sorted(set(itertools.chain.from_iterable(allowed)))
        _require(sum(math.comb(len(groups), k) for k in range(1, len(large)+1)) <= 4096,
                 'cover_enumeration_limit')
        survivors, excluded = [], 0
        for selection in itertools.product(*allowed):
            if len(set(selection)) != len(selection):
                continue
            maximum = other+sum((min(work_upper[i], caps[g]+margin,
                                     allocation_upper(i, g)+margin)
                                 for i, g in zip(large, selection, strict=True)), Fraction())
            if maximum < needed:
                excluded += 1
            else:
                survivors.append(selection)
        _require(survivors, 'empty_optional_assignment_proof')
        supported = [{v[j] for v in survivors} for j in range(len(large))]
        pruned = [dict(task=i, group=g) for j, i in enumerate(large)
                  for g in allowed[j] if g not in supported[j]]
        columns = [c for pair in pruned for c in (
            a(pair['task'], pair['group']), d.group(pair['task'], pair['group'], 0))]
        _require(np.all(lower[columns] == 0.), 'positive_original_pruned_lower')
        minimal = []
        survivor_groups = [set(v) for v in survivors]
        for count in range(1, len(large)+1):
            for subset in itertools.combinations(groups, count):
                selected = set(subset)
                if any(set(previous) <= selected for previous in minimal):
                    continue
                if all(not selected <= v for v in survivor_groups):
                    minimal.append(subset)
        native = Bounds(lower.copy(), upper.copy())
        native.ub[columns] = 0.
        cuts = [dict(row={d.group(i, g, 0): 1. for i in large for g in subset},
                     row_upper=float(len(subset)-1)) for subset in minimal]
        if fact_sink is not None:
            columns = np.array([*range(N*G*H), *range(business, business+N),
                *(d.group(i, g, 0) for i in d.single for g in range(G))], dtype=np.int64)
            saved = [v.copy() for v in (lo, hi, lower, upper, integer, columns)]
            for value in saved:
                value.setflags(write=False)
            fact_sink(CurrentCapacityFacts(snapshot, d, matrix, tuple(row_names),
                *saved, tuple(checked.values()), tuple(caps), tuple(work_lower), tuple(work_upper),
                tuple(large), tuple(survivors), uncertainty, margin,
                hashlib.sha256(snapshot.model_dump_json().encode()).hexdigest()))
        return native, cuts, {**audit, 'verified': True,
            'mandatory_large_tasks': large, 'cartesian_trials': trials,
            'excluded_assignments': excluded, 'surviving_assignments': len(survivors),
            'pruned_task_group_pairs': pruned, 'native_extra_rows': len(cuts),
            'original_complete_certificate_required': True, 'original_model_unchanged': True,
            'derived_only_uncertainty': [margin.numerator, margin.denominator]}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return original, [], {**audit, 'reason': str(error)}
