"""Outward current-cost bounds allowing mandatory tasks to share one group."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType
from typing import Any

import numpy as np

from contracts.task_execution import snapshot_execution_states
from planning.certificates import PRIMAL_WITNESS_TOLERANCE
from planning.task_domain import TaskExecutionDomain

MANDATORY_CURRENT_RELAXATION_VERSION = 'source-bound-single-rank-current-floor-dual-v8'
MAX_CURRENT_ASSIGNMENTS = 8192
_RELAXATION_SEAL = object()


def _array_digest(*values):
    digest = hashlib.sha256()
    for value in values:
        array = np.asarray(value)
        digest.update(array.dtype.str.encode())
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _source_digest(values):
    s, d, m, b = (values[k] for k in ('snapshot', 'task_domain', 'matrix', 'bounds'))
    geometry = (d.offset, d.n_variables, d.G, d.H, d.single, d.continuous,
                d.group_index, d.active_index, d.finished_offset, d.begun_offset,
                tuple(state.model_dump_json() for state in d.states))
    digest = hashlib.sha256(s.model_dump_json().encode()+repr(geometry).encode())
    digest.update(values['proposal'].model_dump_json().encode())
    digest.update(repr(tuple(values['row_names'])).encode())
    digest.update(repr(m.shape).encode())
    digest.update(_array_digest(m.data, m.indices, m.indptr, values['row_lower'],
        values['row_upper'], b.lb, b.ub, values['integrality'], values['objective']).encode())
    return digest.hexdigest()


def _relaxation_digest(tables, proof_json):
    digest = hashlib.sha256(proof_json.encode())
    for table in tables:
        for name, value in sorted(table.items()):
            digest.update(name.encode())
            digest.update((_array_digest(value) if isinstance(value, np.ndarray)
                           else repr(value)).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class CheckedCurrentRelaxation:
    """Process-local checked geometry; a serialized audit is never this proof."""
    source_sha256: str
    tables: tuple[Any, ...]
    proof_json: str
    content_sha256: str
    priced: bool
    _seal: object

    def unpack(self, values: dict[str, Any], *, priced: bool
               ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        _require(self._seal is _RELAXATION_SEAL and type(priced) is bool
                 and priced == self.priced and _source_digest(values) == self.source_sha256
                 and _relaxation_digest(self.tables, self.proof_json) == self.content_sha256,
                 'stale_or_unsealed_checked_relaxation')
        return self.tables, json.loads(self.proof_json)


def _checked_relaxation(values, tables, proof, *, priced):
    frozen_values = []
    for table in tables:
        owned = {}
        for name, value in table.items():
            if isinstance(value, np.ndarray):
                value = value.copy()
                value.setflags(write=False)
            owned[name] = value
        frozen_values.append(MappingProxyType(owned))
    frozen = tuple(frozen_values)
    payload = json.dumps(proof, sort_keys=True, allow_nan=False)
    return CheckedCurrentRelaxation(_source_digest(values), frozen, payload,
        _relaxation_digest(frozen, payload), priced, _RELAXATION_SEAL)



def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _down(value):
    encoded = float(value)
    return float(np.nextafter(encoded, -np.inf)) if F(encoded) > value else encoded


def _up(value):
    encoded = float(value)
    return float(np.nextafter(encoded, np.inf)) if F(encoded) < value else encoded


def outward_mandatory_current_relaxation(
    *, inverses, raw, weight, mandatory_work, optional_count, penalties, storage_constant,
    optional_work_upper=None,
    work_price=F(), current_work_floor=F(),
):
    """Enclose every mandatory assignment, including coassigned tasks.

    Mandatory tasks place their fixed positive current work in one group each.
    Every other task may freely fill one group, without a work/rate/future cap.
    Its largest possible saving is the positive slope times residual L1 demand.
    At most K distinct groups can benefit from K such jobs. The K largest
    savings therefore upper-bound their combined improvement, even with shared
    groups. If one optional job selects g, only K-1 others remain to help other
    groups; its own saving is at most saving[g], including a zero-service bit.

    With a finite uniform per-job work upper W, group g contributes up to K
    successive marginal savings, each for at most W work. Taking the K largest
    marginals across all groups still allows every optional coassignment.
    For a forced selected group, reserve its first marginal and let the other
    K-1 jobs choose any remaining marginal, including later ones in that group.

    A nonnegative price for an original total-current-work lower bound L uses
    f >= price*L + min(f-price*current_work). Finite optional work is required
    for a positive price; beneficial service AFTER the L1 kink is retained too.

    Rational subset tables avoid repeated exact arithmetic over the Cartesian
    product. Each floating sum/subtraction rounds in the conservative direction.
    These are mathematical lower bounds, not primal or optimality certificates.
    """
    G, M = len(raw), len(mandatory_work)
    _require(1 <= G <= 32 and len(inverses) == len(penalties) == G
             and 1 <= M <= 3 and G**M <= MAX_CURRENT_ASSIGNMENTS and type(optional_count) is int
             and 1 <= optional_count <= 4, 'bounded_relaxation_shapes')
    exact = [*inverses, *raw, *mandatory_work, *penalties, weight, storage_constant]
    _require(all(isinstance(v, F) for v in exact) and min(inverses) > 0.
             and min(mandatory_work) > 0. and weight > 0.
             and min(raw) >= 0. and max(raw) <= 1. and min(penalties) >= 0.,
             'exact_supported_relaxation_inputs')
    _require(optional_work_upper is None or (
        isinstance(optional_work_upper, F) and optional_work_upper > 0.),
        'exact_positive_optional_work_upper')
    _require(isinstance(work_price, F) and work_price >= 0.
             and isinstance(current_work_floor, F) and current_work_floor >= 0.
             and (not work_price or optional_work_upper is not None),
             'exact_nonnegative_bounded_work_price')
    segments = 1 if optional_work_upper is None else optional_count
    assignments = tuple(itertools.product(range(G), repeat=M))
    count = len(assignments)
    baseline = np.empty((G, 2**M))
    benefit = np.empty((G, 2**M, segments))
    subset_work = [sum((mandatory_work[j] for j in range(M) if mask & (1 << j)), F())
                   for mask in range(2**M)]
    intervals = ([] if optional_work_upper is None else
                 [(j*optional_work_upper, (j+1)*optional_work_upper) for j in range(segments)])
    for g in range(G):
        before = max(work_price+weight*inverses[g]-penalties[g], F())
        after = max(work_price-weight*inverses[g]-penalties[g], F())
        target_work = raw[g]/inverses[g]
        for mask, work in enumerate(subset_work):
            baseline[g, mask] = _down(weight*abs(inverses[g]*work-raw[g])
                                     +(penalties[g]-work_price)*work)
            target = max(target_work-work, F())
            for j in range(segments):
                if optional_work_upper is None:
                    benefit[g, mask, j] = _up(before*target)
                else:
                    start, end = intervals[j]
                    first = min(end, target)-min(start, target)
                    last = max(end-target, F())-max(start-target, F())
                    benefit[g, mask, j] = _up(before*first+after*last)
    selected = np.asarray(assignments, dtype=np.int64)
    masks = np.zeros((count, G), dtype=np.int64)
    for j in range(M):
        masks[np.arange(count), selected[:, j]] |= 1 << j
    costs = np.full(count, _down(storage_constant+work_price*current_work_floor))
    helpful = np.empty((count, G*segments))
    for g in range(G):
        costs = np.nextafter(costs+baseline[g, masks[:, g]], -np.inf)
        helpful[:, g*segments:(g+1)*segments] = benefit[g, masks[:, g], :]

    # Removing one marginal needs only the original top K to recover top K-1.
    # Reuse their order, preserving each outward-rounded addition exactly.
    # Only the largest K values are consumed. Equal cutoff values are
    # interchangeable even when reserving a particular first marginal: after
    # excluding it, the remaining descending values and outward sums coincide.
    width = min(optional_count, helpful.shape[1])
    top = np.argpartition(helpful, helpful.shape[1]-width, axis=1)[:, -width:]
    top_values = np.take_along_axis(helpful, top, axis=1)
    order = np.argsort(top_values, axis=1)[:, ::-1]
    best_indices = np.take_along_axis(top, order, axis=1)
    best = np.take_along_axis(top_values, order, axis=1)
    saving = np.zeros(count)
    for j in range(best.shape[1]):
        saving = np.nextafter(saving+best[:, j], np.inf)
    lower = np.nextafter(costs-saving, -np.inf)
    # Each (assignment, forced group) retains the same descending top-K
    # additions. Broadcast groups together instead of copying wide masked
    # columns separately for every group; only selected entries are rounded.
    saving = np.zeros((count, G))
    taken = np.zeros((count, G), dtype=np.int64)
    first = np.arange(G)*segments
    limit = min(optional_count-1, helpful.shape[1]-1)
    added = np.empty_like(saving)
    for j in range(best.shape[1]):
        take = (best_indices[:, j, None] != first[None, :]) & (taken < limit)
        np.add(saving, best[:, j, None], out=added, where=take)
        np.nextafter(added, np.inf, out=saving, where=take)
        taken += take
    saving = np.nextafter(helpful[:, ::segments]+saving, np.inf)
    forced = np.nextafter(costs[:, None]-saving, -np.inf)
    _require(np.isfinite(lower).all() and np.isfinite(forced).all(),
             'nonfinite_relaxation_enclosure')
    return dict(verified=True, assignments=assignments, lower=lower, forced_lower=forced,
                penalties=tuple(penalties), storage_constant=storage_constant,
                rational_subset_preprocessing=True, outward_operations=True)


def _storage_relaxation_parameters(raw_action, charging, rho, q, resource):
    """Exact lower storage cost for each original mutually exclusive mode.

    For a negative raw action, charge <= resource - rho * work gives
    |action - raw| >= -raw - q * resource + q * rho * work.
    For a positive raw action, charging has cost raw + q * charge >= raw;
    noncharging can match the desired discharge, so its lower is zero.
    """
    if raw_action > 0.:
        return [F() for _ in rho], raw_action if charging else F()
    return ([F(v)*q if charging else F() for v in rho],
            -raw_action-(resource*q if charging else F()))


def verified_mandatory_current_relaxation(
    *, snapshot, proposal, task_domain, matrix, row_names, row_lower, row_upper,
    bounds, integrality, objective,
    price_original_current_floor=False,
    fact_sink=None,
):
    """Bind both relaxed storage modes to actual original rows and selectors.

    No native bounds or rows are applied here. The returned tables still need a
    fresh complete strict primal and a separately proved conditional use before
    any domain can be narrowed. Unsupported input returns no optional proof.
    """
    audit = dict(version=MANDATORY_CURRENT_RELAXATION_VERSION, verified=False,
                 feasibility_claimed=False, optimality_claimed=False,
                 native_lower_row_enabled=False, native_domain_applied=False)
    try:
        s, d, p = snapshot, task_domain, proposal
        N, G, H = len(s.tasks), len(s.group_work_capacity), s.planning_horizon_steps
        _require(isinstance(d, TaskExecutionDomain) and d.snapshot is s
                 and 1 <= N <= 128 and 1 <= G <= 32 and 1 <= H <= 96
                 and (d.G, d.H) == (G, H) and d.states == snapshot_execution_states(s),
                 'original_task_domain')
        lb, ub = np.asarray(bounds.lb), np.asarray(bounds.ub)
        lo, hi, integer = np.asarray(row_lower), np.asarray(row_upper), np.asarray(integrality)
        cost = np.asarray(objective)
        _require(lb.shape == ub.shape == integer.shape == cost.shape == (d.n_variables,)
                 and matrix.shape == (len(row_names), d.n_variables)
                 and lo.shape == hi.shape == (len(row_names),)
                 and all(v.dtype == np.float64 for v in (lb, ub, lo, hi, matrix.data, cost))
                 and matrix.has_canonical_format and np.isfinite(matrix.data).all()
                 and np.isfinite(cost).all() and np.all(lb <= ub) and np.all(lo <= hi)
                 and not any(np.isnan(v).any() for v in (lb, ub, lo, hi))
                 and np.all(lb[:N*G*H] >= 0.), 'original_numeric_domain')
        o = {name: N*G*H+j*H for j, name in enumerate(
            ('pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc'))}
        business = o['soc']+H+1
        o['mode'] = business+2*N
        deviation, storage = o['mode']+H, o['mode']+H+G
        aggregate = storage+2
        _require(np.all(lb[business:business+N] >= 0.),
                 'original_nonnegative_unfinished_business')
        expected = np.zeros(d.n_variables)
        expected[deviation:deviation+G], expected[storage] = 1/G, 1.
        _require(aggregate+H <= d.offset and np.array_equal(cost, expected),
                 'original_current_L1_objective')
        capacities = [float(v) for v in s.group_work_capacity]
        _require(all(math.isfinite(v) and v > 0. for v in capacities)
                 and np.isfinite(p.compute_actions).all() and len(p.compute_actions) == G
                 and all(0. <= v <= 1. for v in p.compute_actions)
                 and math.isfinite(p.storage_action) and -1. <= p.storage_action <= 1.
                 and math.isfinite(s.bess_charge_power_max_kw) and s.bess_charge_power_max_kw > 0.
                 and math.isfinite(s.bess_discharge_power_max_kw)
                 and s.bess_discharge_power_max_kw > 0., 'supported_original_action_scales')
        inverse = [F(float(1/v)) for v in capacities]
        q, qd = F(float(1/s.bess_charge_power_max_kw)), F(float(1/s.bess_discharge_power_max_kw))
        weight, raw = F(float(1/G)), [F(float(v)) for v in p.compute_actions]
        _require(np.all(lb[[o['charge'], o['discharge'], aggregate]] >= 0.)
                 and integer[o['mode']] == 1
                 and 0. <= lb[o['mode']] <= ub[o['mode']] <= 1.,
                 'original_nonnegative_storage_and_binary_mode')
        index = {name: r for r, name in enumerate(row_names)}
        _require(len(index) == len(row_names), 'unique_original_row_names')
        checked = set()

        def a(i, g, k=0):
            return (i*G+g)*H+k

        def row(name, expected_row, lower, upper):
            r = index[name]
            actual = matrix.getrow(r)
            encoded = {int(c): float(v) for c, v in zip(actual.indices, actual.data, strict=True)
                       if v}
            _require(encoded == {c: v for c, v in expected_row.items() if v}
                     and lo[r] == lower and hi[r] == upper, name)
            checked.add(r)

        mandatory: list[int] = []
        optional: list[int] = []
        background: list[int] = []
        for i, task in enumerate(s.tasks):
            # Canonical original allocation coordinates form one contiguous
            # task block. Check every nonzero coefficient and both RHS values,
            # including completed jobs, without Python dictionaries per entry.
            name = f'business_balance[{i}]'
            r = index[name]
            actual = matrix.getrow(r)
            nonzero = actual.data != 0.
            business_columns = np.r_[np.arange(i*G*H, (i+1)*G*H), business+i]
            _require(np.array_equal(actual.indices[nonzero], business_columns)
                     and np.all(actual.data[nonzero] == 1.)
                     and lo[r] == hi[r] == task.remaining_work, name)
            checked.add(r)
            if task.remaining_work == 0.:
                continue
            if i not in d.single:
                _require(d.states[i].parallelizable and d.states[i].interruptible,
                         'unsupported_positive_background_class')
                background.append(i)
                continue
            row(f'task_single_group[{i},0]', {d.group(i, g, 0): 1. for g in range(G)},
                -np.inf, 1.)
            for g in range(G):
                selector = d.group(i, g, 0)
                _require(integer[selector] == 1 and 0. <= lb[selector] <= ub[selector] <= 1.,
                         'original_current_binary_selector')
                row(f'task_group_support[{i},{g},0]', {a(i, g): 1., selector: -min(
                    task.remaining_work, task.max_rate_work_per_step, capacities[g])}, -np.inf, 0.)
            r = index[f'known_service_progress_bounds[{i},0]']
            full = lo[r] == hi[r] == task.remaining_work
            row(f'known_service_progress_bounds[{i},0]', {a(i, g): 1. for g in range(G)},
                task.remaining_work if full else lo[r], task.remaining_work if full else hi[r])
            (mandatory if full else optional).append(i)
        background_work = sum((F(s.tasks[i].remaining_work) for i in background), F())
        _require(background_work <= F(PRIMAL_WITNESS_TOLERANCE),
                 'unsupported_large_parallel_background')
        background_benefit = weight*max(inverse)*background_work
        _require(1 <= len(mandatory) <= 3 and 1 <= len(optional) <= 4
                 and G**len(mandatory) <= MAX_CURRENT_ASSIGNMENTS,
                 'bounded_positive_task_partition')
        for g in range(G):
            columns = [a(i, g) for i in range(N)]
            row(f'proj_ge[{g}]', {deviation+g: 1., **{c: -float(inverse[g]) for c in columns}},
                -p.compute_actions[g], np.inf)
            row(f'proj_le[{g}]', {deviation+g: 1., **{c: float(inverse[g]) for c in columns}},
                p.compute_actions[g], np.inf)
        row('proj_ge_storage', {storage: 1., o['discharge']: -float(qd), o['charge']: float(q)},
            -p.storage_action, np.inf)
        row('proj_le_storage', {storage: 1., o['discharge']: float(qd), o['charge']: -float(q)},
            p.storage_action, np.inf)
        row('storage_excl_charge[0]', {o['charge']: 1., o['mode']: -s.bess_charge_power_max_kw},
            -np.inf, 0.)
        row('storage_excl_discharge[0]',
            {o['discharge']: 1., o['mode']: s.bess_discharge_power_max_kw},
            -np.inf, s.bess_discharge_power_max_kw)
        r = index['schedule_coupled_charging_reserve[0]']
        reserve = matrix.getrow(r)
        encoded = {int(c): float(v) for c, v in zip(
            reserve.indices, reserve.data, strict=True) if v}
        rho = [float(v) for v in s.service_guard.reserve_power_coefficients_kw_per_work[0]]
        _require(len(rho) == G and all(math.isfinite(v) and v >= 0. for v in rho)
                 and math.isfinite(hi[r]), 'nonnegative_original_reserve_coefficients')
        mode_coefficient = encoded.get(o['mode'], 0.)
        row('schedule_coupled_charging_reserve[0]',
            {o['charge']: 1., o['mode']: mode_coefficient, aggregate: max(rho),
             **{a(i, g): rho[g] for i in range(N) for g in range(G)}}, -np.inf, hi[r])
        resource = F(float(hi[r]))-F(mode_coefficient)
        optional_work_upper = max(F(s.tasks[i].remaining_work) for i in optional)
        _require(type(price_original_current_floor) is bool, 'explicit_original_floor_pricing')
        floor = F()
        if price_original_current_floor:
            r = index['arrived_service_prefix_floor']
            _require(math.isfinite(lo[r]) and lo[r] >= 0., 'finite_original_current_floor')
            row('arrived_service_prefix_floor',
                {a(i, g): 1. for i in range(N) for g in range(G)}, lo[r], np.inf)
            total = sum((F(task.remaining_work) for task in s.tasks), F())
            if F(float(lo[r])) >= total-F(PRIMAL_WITNESS_TOLERANCE):
                floor = F(float(lo[r]))
        tables = []
        prices = []
        for charging in (False, True):
            penalties, constant = _storage_relaxation_parameters(
                F(float(p.storage_action)), charging, rho, q, resource)
            price = (max(weight*v+pen for v, pen in zip(inverse, penalties, strict=True))
                     if floor else F())
            prices.append([price.numerator, price.denominator])
            table = outward_mandatory_current_relaxation(
                inverses=inverse, raw=raw, weight=weight,
                mandatory_work=[F(s.tasks[i].remaining_work) for i in mandatory],
                optional_count=len(optional), penalties=penalties, storage_constant=constant,
                optional_work_upper=optional_work_upper, work_price=price,
                current_work_floor=floor)
            table['charging'] = charging
            if background_benefit:
                # Original business/nonnegativity bounds ALL background current
                # service by its remaining work. L1 is Lipschitz with this
                # saving slope; charging reserve penalties are nonnegative.
                # Subtract an UPPER benefit envelope from every conditional
                # lower, without deleting a unit of the original task.
                allowance = _up(background_benefit+price*background_work)
                table['lower'] = np.nextafter(table['lower']-allowance, -np.inf)
                table['forced_lower'] = np.nextafter(table['forced_lower']-allowance, -np.inf)
            tables.append(table)
        proof = {**audit, 'verified': True, 'mandatory_tasks': mandatory,
            'optional_tasks': optional, 'cartesian_assignments': G**len(mandatory),
            'exact_optional_work_upper': [optional_work_upper.numerator,
                                           optional_work_upper.denominator],
            'original_current_floor_priced': bool(floor),
            'original_work_prices': prices,
            'assignment_limit': MAX_CURRENT_ASSIGNMENTS,
            'parallel_background_tasks': background,
            'exact_parallel_background_benefit': [background_benefit.numerator,
                                                  background_benefit.denominator],
            'checked_original_rows': len(checked), 'both_storage_modes_bounded': True,
            'all_mandatory_coassignments_preserved': True,
            'original_model_unchanged': True, 'original_complete_certificate_required': True}
        if fact_sink is not None:
            values = dict(snapshot=snapshot, proposal=proposal, task_domain=task_domain,
                          matrix=matrix, row_names=row_names, row_lower=row_lower,
                          row_upper=row_upper, bounds=bounds, integrality=integrality,
                          objective=objective)
            fact_sink(_checked_relaxation(values, tables, proof,
                                         priced=price_original_current_floor))
        return tables, proof
    except (ValueError, KeyError, IndexError, TypeError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return [], {**audit, 'reason': str(error)}
