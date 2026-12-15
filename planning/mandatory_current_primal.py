"""Fresh, fully certified original proposals from mandatory-current geometry."""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from contracts.models import CurrentExecutionPowerEnvelope
from planning.coupled_primal_projection import _check_point, _future_geometry, _require, _up
from planning.mandatory_current_relaxation import _down, verified_mandatory_current_relaxation

MANDATORY_CURRENT_PRIMAL_VERSION = 'fresh-signed-ranked-or-lazy-bounded-primal-v11'


@dataclass(frozen=True, eq=False)
class _ExactRow(Mapping[int, F]):
    """Owned, sorted nonzero coefficients, converted to exact rationals on demand."""
    columns: NDArray[np.int64]
    coefficients: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.columns)

    def __iter__(self) -> Iterator[int]:
        return map(int, self.columns)

    def __getitem__(self, column: int) -> F:
        hash(column)  # Match dictionary rejection of unhashable keys.
        try:
            position = int(np.searchsorted(self.columns, column))
        except (TypeError, ValueError):
            raise KeyError(column) from None
        if position < len(self.columns) and self.columns[position] == column:
            return F(float(self.coefficients[position]))
        raise KeyError(column)


def _exact_row_values(actual: Any) -> Mapping[int, F]:
    if not isinstance(actual, csr_matrix) or not actual.has_canonical_format:
        return {int(col): F(float(v)) for col, v in zip(
            actual.indices, actual.data, strict=True) if v}
    nonzero = actual.data != 0.
    columns = np.array(actual.indices[nonzero], dtype=np.int64, copy=True)
    coefficients = np.array(actual.data[nonzero], dtype=np.float64, copy=True)
    columns.setflags(write=False)
    coefficients.setflags(write=False)
    return _ExactRow(columns, coefficients)


def _current_power_subset(values):
    """Bind a zero-current-storage construction to the original measured row."""
    s, d = values['snapshot'], values['task_domain']
    context = s.current_execution_power
    if context is None:
        return None
    context = CurrentExecutionPowerEnvelope.model_validate(context.model_dump())
    N, G, H = len(s.tasks), d.G, d.H
    _require(context.observed_step == s.step and context.delta_t_hours == s.delta_t_hours
             and len(context.group_power_coeff_kw_per_work) == G,
             'original_current_execution_power_encoding')
    names = values['row_names']
    _require(names.count('current_execution_power[0]') == 1,
             'original_current_execution_power_encoding')
    r = names.index('current_execution_power[0]')
    expected = {(i*G+g)*H: F(c) for i in range(N) for g, c in enumerate(
        context.group_power_coeff_kw_per_work) if c}
    expected.update({N*G*H+5*H: F(1), N*G*H+6*H: F(-1)})
    headroom = math.fsum([s.access_limit_kw, context.pv_available_kw,
                         context.wind_available_kw, -context.base_idc_power_kw])
    _require(_exact_row_values(values['matrix'].getrow(r)) == expected
             and np.isneginf(values['row_lower'][r]) and values['row_upper'][r] == headroom,
             'original_current_execution_power_encoding')
    return tuple(F(c) for c in context.group_power_coeff_kw_per_work), F(headroom)


def _fit_current_power(current, optional, coefficients, headroom, c):
    """Reduce only optional current service; every removed unit stays pending.

    This proposes a subset with zero current storage. Exact arithmetic and
    downward rounding keep the weighted service within the encoded row. The
    unchanged complete model and strict ledger still decide admissibility.
    """
    demand = sum((coefficients[g]*F(float(current[i, g])) for i in range(c.N)
                  for g in range(c.G) if current[i, g]), F())
    choices = [(i, g) for i in optional for g in range(c.G)
               if current[i, g] > 0. and coefficients[g] > 0.]
    choices.sort(key=lambda pair: (F(float(1/c.snapshot.group_work_capacity[pair[1]]))
                                  / coefficients[pair[1]], pair))
    for i, g in choices:
        if demand <= headroom:
            break
        lower = max(F(float(c.row_lower[c.index[
            f'known_service_progress_bounds[{i},0]']])),
            F(float(c.bounds.lb[(i*c.G+g)*c.H])), F())
        before = F(float(current[i, g]))
        if lower > before:
            return False
        exact = max(lower, before-(demand-headroom)/coefficients[g])
        encoded = float(exact)
        if F(encoded) > exact:
            encoded = float(np.nextafter(encoded, -np.inf))
        if F(encoded) < lower:
            # Preserve the original lower bound rather than borrowing tolerance.
            encoded = _up(lower)
        current[i, g] = encoded
        demand -= coefficients[g]*(before-F(encoded))
    return demand <= headroom


@dataclass(frozen=True)
class _FloorGeometry:
    capacities: tuple[F, ...]
    upper_limits: Mapping[tuple[int, int], F]
    inverse: tuple[F, ...]
    raw: tuple[F, ...]
    weight: F


def _floor_geometry(c, optional):
    """Own exact source-static limits for one constructor invocation only."""
    s, G, H = c.snapshot, c.G, c.H
    limits = {}
    for i in optional:
        limit = min(F(s.tasks[i].remaining_work), F(s.tasks[i].max_rate_work_per_step))
        for g in range(G):
            bound = float(c.bounds.ub[(i*G+g)*H])
            limits[i, g] = min(limit, F(bound)) if math.isfinite(bound) else limit
    return _FloorGeometry(tuple(F(v) for v in s.group_work_capacity),
        MappingProxyType(limits), tuple(F(float(1/v)) for v in s.group_work_capacity),
        tuple(F(float(v)) for v in c.proposal.compute_actions), F(float(1/G)))


def _construct_current_floor(c, current, optional, target, penalties, floor, *, geometry=None):
    """Propose original single-group debits with capacity to meet the prefix.

    A remaining-job upper is only a search filter, never a feasibility claim.
    Every accepted proposal still passes all original rows and the strict ledger.
    """
    s, G, H = c.snapshot, c.G, c.H
    point = current.copy()
    point[optional] = 0.
    used = [sum((F(float(v)) for v in point[:, g]), F()) for g in range(G)]
    ordered = sorted(optional, key=lambda i: (-s.tasks[i].remaining_work, i))
    taken, changes = set(), []
    geometry = _floor_geometry(c, optional) if geometry is None else geometry
    weight, inverse = geometry.weight, geometry.inverse

    def upper(i, g, residual):
        limit = min(geometry.upper_limits[i, g], residual[g])
        return F(_down(max(limit, F())))

    for position, i in enumerate(ordered):
        choices = []
        original_lower = c.row_lower[c.index[f'known_service_progress_bounds[{i},0]']]
        available = [g for g in range(G) if g not in taken]
        # used/taken stay fixed for this position. Reuse the exact same
        # conservative scalar upper instead of recomputing it for each choice.
        residual = {g: max(geometry.capacities[g]-used[g], F()) for g in available}
        limits = {(j, g): upper(j, g, residual)
                  for j in ordered[position:] for g in available}
        # The limits are fixed at this position. Excluding one group needs
        # only the two largest exact values for each remaining job. Tied
        # maxima keep their identical rational value, including a zero bound.
        maxima = {}
        for j in ordered[position+1:]:
            best_group = None
            first, second = F(), F()
            for h in available:
                value = limits[j, h]
                if best_group is None or value > first:
                    best_group, first, second = h, value, first
                elif value > second:
                    second = value
            maxima[j] = (best_group, first, second)
        current_total = sum(used, F())
        for g in available:
            remaining_upper = sum((second if best_group == g else first
                for best_group, first, second in
                (maxima[j] for j in ordered[position+1:])), F())
            low = max(F(), F(float(c.bounds.lb[(i*G+g)*H])),
                      F(float(original_lower)) if math.isfinite(original_lower) else F(),
                      floor-current_total-remaining_upper)
            high = limits[i, g]
            if low > high:
                continue
            amount = min(float(high), max(float(target[g]), _up(low)))
            if not low <= F(amount) <= high:
                continue
            raw = geometry.raw[g]
            change = weight*(abs(inverse[g]*(used[g]+F(amount))-raw)
                             -abs(inverse[g]*used[g]-raw))+penalties[g]*F(amount)
            choices.append((change, g, amount))
        _require(choices, 'no_group_supports_original_prefix_floor')
        _, g, amount = min(choices)
        point[i, g] = amount
        used[g] += F(amount)
        taken.add(g)
        changes.append(dict(task=i, group=g, work=amount))
    _require(sum(used, F()) >= floor, 'original_prefix_floor_not_constructed')
    return point, dict(original_floor=float(floor), current_work=float(sum(used, F())),
                       assignments=changes, original_floor_unchanged=True)


def propose_mandatory_current_witness(*, anchor, offset_tolerance,
                                      relaxation_fact_sink=None,
                                      price_original_current_floor=False, **values):
    """Propose using original snapshot, raw action and certified inventory anchor.

    A failed construction is simply unavailable; no physics, task work or input
    is repaired. Pending work uses the exact same represented subtraction as the
    independent strict ledger, so tiny positive work is never erased. Every
    returned complete point passes both unchanged original model certification
    and independent strict execution. A proposal does not prove optimality.
    """
    audit: dict[str, Any] = dict(version=MANDATORY_CURRENT_PRIMAL_VERSION, verified=False,
                 optimality_claimed=False, native_point_used=False, io_performed=False,
                 checked_candidates=0)
    try:
        _require(type(offset_tolerance) in (int, float) and math.isfinite(offset_tolerance)
                 and offset_tolerance >= 0., 'finite_original_offset_allowance')
        physical = _current_power_subset(values)
        tables, proof = verified_mandatory_current_relaxation(
            **values, fact_sink=relaxation_fact_sink,
            price_original_current_floor=price_original_current_floor)
        _require(proof['verified'], 'unverified_original_current_relaxation')
        s, d, p = values['snapshot'], values['task_domain'], values['proposal']
        N, G, H = len(s.tasks), d.G, d.H
        mandatory, optional = proof['mandatory_tasks'], proof['optional_tasks']
        background = proof.get('parallel_background_tasks', [])
        _require(H >= 2 and all(i in d.continuous and d.states[i].start_time is None
                 and s.tasks[i].deadline-s.step == 2 for i in optional),
                 'unsupported_two_step_optional_task_class')
        _require(all(d.states[i].parallelizable and d.states[i].interruptible
                 and s.tasks[i].deadline-s.step >= 2
                 and 0. < d.states[i].remaining_work <= d.states[i].max_rate_work_per_step
                 for i in background), 'unsupported_future_background_completion')
        o = {name: N*G*H+j*H for j, name in enumerate(
            ('pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc'))}
        business = o['soc']+H+1
        o['mode'] = business+2*N
        deviation, storage = o['mode']+H, o['mode']+H+G
        aggregate = storage+2
        matrix, lo, hi = values['matrix'], values['row_lower'], values['row_upper']
        index = {name: r for r, name in enumerate(values['row_names'])}
        prefix = index['arrived_service_prefix_floor']
        prefix_row = matrix.getrow(prefix)
        _require(np.array_equal(prefix_row.indices, np.arange(0, N*G*H, H))
                 and np.all(prefix_row.data == 1.) and math.isfinite(lo[prefix])
                 and lo[prefix] >= 0. and np.isposinf(hi[prefix]),
                 'original_current_service_prefix_encoding')
        prefix_floor = F(float(lo[prefix]))
        # This optional constructor never overserves a task. Reject only its
        # empty exact-current subset, not the original floating-row model.
        # The checked priced relaxation above remains reusable by the domain
        # and the caller retains its old fully certified original incumbent.
        remaining_upper = sum((F(state.remaining_work) for state in d.states), F())
        _require(prefix_floor <= remaining_upper,
                 'original_prefix_exceeds_exact_remaining_work_subset')

        exact_rows = {}

        def row(name):
            # Invocation-local owned immutable views; every new call reads
            # its original source again. All returned points still certify
            # against the complete original matrix.
            if name not in exact_rows:
                r = index[name]
                exact_rows[name] = (r, _exact_row_values(matrix.getrow(r)))
            return exact_rows[name]

        for i in optional:
            r, encoded = row(f'known_service_progress_bounds[{i},1]')
            _require(encoded == {(i*G+g)*H+k: F(1) for g in range(G) for k in range(2)}
                     and lo[r] == hi[r] == d.states[i].remaining_work,
                     'original_full_two_step_completion_required')
        # The construction uses future reserve geometry; verify its complete
        # original encoding too, including coefficients of completed zero jobs.
        guard = s.service_guard
        for k in range(H):
            r = index[f'schedule_coupled_charging_reserve[{k}]']
            original_row = matrix.getrow(r)
            coefficients = guard.reserve_power_coefficients_kw_per_work[k]
            aggregate_coefficient = max(coefficients)
            headroom = max(s.access_limit_kw-guard.reserve_base_power_kw[k], 0.)
            big_m = s.bess_charge_power_max_kw+sum(v*w for v, w in zip(
                coefficients, s.group_work_capacity, strict=True))
            big_m += aggregate_coefficient*sum(s.group_work_capacity)
            expected = {o['charge']+k: 1., o['mode']+k: big_m,
                aggregate+k: aggregate_coefficient,
                **{(i*G+g)*H+k: coefficients[g] for i in range(N) for g in range(G)}}
            columns = sorted(col for col, v in expected.items() if v)
            _require(np.array_equal(original_row.indices, columns)
                     and np.array_equal(original_row.data,
                                        [float(expected[col]) for col in columns])
                     and np.isneginf(lo[r]) and hi[r] == headroom+big_m,
                     'original_complete_future_reserve_encoding')
        c = SimpleNamespace(**values, N=N, G=G, H=H, offsets=o, aggregate=aggregate,
                            index=index, row=row)
        _check_point(c, anchor)
        inverse = [F(float(1/v)) for v in s.group_work_capacity]
        q, qd = F(float(1/s.bess_charge_power_max_kw)), F(float(1/s.bess_discharge_power_max_kw))
        # Visit both original storage branches using already verified lower
        # geometry. This orders proposals only; the complete original model
        # and strict task ledger still decide whether any candidate is usable.
        future_images = {}
        floor_geometry = None
        selections = sorted((float(table['lower'][int(j)]), mode, int(j))
                            for mode, table in enumerate(tables)
                            for j in np.argsort(table['lower'], kind='stable')[:4])
        audit['ranked_previews'] = 0

        def preview_candidates():
            nonlocal floor_geometry
            for _, mode, selection_index in selections:
                table = tables[mode]
                groups = table['assignments'][selection_index]
                current = np.zeros((N, G))
                for i, g in zip(mandatory, groups, strict=True):
                    current[i, g] = d.states[i].remaining_work
                occupied = [sum((F(float(current[i, g])) for i in mandatory), F())
                            for g in range(G)]
                target = [max(F(float(p.compute_actions[g]))/inverse[g]-occupied[g], F())
                          for g in range(G)]
                optional_upper = max(F(d.states[i].remaining_work) for i in optional)
                best_groups = sorted(range(G), key=lambda g: (
                    -(max(F(float(1/G))*inverse[g]-table['penalties'][g], F())
                      *min(target[g], optional_upper)), g))
                for i, g in zip(optional, best_groups, strict=False):
                    upper = min(d.states[i].remaining_work, d.states[i].max_rate_work_per_step,
                                max(s.group_work_capacity[g]-float(occupied[g]), 0.),
                                float(values['bounds'].ub[(i*G+g)*H]))
                    current[i, g] = min(float(target[g]), upper)
                floor_proposal = None
                if sum((F(float(v)) for v in current.ravel()), F()) < prefix_floor:
                    try:
                        if floor_geometry is None:
                            floor_geometry = _floor_geometry(c, optional)
                        current, floor_proposal = _construct_current_floor(
                            c, current, optional, target, table['penalties'], prefix_floor,
                            geometry=floor_geometry)
                    except (ValueError, KeyError, IndexError, TypeError, OverflowError):
                        continue
                if physical is not None and not _fit_current_power(
                        current, optional, *physical, c):
                    continue
                used = current.sum(axis=0)
                if np.any(used > s.group_work_capacity) or any(
                        sum((F(float(v)) for v in current[:, g]), F())
                        > F(s.group_work_capacity[g]) for g in range(G)):
                    continue
                pending = {i: d.states[i].remaining_work-float(current[i].sum()) for i in optional}
                # Preserve every represented positive background unit explicitly;
                # it is not rounded away by the lower-bound benefit envelope.
                pending.update({i: d.states[i].remaining_work for i in background})
                _require(all(v >= 0. for v in pending.values()), 'negative_pending_work')
                future_total = sum((F(v) for v in pending.values()), F())
                eligible = [g for g in range(G) if future_total <= F(s.group_work_capacity[g])
                            and all(v <= values['bounds'].ub[(i*G+g)*H+1]
                                    for i, v in pending.items())]
                if not eligible:
                    continue
                try:
                    compute_score = sum((F(float(values['objective'][deviation+g]))*F(_up(abs(
                            inverse[g]*sum((F(float(v)) for v in current[:, g] if v), F())
                            -F(float(p.compute_actions[g]))))) for g in range(G)), F())
                    if mode:
                        _require(values['bounds'].ub[o['mode']] == 1.
                                 and values['bounds'].lb[o['discharge']] == 0.,
                                 'original_current_charging_mode_unavailable')
                        r, reserve = row('schedule_coupled_charging_reserve[0]')
                        resource = F(float(hi[r]))-reserve[o['mode']]
                        resource -= reserve.get(aggregate, F())*F(float(anchor[aggregate]))
                        resource -= sum((reserve.get((i*G+g)*H, F())*F(float(current[i, g]))
                                         for i in range(N) for g in range(G)
                                         if current[i, g]), F())
                        maximum = min(F(float(values['bounds'].ub[o['charge']])), resource)
                        if p.storage_action <= 0.:
                            maximum = min(maximum, -F(float(p.storage_action))/q)
                        if physical is not None:
                            coefficients, headroom = physical
                            maximum = min(maximum, headroom-sum((coefficients[g]
                                *F(float(current[i, g])) for i in range(N) for g in range(G)
                                if current[i, g]), F()))
                        _require(maximum > 0., 'no_original_current_charging_headroom')
                        conversion = F(s.delta_t_hours)*F(s.bess_charge_efficiency)
                except (ValueError, KeyError, IndexError, TypeError, OverflowError):
                    continue
                for future_group in sorted(eligible, key=lambda g: (
                        s.service_guard.reserve_power_coefficients_kw_per_work[1][g], g))[:2]:
                    try:
                        image_key = (future_group, tuple(sorted(pending.items())))
                        if image_key not in future_images:
                            future_images[image_key] = _future_geometry(
                                c, anchor, pending, future_group)
                        _, _, _, increments, reachable = future_images[image_key]
                        next_energy = s.soc_kwh
                        if mode:
                            # Charge only within the ORIGINAL encoded reserve,
                            # measured power, scalar bounds and backward SOC image.
                            # No solver point, future truth or inferred completion
                            # enters this independent construction.
                            upper_energy = min(F(s.soc_kwh)+maximum*conversion,
                                               F(float(reachable[1][1])),
                                               F(float(values['bounds'].ub[o['soc']+1])))
                            if p.storage_action > 0.:
                                # A discharge request pays for each charged unit.
                                # Choose the least represented current energy that
                                # still admits the complete original future path.
                                lower_energy = max(F(s.soc_kwh), F(float(reachable[1][0])),
                                                   F(float(values['bounds'].lb[o['soc']+1])))
                                next_energy = _up(lower_energy)
                                _require(F(next_energy) <= upper_energy,
                                         'no_original_minimum_charge_energy_step')
                            else:
                                next_energy = float(upper_energy)
                                if F(next_energy) > upper_energy:
                                    next_energy = float(np.nextafter(next_energy, -np.inf))
                                _require(next_energy > s.soc_kwh, 'no_positive_current_energy_step')
                        _require(reachable[1][0] <= next_energy <= reachable[1][1]
                                 and values['bounds'].lb[o['soc']+1] <= next_energy
                                 <= values['bounds'].ub[o['soc']+1], 'current_SOC_subset')
                        energies = [s.soc_kwh, next_energy]
                        for k in range(1, H):
                            low = max(reachable[k+1][0], energies[-1]+increments[k][0])
                            high = min(reachable[k+1][1], energies[-1]+increments[k][1])
                            _require(low <= high, 'future_SOC_subset_unavailable')
                            energies.append(min(max(energies[-1], low), high))
                        # Rank only the existing bounded descriptors. Current cost
                        # is the same encoded original primary objective; it is an
                        # ordering score, never a feasibility/optimality certificate.
                        changes = np.diff(energies)
                        charge = np.maximum(changes, 0.)/(s.delta_t_hours*s.bess_charge_efficiency)
                        discharge = (np.maximum(-changes, 0.)*s.bess_discharge_efficiency
                                     / s.delta_t_hours)
                        score = compute_score
                        score += F(float(values['objective'][storage]))*F(_up(abs(
                            qd*F(float(discharge[0]))-q*F(float(charge[0]))
                            -F(float(p.storage_action)))))
                        audit['ranked_previews'] += 1
                        yield (score, current, pending, future_group, groups,
                               energies, mode, floor_proposal)
                    except (ValueError, KeyError, IndexError, TypeError, OverflowError):
                        continue
        # Positive requests retain the original lazy candidate order; only
        # the nonpositive class prepares and ranks its bounded descriptors.
        audit['preview_ranking_enabled'] = p.storage_action <= 0.
        previews = preview_candidates()
        candidates = (sorted(previews, key=lambda item: item[0])
                      if audit['preview_ranking_enabled'] else previews)
        for (_, current, pending, future_group, groups, energies,
             mode, floor_proposal) in candidates:
            if audit['checked_candidates'] >= 8:
                break
            audit['checked_candidates'] += 1
            try:
                point = np.array(anchor, dtype=np.float64, copy=True)
                allocation = point[:N*G*H].reshape(N, G, H)
                allocation[:] = 0.
                allocation[:, :, 0] = current
                for i, amount in pending.items():
                    allocation[i, future_group, 1] = amount
                changes = np.diff(energies)
                charge = np.maximum(changes, 0.)/(s.delta_t_hours*s.bess_charge_efficiency)
                discharge = (np.maximum(-changes, 0.)*s.bess_discharge_efficiency
                             / s.delta_t_hours)
                point[o['soc']:o['soc']+H+1] = energies
                point[o['charge']:o['charge']+H] = charge
                point[o['discharge']:o['discharge']+H] = discharge
                point[o['mode']:o['mode']+H] = np.maximum(
                    charge > 0., values['bounds'].lb[o['mode']:o['mode']+H])
                work = allocation.sum(axis=0)
                pidc = np.asarray(s.planning_forecast.base_idc_power)+np.asarray(
                    s.group_power_coeff_kw_per_work)@work
                demand = pidc+charge-discharge
                pv = np.minimum(s.planning_forecast.pv, np.maximum(demand, 0.))
                wind = np.minimum(s.planning_forecast.wind, np.maximum(demand-pv, 0.))
                for key, value in (('pidc', pidc), ('pgrid', demand-pv-wind), ('pv', pv),
                    ('wind', wind), ('curtail', np.asarray(s.planning_forecast.pv)
                     +np.asarray(s.planning_forecast.wind)-pv-wind)):
                    point[o[key]:o[key]+H] = value
                d.fill_witness(point)
                for i, task in enumerate(s.tasks):
                    point[business+i] = max(
                        task.remaining_work-math.fsum(allocation[i].ravel()), 0.)
                    due = max(0, min(H, task.deadline-s.step))
                    point[business+N+i] = max(task.remaining_work-math.fsum(
                        allocation[i, :, :due].ravel()), 0.)
                for g in range(G):
                    point[deviation+g] = _up(abs(inverse[g]*sum(
                        (F(float(v)) for v in current[:, g]), F())
                        -F(float(p.compute_actions[g]))))
                point[storage] = _up(abs(qd*F(float(discharge[0]))
                    -q*F(float(charge[0]))-F(float(p.storage_action))))
                certificate, trace = _check_point(c, point)
                _require(all(v == 0. for v in trace[2]), 'full_two_step_work_ledger')
            except (ValueError, KeyError, IndexError, TypeError, OverflowError):
                continue
            objective = sum((F(float(v))*F(float(x)) for v, x in
                             zip(values['objective'], point, strict=True) if v), F())
            return point, {**audit, 'verified': True, 'objective': float(objective),
                'objective_upper': _up(objective+F(offset_tolerance)),
                'original_certificate': certificate, 'strict_task_execution_verified': True,
                'actual_initial_soc_preserved': bool(point[o['soc']] == s.soc_kwh),
                'mandatory_groups': list(groups), 'future_group': future_group,
                'current_charging_proposal': bool(mode),
                'original_current_floor_proposal': floor_proposal,
                'parallel_background_tasks': background,
                'parallel_background_work_fully_scheduled': True,
                'original_relaxation_version': proof['version'],
                'original_current_floor_priced': proof['original_current_floor_priced'],
                'future_service_replanned_without_work_loss': True}
        return None, {**audit, 'reason': 'no_complete_strict_original_candidate'}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return None, {**audit, 'reason': str(error)}
