"""Conditional native bounds backed by a complete strict original primal."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction as F
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.optimize import Bounds

from planning.certificates import PRIMAL_WITNESS_TOLERANCE
from planning.coupled_primal_projection import _check_point, _require, _up
from planning.mandatory_current_relaxation import (
    CheckedCurrentRelaxation,
    _array_digest,
    _down,
    _source_digest,
    verified_mandatory_current_relaxation,
)

MANDATORY_CURRENT_COST_DOMAIN_VERSION = (
    'terminal-energy-storage-shared-objective-domain-v8')
_TOKEN = object()


def _conditional_selector_lower_row(objective, selector, base, conditional, *,
                                    objective_row=None):
    """Integer selector0 uses global lower; selector1 uses its conditional lower.

    Encode the positive slope DOWN, so the represented row at selector1 never
    exceeds the independently proved conditional lower. No big-M is guessed.
    """
    _require(math.isfinite(base) and math.isfinite(conditional) and conditional >= base
             and objective[selector] == 0., 'original_selector_lower_encoding')
    slope = _down(F(float(conditional))-F(float(base)))
    row = ({i: float(v) for i, v in enumerate(objective) if v}
           if objective_row is None else dict(objective_row))
    if slope:
        row[selector] = -slope
    return dict(row=row, row_lower=float(base), row_upper=np.inf,
                proof_kind='original_selector_cost_lower', selector=int(selector),
                conditional_lower=float(conditional))


def _domain_digest(lower, upper, objective_upper):
    payload = _array_digest(lower, upper)+float(objective_upper).hex()
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class MandatoryCurrentDomain:
    """Process-local capability; never deserialize an audit as this proof."""
    source_values: dict[str, Any]
    source_sha256: str
    native_lower: np.ndarray
    native_upper: np.ndarray
    domain_sha256: str
    objective_upper: float
    _seal: object

    def covered_bounds(self, *, snapshot, task_domain, matrix, row_names, row_lower,
                       row_upper, bounds, integrality, objective):
        original = Bounds(np.array(bounds.lb, copy=True), np.array(bounds.ub, copy=True))
        audit = dict(version=MANDATORY_CURRENT_COST_DOMAIN_VERSION, applied=False,
                     original_model_unchanged=True)
        try:
            v = self.source_values
            _require(self._seal is _TOKEN and snapshot is v['snapshot']
                     and task_domain is v['task_domain'] and _source_digest(v) == self.source_sha256
                     and _domain_digest(self.native_lower, self.native_upper,
                                        self.objective_upper) == self.domain_sha256,
                     'stale_or_unsealed_current_domain')
            A, count = v['matrix'], v['matrix'].shape[0]
            lo, hi = np.asarray(row_lower), np.asarray(row_upper)
            _require(all(value.dtype == np.float64 for value in
                         (matrix.data, lo, hi, original.lb, original.ub))
                     and not any(np.isnan(value).any() for value in
                                 (lo, hi, original.lb, original.ub))
                     and not np.isposinf(lo).any() and not np.isneginf(hi).any()
                     and not np.isposinf(original.lb).any()
                     and not np.isneginf(original.ub).any()
                     and np.all(lo <= hi), 'invalid_original_B_numeric_domain')
            _require(matrix.shape[1] == A.shape[1] and matrix.shape[0] >= count+1
                     and len(row_names) == matrix.shape[0]
                     and tuple(row_names[:count]) == tuple(v['row_names'])
                     and lo.shape == hi.shape == (matrix.shape[0],)
                     and matrix.has_canonical_format and np.isfinite(matrix.data).all()
                     and np.array_equal(matrix.indptr[:count+1], A.indptr)
                     and np.array_equal(matrix.indices[:A.nnz], A.indices)
                     and np.array_equal(matrix.data[:A.nnz], A.data)
                     and np.array_equal(lo[:count], v['row_lower'])
                     and np.array_equal(hi[:count], v['row_upper'])
                     and _array_digest(integrality, objective)
                     == _array_digest(v['integrality'], v['objective']),
                     'original_B_prefix_and_goal_required')
            offset = matrix.getrow(count)
            expected = np.flatnonzero(v['objective'])
            _require(np.array_equal(offset.indices, expected)
                     and np.array_equal(offset.data, v['objective'][expected])
                     and np.isneginf(lo[count]) and math.isfinite(hi[count])
                     and hi[count] <= self.objective_upper, 'uncovered_original_B_offset')
            _require(original.lb.shape == original.ub.shape == self.native_lower.shape
                     and np.all(original.lb <= original.ub)
                     and np.all(original.lb >= v['bounds'].lb)
                     and np.all(original.ub <= v['bounds'].ub), 'B_must_tighten_original_bounds')
            lower = np.maximum(original.lb, self.native_lower)
            upper = np.minimum(original.ub, self.native_upper)
            _require(np.all(lower <= upper), 'empty_optional_B_intersection')
            return Bounds(lower, upper), {**audit, 'applied': True,
                'source_conditional_upper': self.objective_upper,
                'original_stage_b_upper': float(hi[count]),
                'source_is_process_local_complete_original_primal': True}
        except (ValueError, KeyError, TypeError, IndexError, AttributeError,
                OverflowError, ZeroDivisionError) as error:
            return original, {**audit, 'reason': str(error)}


def derive_mandatory_current_cost_domain(
    *, primal, offset_tolerance, fact_sink=None, price_original_current_floor=False,
    relaxation_facts=None, **values,
):
    """Retain every original point better than a fresh certified original upper.

    For each storage mode, enumerate every
    mandatory assignment; keep a task/group pair if ANY surviving assignment or
    forced optional-group lower enclosure permits it. A conservative envelope
    additionally suppresses pruning around original certificate/IEEE uncertainty.
    The minimum guarded lower enclosure over ALL assignments in BOTH modes
    also supplies the lower side of the native objective interval. It never
    substitutes for the solver's own dual bound or an optimality certificate.
    The complete original primal and strict task trace remain authoritative.
    """
    original = Bounds(np.array(values['bounds'].lb, copy=True),
                      np.array(values['bounds'].ub, copy=True))
    audit = dict(version=MANDATORY_CURRENT_COST_DOMAIN_VERSION, verified=False,
                 optimality_claimed=False, feasibility_claimed=False,
                 native_lower_row_enabled=False)
    try:
        _require(type(offset_tolerance) in (int, float) and math.isfinite(offset_tolerance)
                 and offset_tolerance >= 0., 'finite_original_offset_allowance')
        reused = relaxation_facts is not None
        if reused:
            _require(isinstance(relaxation_facts, CheckedCurrentRelaxation),
                     'process_local_checked_relaxation_required')
            tables, proof = relaxation_facts.unpack(
                values, priced=price_original_current_floor)
        else:
            tables, proof = verified_mandatory_current_relaxation(
                **values, price_original_current_floor=price_original_current_floor)
        _require(proof['verified'], 'unverified_original_current_relaxation')
        s, d = values['snapshot'], values['task_domain']
        N, G, H = len(s.tasks), d.G, d.H
        context = SimpleNamespace(**values, N=N, G=G, H=H)
        certificate, _trace = _check_point(context, primal)
        exact = sum((F(float(c))*F(float(x)) for c, x in
                     zip(values['objective'], primal, strict=True) if c), F())
        upper = _up(exact+F(offset_tolerance))
        # Reuse the existing conservative current-row envelope on disposable
        # buffers. This extra allowance only WEAKENS optional pruning.
        noise = d.strengthen_current_group_domain(
            original.lb.copy(), original.ub.copy(), lambda *unused: None,
            lambda i, g, k: (i*G+g)*H+k, total_lower=0., task_lower=[0.]*N)
        uncertainty = F(*noise['derivation_uncertainty'])
        weight = F(float(1/G))
        q = F(float(1/s.bess_charge_power_max_kw))
        qd = F(float(1/s.bess_discharge_power_max_kw))
        rho = s.service_guard.reserve_power_coefficients_kw_per_work[0]
        slope = max(weight*F(float(1/c)) for c in s.group_work_capacity)+max(F(v) for v in rho)*q
        # Include normalized storage powers: an original power-row residual
        # must not be treated as an action residual when its power scale is tiny.
        guard = ((N*G+G+3)*uncertainty*(1+slope+q+qd)
                 +(G*weight+1)*F(PRIMAL_WITNESS_TOLERANCE))
        price = max((F(*v) for v in proof.get('original_work_prices', [])), default=F())
        guard += price*((N*G+1)*uncertainty+(N+1)*F(PRIMAL_WITNESS_TOLERANCE))
        guard_upper = _up(guard)
        mode = N*G*H+8*H+1+2*N
        energy_native = original
        energy_proof = dict(verified=False, reason='nonpositive_raw_storage_unchanged')
        admissible_modes = [0, 1]
        if values['proposal'].storage_action > 0.:
            from planning.native_storage_modes import verified_terminal_discharge_bound
            energy_native, energy_proof = verified_terminal_discharge_bound(
                **{key: values[key] for key in ('snapshot', 'matrix', 'row_names',
                    'row_lower', 'row_upper', 'bounds', 'integrality')})
            if energy_proof['verified']:
                admissible_modes = [value for value in (0, 1)
                    if energy_native.lb[mode] <= value <= energy_native.ub[mode]]
        _require(admissible_modes, 'empty_original_energy_storage_modes')
        storage_cost_lower = F()
        if values['proposal'].storage_action > 0. and energy_proof['verified']:
            discharge = N*G*H+6*H
            discharge_upper = float(energy_native.ub[discharge])
            _require(math.isfinite(discharge_upper) and discharge_upper >= 0.,
                     'verified_finite_original_discharge_upper')
            # At noncharging z0=0 the original storage deviation is
            # |encoded_qd*D0-raw|, with the already verified D0 upper.
            # Add only its conservative lower, retaining all original modes
            # and the complete original/native-own-bound acceptance checks.
            storage_cost_lower = max(F(values['proposal'].storage_action)
                                     -qd*F(discharge_upper), F())
            if storage_cost_lower:
                table = tables[0]
                _require(table['storage_constant'] == 0.,
                         'positive_raw_original_noncharging_zero_storage_constant')
                shift = _down(storage_cost_lower)
                tables = ({**table,
                    'lower': np.nextafter(table['lower']+shift, -np.inf),
                    'forced_lower': np.nextafter(table['forced_lower']+shift, -np.inf),
                    'storage_constant': storage_cost_lower}, tables[1])
        mandatory, optional = proof['mandatory_tasks'], proof['optional_tasks']
        possible: list[set[int]] = [set() for _ in mandatory]
        possible_optional, modes, mode_enclosures = set(), [], []
        surviving = 0
        _require(len(tables) == 2 and all(np.isfinite(table[key]).all()
                 for table in tables for key in ('lower', 'forced_lower')),
                 'nonfinite_original_mode_enclosure')
        for charging, table in enumerate(tables):
            lower = np.nextafter(table['lower']-guard_upper, -np.inf)
            allowed = charging in admissible_modes
            indices = (np.flatnonzero(lower <= upper) if allowed else np.array([], dtype=int))
            if len(indices):
                modes.append(charging)
            surviving += len(indices)
            for index in indices:
                for j, g in enumerate(table['assignments'][int(index)]):
                    possible[j].add(g)
            forced = np.nextafter(table['forced_lower']-guard_upper, -np.inf)
            for g in range(G):
                if allowed and np.any(forced[:, g] <= upper):
                    possible_optional.add(g)
            mode_enclosures.append(dict(charging=bool(charging),
                original_energy_mode_admissible=allowed,
                penalties=[[v.numerator, v.denominator] for v in table['penalties']],
                storage_constant=[table['storage_constant'].numerator,
                                  table['storage_constant'].denominator],
                minimum_lower=float(np.min(lower)), surviving_assignments=len(indices)))
        # Do not filter by surviving assignments/modes: the bound covers the
        # complete original integer domain, including the pruned region.
        objective_lower = min(record['minimum_lower'] for record in mode_enclosures
                              if record['original_energy_mode_admissible'])
        _require(math.isfinite(objective_lower) and F(objective_lower) <= exact
                 and objective_lower <= upper, 'contradictory_original_lower_enclosure')
        _require(modes and all(possible) and possible_optional, 'empty_optional_cost_domain')
        pruned = [dict(task=i, group=g) for j, i in enumerate(mandatory)
                  for g in range(G) if g not in possible[j]]
        pruned += [dict(task=i, group=g) for i in optional
                   for g in range(G) if g not in possible_optional]
        columns = [column for pair in pruned for column in (
            (pair['task']*G+pair['group'])*H, d.group(pair['task'], pair['group'], 0))]
        _require(np.all(original.lb[columns] == 0.), 'positive_cost_pruned_original_lower')
        native = Bounds(energy_native.lb.copy(), energy_native.ub.copy())
        native.ub[columns] = 0.
        mode = N*G*H+8*H+1+2*N
        charge = N*G*H+5*H
        if modes == [0]:
            _require(native.lb[mode] == native.lb[charge] == 0., 'positive_noncharging_lower')
            native.ub[mode] = native.ub[charge] = 0.
        elif modes == [1]:
            _require(native.ub[mode] >= 1., 'missing_charging_mode')
            native.lb[mode] = 1.
        _require(np.all(native.lb <= native.ub), 'empty_optional_bounds')
        objective_row = {i: float(v) for i, v in enumerate(values['objective']) if v}
        selector_cuts = []
        selector_scope = 'not_single_mode'
        if len(modes) == 1:
            # The explicit certified-primal upper row excludes every other
            # mode from this sublevel. B may reuse bounds ONLY at an upper
            # no larger than the same source upper. No mode is removed from
            # original certification and no independent optimum is claimed.
            selector_scope = ('original_energy_single_mode'
                              if len(admissible_modes) == 1 and energy_proof['verified']
                              else 'certified_original_primal_sublevel_single_mode')
            table = tables[modes[0]]
            complete_lower = np.nextafter(table['lower']-guard_upper, -np.inf)
            forced_lower = np.nextafter(table['forced_lower']-guard_upper, -np.inf)
            assignments = np.asarray(table['assignments'])
            for j, i in enumerate(mandatory):
                for g in range(G):
                    column = d.group(i, g, 0)
                    lower = float(np.min(complete_lower[assignments[:, j] == g]))
                    if native.ub[column] > 0. and lower > objective_lower:
                        selector_cuts.append(_conditional_selector_lower_row(
                            values['objective'], column, objective_lower, lower,
                            objective_row=objective_row))
            for i in optional:
                for g in range(G):
                    column = d.group(i, g, 0)
                    lower = float(np.min(forced_lower[:, g]))
                    if native.ub[column] > 0. and lower > objective_lower:
                        selector_cuts.append(_conditional_selector_lower_row(
                            values['objective'], column, objective_lower, lower,
                            objective_row=objective_row))
        if fact_sink is not None:
            saved_lower, saved_upper = native.lb.copy(), native.ub.copy()
            saved_lower.setflags(write=False)
            saved_upper.setflags(write=False)
            fact_sink(MandatoryCurrentDomain(dict(values), _source_digest(values),
                saved_lower, saved_upper, _domain_digest(saved_lower, saved_upper, upper),
                upper, _TOKEN))
        cut = dict(row=objective_row.copy(),
                   row_lower=objective_lower, row_upper=upper)
        return native, [cut, *selector_cuts], {**audit, 'verified': True, 'objective_upper': upper,
            'original_model_unchanged': True,
            'original_energy_storage_modes': admissible_modes,
            'original_energy_proof': energy_proof,
            'noncharging_storage_cost_lower': [storage_cost_lower.numerator,
                                               storage_cost_lower.denominator],
            'conditional_selector_lower_rows': len(selector_cuts),
            'conditional_selector_lower_scope': selector_scope,
            'checked_relaxation_reused': reused,
            'native_lower_row_enabled': True, 'objective_lower': objective_lower,
            'lower_covers_all_assignments_and_both_modes': True,
            'original_current_floor_priced': proof.get('original_current_floor_priced', False),
            'original_work_prices': proof.get('original_work_prices', []),
            'upper_source': 'complete_original_primal_and_strict_task_certificate',
            'original_primal_certificate': certificate, 'both_charge_modes_bounded': True,
            'mandatory_tasks': mandatory, 'optional_tasks': optional,
            'pruned_task_group_pairs': pruned, 'surviving_assignments': surviving,
            'surviving_storage_modes': modes, 'mode_enclosures': mode_enclosures,
            'derived_only_uncertainty': [guard.numerator, guard.denominator],
            'original_complete_certificate_required': True,
            'all_better_original_integer_points_preserved': True}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return original, [], {**audit, 'reason': str(error)}
