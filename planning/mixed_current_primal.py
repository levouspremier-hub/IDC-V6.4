"""Pure full-model certificates for a supported mixed current-task subset."""
from __future__ import annotations

import math
from fractions import Fraction as F
from types import SimpleNamespace
from typing import Any

import numpy as np

from planning.coupled_primal_projection import _check_point, _require, _up
from planning.mandatory_current_primal import _current_power_subset
from planning.primal_projection import _down

MIXED_CURRENT_PRIMAL_VERSION = 'complete-original-mixed-current-power-primal-v1'


def propose_mixed_current_witness(*, template, offset_tolerance, **values):
    """Build known service in two steps, preserving every actual ledger unit.

    The template supplies only unchanged aggregate forecast coordinates. It is
    not a trusted/native witness. Zero storage and constant ACTUAL initial SOC
    form a conservative subset; a full original numeric and strict execution
    certificate is mandatory. L1 is a primal upper bound, never an optimum.
    """
    audit: dict[str, Any] = dict(version=MIXED_CURRENT_PRIMAL_VERSION, verified=False,
        optimality_claimed=False, native_point_used=False, io_performed=False)
    try:
        s, d, p = values['snapshot'], values['task_domain'], values['proposal']
        N, G, H = len(s.tasks), d.G, d.H
        _require(d.snapshot is s and 1 <= G <= 32 and 2 <= H <= 96
                 and type(offset_tolerance) in (int, float)
                 and math.isfinite(offset_tolerance) and offset_tolerance >= 0.,
                 'supported_original_mixed_domain')
        positive = [i for i, st in enumerate(d.states) if st.remaining_work > 0.]
        parallel = [i for i in positive if d.states[i].parallelizable]
        single = [i for i in positive if i in d.single]
        _require(len(parallel) == 1 and len(single) == 2 and len(positive) == 3
                 and all(d.states[i].start_time is None for i in positive)
                 and d.states[parallel[0]].interruptible
                 and all(i in d.continuous and s.tasks[i].deadline-s.step == 2 for i in single)
                 and s.tasks[parallel[0]].deadline-s.step >= 2
                 and all(st.remaining_work <= st.max_rate_work_per_step for st in d.states)
                 and s.terminal_inventory_enabled and s.terminal_inventory is not None
                 and s.terminal_inventory.target_kwh == s.soc_kwh,
                 'supported_unstarted_mixed_task_subset')
        physical = _current_power_subset(values)
        _require(physical is not None, 'current_measured_power_required')
        coefficients, resource = physical
        _require(resource >= 0., 'nonnegative_current_resource')
        o = {key: N*G*H+j*H for j, key in enumerate(
            ('pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc'))}
        business = o['soc']+H+1
        mode, deviation = business+2*N, business+2*N+H
        storage = deviation+G
        cost = np.asarray(values['objective'])
        expected = np.zeros(d.n_variables)
        expected[deviation:deviation+G], expected[storage] = 1/G, 1.
        _require(np.array_equal(cost, expected) and np.asarray(template).shape == cost.shape
                 and np.asarray(template).dtype == np.float64 and np.isfinite(template).all(),
                 'original_mixed_template_and_L1_objective')
        _require(len(p.compute_actions) == G and all(0. <= v <= 1. for v in p.compute_actions)
                 and -1. <= p.storage_action <= 0., 'original_mixed_raw_action')
        caps = [F(float(v)) for v in s.group_work_capacity]
        _require(min(caps) > 0., 'positive_original_capacities')
        inverse = [F(float(1/v)) for v in s.group_work_capacity]
        current = np.zeros((N, G))
        bg = parallel[0]
        remaining = F(d.states[bg].remaining_work)
        # Fill helpful raw-action segments in descending L1 saving per measured
        # current kW, under the original background work/rate/bounds.
        order = sorted(range(G), key=lambda g: (coefficients[g]/inverse[g], g))
        for g in order:
            amount = min(F(float(p.compute_actions[g]))/inverse[g], caps[g], remaining)
            bound = float(values['bounds'].ub[(bg*G+g)*H])
            if math.isfinite(bound):
                amount = min(amount, F(bound))
            if coefficients[g]:
                amount = min(amount, resource/coefficients[g])
            current[bg, g] = _down(amount)
            remaining -= F(float(current[bg, g]))
            resource -= coefficients[g]*F(float(current[bg, g]))
        future = np.zeros((N, G))
        # Distinct future groups give an explicit small-job completion subset.
        # Transfer necessary current work from the parallel job, preserving the
        # aggregate measured-power envelope without pinning a task across steps.
        future_groups = sorted(range(G), key=lambda g: (-caps[g], g))[:len(single)]
        for i, future_group in zip(single, future_groups, strict=True):
            limit = min(s.group_work_capacity[future_group],
                        float(values['bounds'].ub[(i*G+future_group)*H+1]))
            need = max(d.states[i].remaining_work-limit, 0.)
            if d.states[i].remaining_work-need > limit:
                need = float(np.nextafter(need, np.inf))
            if need:
                eligible = [g for g in order if current[bg, g] >= need
                            and values['bounds'].ub[(i*G+g)*H] >= need]
                _require(bool(eligible), 'original_mixed_current_transfer_unavailable')
                g = eligible[0]
                current[bg, g] = _down(F(float(current[bg, g]))-F(need))
                current[i, g] = need
            future[i, future_group] = d.states[i].remaining_work-need
        pending = d.states[bg].remaining_work-math.fsum(current[bg])
        _require(pending >= 0., 'negative_original_mixed_pending')
        eligible = [g for g in range(G)
            if F(pending)+sum((F(float(v)) for v in future[:, g]), F()) <= caps[g]
            and pending <= values['bounds'].ub[(bg*G+g)*H+1]]
        _require(bool(eligible), 'original_mixed_future_capacity_unavailable')
        g = min(eligible, key=lambda g: (s.group_power_coeff_kw_per_work[g], g))
        future[bg, g] = pending
        point = np.array(template, copy=True)
        allocation = point[:N*G*H].reshape(N, G, H)
        allocation[:] = 0.
        allocation[:, :, 0], allocation[:, :, 1] = current, future
        point[o['soc']:o['soc']+H+1] = s.soc_kwh
        point[o['charge']:o['discharge']+H] = 0.
        point[mode:mode+H] = 0.
        work = allocation.sum(axis=0)
        pidc = np.asarray(s.planning_forecast.base_idc_power)+np.asarray(
            s.group_power_coeff_kw_per_work)@work
        pv = np.minimum(s.planning_forecast.pv, np.maximum(pidc, 0.))
        wind = np.minimum(s.planning_forecast.wind, np.maximum(pidc-pv, 0.))
        for key, value in (('pidc', pidc), ('pgrid', pidc-pv-wind), ('pv', pv), ('wind', wind),
            ('curtail', np.asarray(s.planning_forecast.pv)
             +np.asarray(s.planning_forecast.wind)-pv-wind)):
            point[o[key]:o[key]+H] = value
        d.fill_witness(point)
        for i, task in enumerate(s.tasks):
            point[business+i] = max(task.remaining_work-math.fsum(allocation[i].ravel()), 0.)
            due = max(0, min(H, task.deadline-s.step))
            point[business+N+i] = max(task.remaining_work-math.fsum(
                allocation[i, :, :due].ravel()), 0.)
        for g in range(G):
            point[deviation+g] = _up(abs(inverse[g]*sum(
                (F(float(v)) for v in current[:, g]), F())-F(float(p.compute_actions[g]))))
        point[storage] = abs(p.storage_action)
        point[storage+1] = 0.  # Original nonnegative terminal-target gap coordinate.
        c = SimpleNamespace(**values, N=N, G=G, H=H)
        certificate, trace = _check_point(c, point)
        _require(all(v == 0. for v in trace[2]), 'full_original_mixed_two_step_ledger')
        objective = sum((F(float(v))*F(float(x)) for v, x in
                         zip(cost, point, strict=True) if v), F())
        return point, {**audit, 'verified': True, 'inventory_gap': 0.,
            'strict_task_execution_verified': True, 'original_certificate': certificate,
            'actual_initial_and_terminal_soc_preserved': True,
            'objective': float(objective), 'objective_upper': _up(objective+F(offset_tolerance))}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return None, {**audit, 'reason': str(error)}
