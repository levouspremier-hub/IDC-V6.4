"""Construct real future completion for a rejected zero-service active schedule.

This is a new primal proposal, not a tolerance or a model relaxation. Only the
primary stage uses it: current service/power/storage and its objective stay fixed.
The caller must recertify every original row, bound, task and primary objective.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from contracts.task_execution import validate_task_execution_schedule

FUTURE_SERVICE_WITNESS_VERSION = 'same-current-real-future-completion-v1'


def construct_future_service_witness(snapshot, x, lb, ub, *, task_domain):
    """Move a task's complete pending work to its first future service gap.

    Never add epsilon service. A whole remaining task must fit one actual group
    and rate at that gap; otherwise this bounded constructor is unavailable.
    Other task allocations, current service/power and primary objective coordinates,
    and the entire SOC/storage trajectory remain unchanged. Future energy and task
    auxiliaries are derived from the schedule, then independently certified by the caller.
    """
    audit = dict(version=FUTURE_SERVICE_WITNESS_VERSION, changes=[], verified=False)
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)

        d, raw = task_domain, np.asarray(x)
        lower, upper = np.asarray(lb), np.asarray(ub)
        require(d.snapshot is snapshot and raw.dtype == np.float64
                and raw.shape == lower.shape == upper.shape == (d.n_variables,)
                and np.isfinite(raw).all(), 'original_future_service_domain')
        N, G, H = len(d.states), d.G, d.H
        size = N*G*H
        point = raw.copy()
        allocation = point[:size].reshape(N, G, H)
        require(np.all(allocation >= 0.), 'negative_original_service')
        business = size+8*H+1
        for i in d.continuous:
            state = d.states[i]
            pending, begun = state.remaining_work, state.start_time is not None
            for k in range(H):
                amount = math.fsum(float(v) for v in allocation[i, :, k])
                require(amount <= min(pending, state.max_rate_work_per_step),
                        'invalid_original_service_prefix')
                if amount == 0. and begun and pending > 0.:
                    require(k > 0 and pending <= state.max_rate_work_per_step,
                            'unsupported_current_or_multistep_gap')
                    require(raw[business+i] == 0., 'original_complete_business_required')
                    groups = sorted(range(G), key=lambda g: (
                        snapshot.group_power_coeff_kw_per_work[g], g))
                    chosen = None
                    for g in groups:
                        c = (i*G+g)*H+k
                        used = sum((Fraction(float(allocation[j, g, k]))
                                    for j in range(N) if j != i), Fraction())
                        if (lower[c] <= pending <= upper[c]
                                and used+Fraction(pending)
                                <= Fraction(float(snapshot.group_work_capacity[g]))):
                            chosen = g
                            break
                    require(chosen is not None, 'no_exact_capacity_for_complete_pending_work')
                    old_future = math.fsum(float(v) for v in allocation[i, :, k:].ravel())
                    allocation[i, :, k:] = 0.
                    allocation[i, chosen, k] = pending
                    audit['changes'].append(dict(task_id=state.task_id,
                        step=snapshot.step+k, group=chosen, actual_pending_work=pending,
                        previous_future_nominal_work=old_future,
                        actual_remaining_after_service=pending-pending))
                    break
                after = pending-amount
                require(amount == 0. or after != pending, 'no_actual_prefix_debit')
                pending, begun = after, begun or amount > 0.
        if not audit['changes']:
            return None, audit
        trace = validate_task_execution_schedule(d.states, allocation.transpose(2, 0, 1),
            step=snapshot.step, horizon_steps=H, n_groups=G,
            semantics_version=snapshot.task_execution_semantics_version)
        require(all(value == 0. for value in trace[-1]), 'unfinished_original_work')
        for g in range(G):
            for k in range(H):
                require(sum((Fraction(float(v)) for v in allocation[:, g, k]), Fraction())
                        <= Fraction(float(snapshot.group_work_capacity[g])), 'exact_group_capacity')
        offsets = {name: size+j*H for j, name in enumerate(
            ('pidc', 'pgrid', 'pv', 'wind', 'curtail', 'charge', 'discharge', 'soc'))}
        pf = snapshot.planning_forecast
        for k in range(1, H):
            power = float(pf.base_idc_power[k])+math.fsum(
                float(snapshot.group_power_coeff_kw_per_work[g])*math.fsum(
                    float(v) for v in allocation[:, g, k]) for g in range(G))
            demand = power+point[offsets['charge']+k]-point[offsets['discharge']+k]
            pv = min(float(pf.pv[k]), max(demand, 0.))
            wind = min(float(pf.wind[k]), max(demand-pv, 0.))
            for name, value in (('pidc', power), ('pgrid', demand-pv-wind), ('pv', pv),
                                ('wind', wind), ('curtail', pf.pv[k]+pf.wind[k]-pv-wind)):
                point[offsets[name]+k] = value
        for i, state in enumerate(d.states):
            point[business+i] = state.remaining_work-math.fsum(allocation[i].ravel())
            due = max(0, min(H, snapshot.tasks[i].deadline-snapshot.step))
            point[business+N+i] = max(
                state.remaining_work-math.fsum(allocation[i, :, :due].ravel()), 0.)
        d.fill_witness(point)
        require(np.array_equal(allocation[:, :, 0], raw[:size].reshape(N, G, H)[:, :, 0]),
                'current_service_changed')
        require(np.all(point >= lower) and np.all(point <= upper), 'exact_original_bounds')
        return point, {**audit, 'strict_task_schedule_passed': True,
                       'original_full_model_certificate_required': True}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}
