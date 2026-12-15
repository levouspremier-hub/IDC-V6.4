"""Necessary integer start covers checked against complete original row premises."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

import numpy as np

from contracts.task_execution import snapshot_execution_states
from planning.task_domain import TaskExecutionDomain

TWO_STEP_START_COVER_VERSION = 'verified-original-two-step-start-covers-v1'


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified_two_step_start_covers(
    *, snapshot, task_domain, matrix, row_names, row_lower, row_upper, bounds, integrality,
):
    """Emit native-only integer implications, without editing any original arrays.

    For a checked equal-work cohort required to finish by the end of step1,
    active[0]=0 implies zero current service. Nonnegative service, a complete
    prefix requirement, and binary single-group support then force at least W
    service in one next-step group. At most floor(cap[g]/W) such inactive jobs
    fit in that group. Consequently at least N-sum(floor(cap/W)) cohort jobs
    are active now. Each inactive job also needs an eligible future group.

    This is an implication of the represented exact original integer model,
    including its zero-service ghost flags. It is not a primal certificate,
    optimality claim, task-rate quantum, or permission to execute a relaxed point.
    Unsupported or malformed premises return no cuts and no feasibility verdict.
    """
    audit = dict(version=TWO_STEP_START_COVER_VERSION, verified=False, native_only=True,
                 feasibility_claimed=False, optimality_claimed=False, native_extra_rows=0)
    try:
        d, s = task_domain, snapshot
        _require(isinstance(d, TaskExecutionDomain) and d.snapshot is s,
                 'original_task_domain_required')
        N, G, H = len(s.tasks), len(s.group_work_capacity), s.planning_horizon_steps
        _require(1 <= N <= 128 and 1 <= G <= 32 and 2 <= H <= 96
                 and d.H == H and d.G == G and d.states == snapshot_execution_states(s),
                 'original_current_task_geometry')
        lo, hi = np.asarray(row_lower), np.asarray(row_upper)
        lower, upper = np.asarray(bounds.lb), np.asarray(bounds.ub)
        integer = np.asarray(integrality)
        _require(lower.shape == upper.shape == integer.shape == (d.n_variables,)
                 and matrix.shape == (len(row_names), d.n_variables)
                 and lo.shape == hi.shape == (len(row_names),)
                 and all(v.dtype == np.float64 for v in (lo, hi, lower, upper, matrix.data))
                 and matrix.has_canonical_format and np.isfinite(matrix.data).all()
                 and not any(np.isnan(v).any() for v in (lo, hi, lower, upper))
                 and np.all(lower <= upper) and np.all(lo <= hi)
                 and np.all(lower[:N*G*H] >= 0.), 'original_numeric_domain')
        caps = [Fraction(float(v)) for v in s.group_work_capacity]
        _require(all(v > 0 for v in caps), 'positive_original_capacities')
        index = {name: r for r, name in enumerate(row_names)}
        _require(len(index) == len(row_names), 'unique_original_row_names')
        cohort_groups = defaultdict(list)
        for i, state in enumerate(d.states):
            if (state.remaining_work > 0. and not state.parallelizable
                    and not state.interruptible and state.start_time is None
                    and s.tasks[i].deadline == s.step+2):
                cohort_groups[state.remaining_work].append(i)
        cohorts = {work: jobs for work, jobs in cohort_groups.items() if len(jobs) >= 2}
        _require(cohorts, 'unsupported_two_step_equal_work_cohort')
        checked = set()

        def a(i, g, k):
            return (i*G+g)*H+k

        def row(name, expected, row_lo, row_hi):
            r = index[name]
            actual = matrix.getrow(r)
            encoded = {int(c): float(v) for c, v in zip(actual.indices, actual.data, strict=True)
                       if v}
            _require(encoded == {c: v for c, v in expected.items() if v}
                     and lo[r] == row_lo and hi[r] == row_hi, name)
            checked.add(r)

        for g in range(G):
            row(f'group_capacity[{g},1]', {a(i, g, 1): 1. for i in range(N)},
                -np.inf, s.group_work_capacity[g])
        cuts, records = [], []
        for work, jobs in sorted(cohorts.items()):
            W = Fraction(float(work))
            eligible = [g for g, cap in enumerate(caps) if cap >= W]
            maximum_inactive = sum(int(cap//W) for cap in caps)
            for i in jobs:
                _require(i in d.single and i in d.continuous, 'original_cohort_selectors')
                active = d.active(i, 0)
                _require(integer[active] == 1 and 0. <= lower[active] <= upper[active] <= 1.,
                         'original_binary_active')
                row(f'task_service_support[{i},0]',
                    {**{a(i, g, 0): 1. for g in range(G)},
                     active: -min(work, d.states[i].max_rate_work_per_step)}, -np.inf, 0.)
                # Equality to W is checked; deadline metadata alone is insufficient.
                row(f'known_service_progress_bounds[{i},1]',
                    {a(i, g, k): 1. for g in range(G) for k in range(2)}, work, work)
                row(f'task_single_group[{i},1]',
                    {d.group(i, g, 1): 1. for g in range(G)}, -np.inf, 1.)
                for g in range(G):
                    selector = d.group(i, g, 1)
                    _require(integer[selector] == 1
                             and 0. <= lower[selector] <= upper[selector] <= 1.,
                             'original_binary_future_selector')
                    row(f'task_group_support[{i},{g},1]',
                        {a(i, g, 1): 1., selector: -min(work,
                            d.states[i].max_rate_work_per_step, s.group_work_capacity[g])},
                        -np.inf, 0.)
                cuts.append(dict(row={active: -1., **{
                    d.group(i, g, 1): -1. for g in eligible}}, row_upper=-1.))
                # An inactive job cannot select an insufficient future group,
                # even as a ghost bit: the <=1 row reserves its sole eligible bit.
                cuts.extend(dict(row={d.group(i, g, 1): 1., active: -1.}, row_upper=0.)
                            for g in range(G) if g not in eligible)
            minimum_active = max(len(jobs)-maximum_inactive, 0)
            if minimum_active:
                cuts.append(dict(row={d.active(i, 0): -1. for i in jobs},
                                 row_upper=-float(minimum_active)))
            records.append(dict(tasks=jobs, work=work, eligible_future_groups=eligible,
                max_inactive_current=maximum_inactive, min_active_current=minimum_active))
        return cuts, {**audit, 'verified': True, 'cohorts': records,
            'checked_original_rows': len(checked), 'native_extra_rows': len(cuts),
            'original_complete_certificate_required': True, 'original_model_unchanged': True,
            'capacity_arithmetic': 'exact_rational_from_original_binary64',
            'zero_service_ghost_active_and_group_flags_preserved': True}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError,
            OverflowError, ZeroDivisionError) as error:
        return [], {**audit, 'reason': str(error)}
