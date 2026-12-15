"""Construct actual task-tail service; never clear an execution ledger by tolerance."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from contracts.task_execution import (
    TASK_EXECUTION_SEMANTICS_VERSION,
    snapshot_execution_states,
    validate_task_execution_schedule,
)
from planning.certificates import PRIMAL_WITNESS_TOLERANCE

TASK_LEDGER_WITNESS_VERSION = 'declared-completion-actual-tail-v3'
ZERO_SUPPORTED_COMPLETION_VERSION = 'original-zero-support-joint-complete-business-work-v4'
GROUP_CAPACITY_WITNESS_VERSION = 'original-exact-capacity-complete-pending-work-construction-v2'


def normalize_group_capacity(snapshot, x, lb, ub, *, task_domain, original_task_rows):
    """Propose a nearby strictly capacitated schedule on unchanged positive support.

    A small represented excess selects a construction; it never authorizes an
    excess. Reduce one positive debit to exact remaining group capacity, then
    deliver that task's complete actual pending work at its existing final
    positive step. Original business/capacity rows, variable bounds and every
    strict ledger/rate/history check are required. No work or support is erased.
    The caller recertifies the complete original model and objective afterward.
    """
    audit = dict(version=GROUP_CAPACITY_WITNESS_VERSION, changes=[])
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)

        d, raw = task_domain, np.asarray(x)
        lower, upper = np.asarray(lb), np.asarray(ub)
        require(d is not None and d.snapshot is snapshot and raw.ndim == 1
                and raw.size == d.n_variables and raw.dtype == np.float64
                and lower.shape == upper.shape == raw.shape and np.isfinite(raw).all()
                and not np.isnan(lower).any() and not np.isnan(upper).any()
                and np.all(lower <= upper),
                'original_capacity_construction_domain')
        H, G, N = d.H, d.G, len(d.states)
        size = N*G*H
        candidate = raw.copy()
        schedule = candidate[:size].reshape(N, G, H).transpose(2, 0, 1)
        trace = validate_task_execution_schedule(d.states, schedule, step=snapshot.step,
            horizon_steps=H, n_groups=G, semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
        rows, names, lo, hi = (original_task_rows[k] for k in ('rows', 'names', 'lower', 'upper'))
        require(len(rows) == len(names) == len(lo) == len(hi)
                and len(set(names)) == len(names), 'original_capacity_rows')
        index = {name: r for r, name in enumerate(names)}

        def capacity(g, k):
            r = index[f'group_capacity[{g},{k}]']
            cap = float(snapshot.group_work_capacity[g])
            require(rows[r] == {(i*G+g)*H+k: 1. for i in range(N)}
                    and np.isneginf(lo[r]) and hi[r] == cap and math.isfinite(cap) and cap > 0.,
                    'original_exact_group_capacity_row')
            return Fraction(cap)

        for k, g in np.argwhere(np.any(schedule > 0., axis=1)):
            k, g = int(k), int(g)
            cap = capacity(g, k)
            used = sum((Fraction(float(v)) for v in schedule[k, :, g]), Fraction())
            if used <= cap:
                continue
            spacing = float(np.spacing(max(float(cap), 1.)))
            proposal_allowance = max(8.*spacing, PRIMAL_WITNESS_TOLERANCE)
            # This only selects a nearby construction attempt. Every returned
            # group is still checked against the exact original rational cap.
            require(used-cap <= Fraction(proposal_allowance),
                    'outside_nearby_capacity_construction')
            constructed = False
            for i in np.flatnonzero(schedule[k, :, g] > 0.):
                i = int(i)
                if i not in d.single or trace[-1][i] != 0.:
                    continue
                positive = np.flatnonzero(np.any(schedule[:, i, :] > 0., axis=1))
                last = int(positive[-1])
                if last <= k or np.count_nonzero(schedule[last, i] > 0.) != 1:
                    continue
                columns = list(range(i*G*H, (i+1)*G*H))
                r = index[f'business_balance[{i}]']
                extra = set(rows[r])-set(columns)
                require(len(extra) == 1, 'original_complete_capacity_business')
                business = extra.pop()
                require(rows[r] == {business: 1., **{c: 1. for c in columns}}
                        and lo[r] == hi[r] == d.states[i].remaining_work
                        and lower[business] >= 0. and raw[business] == 0.,
                        'original_complete_capacity_business')
                available = cap-sum((Fraction(float(schedule[k, j, g]))
                    for j in range(N) if j != i), Fraction())
                current = float(available)
                if Fraction(current) > available:
                    current = float(np.nextafter(current, -np.inf))
                c = (i*G+g)*H+k
                if not (0. < current < candidate[c] and lower[c] <= current <= upper[c]):
                    continue
                trial = candidate.copy()
                allocation = trial[:size].reshape(N, G, H).transpose(2, 0, 1)
                allocation[k, i, g] = current
                remaining = d.states[i].remaining_work
                for prior in range(last):
                    remaining -= math.fsum(float(v) for v in allocation[prior, i])
                future_group = int(np.flatnonzero(allocation[last, i] > 0.)[0])
                tail = (i*G+future_group)*H+last
                if not (remaining > 0. and lower[tail] <= remaining <= upper[tail]):
                    continue
                allocation[last, i, future_group] = remaining
                future_used = sum((Fraction(float(v)) for v in allocation[last, :, future_group]),
                                  Fraction())
                if (future_used > capacity(future_group, last)
                        or math.fsum(float(v) for v in allocation[:, i].ravel())
                        != d.states[i].remaining_work):
                    continue
                try:
                    checked = validate_task_execution_schedule(d.states, allocation,
                        step=snapshot.step, horizon_steps=H, n_groups=G,
                        semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
                except ValueError:
                    continue
                if checked[-1][i] != 0. or np.any(trial < lower) or np.any(trial > upper):
                    continue
                audit['changes'].append(dict(task_id=d.states[i].task_id, group=g,
                    step=snapshot.step+k, current_coordinate=c, old_current=float(candidate[c]),
                    new_current=current, tail_coordinate=tail, old_tail=float(candidate[tail]),
                    new_tail=remaining, actual_final_remaining=checked[-1][i],
                    original_capacity_excess=float(used-cap),
                    proposal_allowance=proposal_allowance))
                candidate = trial
                schedule = candidate[:size].reshape(N, G, H).transpose(2, 0, 1)
                constructed = True
                break
            require(constructed, 'no_complete_exact_capacity_construction')
        for k, g in np.argwhere(np.any(schedule > 0., axis=1)):
            require(sum((Fraction(float(v)) for v in schedule[k, :, g]), Fraction())
                    <= capacity(int(g), int(k)), 'unresolved_exact_group_capacity')
        return (candidate if audit['changes'] else None), audit
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def _construct_task_completion(snapshot, x, lb, ub, *, task_domain=None,
                               complete_business_tasks=()):
    """Propose a copied witness whose last debit actually completes nominal work.

    Completion follows an original nominal total, a native finished binary, or
    a process-local set of already verified original zero-business-gap rows.
    A short total without an original completion claim stays short.
    Only an already positive final coordinate may change. Exact variable bounds,
    task rate and the original complete work are required. This PRIVATE proposal
    can still contain a preexisting capacity excess; it is never executable.
    Public callers and the joint constructor check all exact capacities before
    returning, then every original row/objective/transition is recertified.
    """
    audit = {'version': TASK_LEDGER_WITNESS_VERSION, 'changes': []}
    states = snapshot_execution_states(snapshot)
    raw = np.asarray(x)
    lower, upper = np.asarray(lb), np.asarray(ub)
    H, G = snapshot.planning_horizon_steps, len(snapshot.group_work_capacity)
    size = len(states) * G * H
    if (raw.ndim != 1 or raw.size < size or raw.dtype.kind not in 'fi'
            or lower.shape != raw.shape or upper.shape != raw.shape
            or not np.isfinite(raw).all() or np.any(raw[:size] < 0.)):
        return None, {**audit, 'reason': 'invalid_original_allocation'}
    candidate = np.array(raw, dtype=np.float64, copy=True)
    if task_domain is not None and (
            task_domain.snapshot is not snapshot or task_domain.n_variables != raw.size):
        return None, {**audit, 'reason': 'mismatched_original_task_domain'}
    allocation = candidate[:size].reshape(len(states), G, H).transpose(2, 0, 1)
    for i, state in enumerate(states):
        rows = allocation[:, i, :]
        if state.remaining_work == 0.:
            continue
        if not state.parallelizable and np.any(np.count_nonzero(rows > 0., axis=1) > 1):
            continue
        positive = np.flatnonzero(np.any(rows > 0., axis=1))
        if not positive.size:
            continue
        last = int(positive[-1])
        nominal = math.fsum(float(v) for v in rows.ravel())
        declared_complete = (
            task_domain is not None and i in task_domain.continuous
            and candidate[task_domain.finished(i, last)] == 1.
            and all(candidate[task_domain.finished(i, k)] == 0. for k in range(last)))
        business_complete = i in complete_business_tasks
        declared_complete = declared_complete or business_complete
        if nominal < state.remaining_work and not declared_complete:
            continue
        basis = ('original_finished_binary' if nominal < state.remaining_work
                 else 'original_nominal_total_reaches_work')
        if business_complete and nominal < state.remaining_work:
            basis = 'verified_original_zero_business_gap'
        remaining, begun = state.remaining_work, state.start_time is not None
        valid_prefix = True
        for row in rows[:last]:
            amount = math.fsum(float(v) for v in row)
            if (amount > min(remaining, state.max_rate_work_per_step)
                    or (amount == 0. and begun and remaining > 0. and not state.interruptible)
                    or (amount > 0. and remaining - amount == remaining)):
                valid_prefix = False
                break
            remaining -= amount
            begun = begun or amount > 0.
        amount = math.fsum(float(v) for v in rows[last])
        if (not valid_prefix or remaining <= 0. or amount == remaining
                or remaining > state.max_rate_work_per_step):
            continue
        for g in sorted(np.flatnonzero(rows[last] > 0.), key=lambda g: -rows[last, g]):
            coordinate = (i * G + int(g)) * H + last
            old = float(candidate[coordinate])
            others = math.fsum(float(rows[last, j]) for j in range(G) if j != g)
            work = remaining - others
            if not (0. < work and lower[coordinate] <= work <= upper[coordinate]):
                continue
            candidate[coordinate] = work
            capacity = sum((Fraction(float(v)) for v in allocation[last, :, g]), Fraction())
            if (math.fsum(float(v) for v in rows[last]) != remaining
                    or math.fsum(float(v) for v in rows.ravel()) != state.remaining_work
                    or capacity > Fraction(float(snapshot.group_work_capacity[g]))):
                candidate[coordinate] = old
                continue
            audit['changes'].append({
                'task_id': state.task_id, 'step': snapshot.step + last, 'group': int(g),
                'coordinate': coordinate, 'old_work': old, 'new_work': work,
                'old_work_hex': old.hex(), 'new_work_hex': work.hex(),
                'completion_basis': basis, 'original_nominal_work': nominal,
                'actual_remaining_before_tail': remaining,
                'actual_remaining_after_tail': remaining - math.fsum(
                    float(v) for v in rows[last]),
            })
            break
    if audit['changes']:
        if np.any(candidate < lower) or np.any(candidate > upper):
            return None, {**audit, 'reason': 'exact_model_bound_violation'}
    return (candidate if audit['changes'] else None), audit


def normalize_task_completion(snapshot, x, lb, ub, *, task_domain=None):
    """Return a completion candidate only after all original exact capacity checks."""
    candidate, audit = _construct_task_completion(snapshot, x, lb, ub, task_domain=task_domain)
    if candidate is None:
        return None, audit
    H, G = snapshot.planning_horizon_steps, len(snapshot.group_work_capacity)
    allocation = candidate[:len(snapshot.tasks)*G*H].reshape(len(snapshot.tasks), G, H)
    for g in range(G):
        for k in range(H):
            capacity = sum((Fraction(float(v)) for v in allocation[:, g, k] if v > 0.),
                           Fraction())
            if capacity > Fraction(float(snapshot.group_work_capacity[g])):
                return None, {**audit, 'reason': 'exact_group_capacity_violation'}
    return candidate, audit


def normalize_zero_supported_completion(snapshot, x, lb, ub, *, task_domain, original_task_rows):
    """Construct complete work on original positive support, then recertify outside.

    An original a<=U*y row with canonical y=0 and a>=0 implies a=0, for
    either sign of a native numerical residual. A negative tail after enough
    positive work can likewise be replaced by an actual completed schedule.
    For parallel jobs, a negative same-step coordinate may also propose its
    nonnegative boundary when enough positive work already exists. The original
    zero-gap business row and actual full-work debit are still required below;
    any excess positive work is conserved by constructing its final debit.
    Every affected task needs its exact original business balance with zero
    gap; all its work must be truly delivered. Single-coordinate completion
    uses that original work, never a service tolerance. A frozen certificate
    scale only limits when construction is attempted, not acceptance. The
    caller still certifies ALL original rows, objective and task semantics.
    """
    audit = dict(version=ZERO_SUPPORTED_COMPLETION_VERSION, zero_service_construction=[],
                 single_support_completion=[])
    raw, lower, upper = np.asarray(x), np.asarray(lb), np.asarray(ub)
    try:
        def require(condition, reason):
            if not condition:
                raise ValueError(reason)
        require(task_domain is not None and task_domain.snapshot is snapshot
                and raw.ndim == 1 and task_domain.n_variables == raw.size
                and lower.shape == upper.shape == raw.shape and np.isfinite(raw).all(), 'domain')
        rows, names, lo, hi = (original_task_rows[k] for k in ('rows', 'names', 'lower', 'upper'))
        require(len(rows) == len(names) == len(lo) == len(hi)
                and len(set(names)) == len(names), 'original_row_shapes')
        index = {name: j for j, name in enumerate(names)}
        H, G, N = task_domain.H, task_domain.G, len(task_domain.states)
        size = N*G*H
        allocation = raw[:size].reshape(N, G, H)
        candidate = np.array(raw, dtype=np.float64, copy=True)
        affected = set()
        for i, g, k in np.argwhere(allocation != 0.):
            i, g, k = int(i), int(g), int(k)
            c = (i*G+g)*H+k
            state = task_domain.states[i]
            selector = task_domain.group(i, g, k) if i in task_domain.single else None
            if selector is not None and raw[selector] == 0.:
                r = index[f'task_group_support[{i},{g},{k}]']
                maximum = min(state.remaining_work, state.max_rate_work_per_step,
                              snapshot.group_work_capacity[g])
                require(rows[r] == {c: 1., selector: -maximum}
                        and np.isneginf(lo[r]) and hi[r] == 0.
                        and lower[selector] >= 0. and upper[selector] <= 1., 'original_support')
                basis = 'original_zero_group_support'
            elif raw[c] < 0.:
                positive = np.flatnonzero(np.any(allocation[i] > 0., axis=0))
                work = sum((Fraction(float(v)) for v in allocation[i].ravel() if v > 0.),
                           Fraction())
                require(positive.size and (k > positive[-1]
                        or (state.parallelizable and k == positive[-1]))
                        and work >= Fraction(state.remaining_work), 'unproved_completed_tail')
                basis = ('parallel_nonnegative_boundary_with_complete_work'
                         if k <= positive[-1]
                         else 'nonpositive_tail_after_sufficient_positive_work')
            else:
                continue
            require(lower[c] == 0. and abs(raw[c]) <= PRIMAL_WITNESS_TOLERANCE,
                    'outside_original_construction_scale')
            candidate[c] = 0.
            affected.add(i)
            audit['zero_service_construction'].append(dict(
                coordinate=c, old_work=float(raw[c]), new_work=0., basis=basis))
        constructed = bool(affected)
        for i in sorted(affected):
            state = task_domain.states[i]
            columns = list(range(i*G*H, (i+1)*G*H))
            r = index[f'business_balance[{i}]']
            extras = set(rows[r])-set(columns)
            require(len(extras) == 1, 'original_business_columns')
            business = extras.pop()
            require(rows[r] == {business: 1., **{c: 1. for c in columns}}
                    and lo[r] == hi[r] == state.remaining_work
                    and lower[business] >= 0. and raw[business] == 0.
                    and np.all(lower[columns] == 0.), 'original_complete_business')
            positive = np.flatnonzero(candidate[columns] > 0.)
            if i in task_domain.single and positive.size == 1:
                c = columns[int(positive[0])]
                work = state.remaining_work
                require(abs(work-candidate[c]) <= PRIMAL_WITNESS_TOLERANCE
                        and work <= state.max_rate_work_per_step, 'single_complete_work')
                if candidate[c] != work:
                    audit['single_support_completion'].append(dict(
                        coordinate=c, old_work=float(candidate[c]), new_work=work,
                        basis='original_zero_business_gap_single_positive_support'))
                candidate[c] = work
        complete_business_tasks = set()
        audit['complete_business_claims'] = []
        proposed_allocation = candidate[:size].reshape(N, G, H)
        for i, state in enumerate(task_domain.states):
            if state.remaining_work == 0.:
                continue
            nominal = math.fsum(float(v) for v in proposed_allocation[i].ravel())
            shortfall = state.remaining_work-nominal
            if not (0. < shortfall <= PRIMAL_WITNESS_TOLERANCE
                    and np.any(proposed_allocation[i] > 0.)):
                continue
            columns = list(range(i*G*H, (i+1)*G*H))
            r = index[f'business_balance[{i}]']
            extras = set(rows[r])-set(columns)
            require(len(extras) == 1, 'original_complete_business_columns')
            business = extras.pop()
            if raw[business] != 0.:
                continue
            require(rows[r] == {business: 1., **{c: 1. for c in columns}}
                    and lo[r] == hi[r] == state.remaining_work
                    and lower[business] >= 0. and np.all(lower[columns] == 0.),
                    'original_zero_business_completion_claim')
            complete_business_tasks.add(i)
            audit['complete_business_claims'].append(dict(task=i, task_id=state.task_id,
                original_business_row=r, original_remaining_work=state.remaining_work,
                original_nominal_work=nominal, proposed_additional_debit=shortfall))
        tail, tail_audit = _construct_task_completion(
            snapshot, candidate, lower, upper, task_domain=task_domain,
            complete_business_tasks=complete_business_tasks)
        require(not tail_audit.get('reason'), 'actual_tail_construction_failed')
        if tail is not None:
            candidate = tail
            constructed = True
        audit['task_tail'] = tail_audit
        pending_schedule = candidate[:size].reshape(N, G, H).transpose(2, 0, 1)
        capacity_excess = any(
            sum((Fraction(float(v)) for v in pending_schedule[k, :, g]), Fraction())
            > Fraction(float(snapshot.group_work_capacity[g]))
            for k, g in np.argwhere(np.any(pending_schedule > 0., axis=1)))
        capacity, capacity_audit = None, {
            'version': GROUP_CAPACITY_WITNESS_VERSION, 'changes': [],
            'capacity_repair_required': capacity_excess}
        if capacity_excess:
            capacity, capacity_audit = normalize_group_capacity(
                snapshot, candidate, lower, upper, task_domain=task_domain,
                original_task_rows=original_task_rows)
        audit['capacity_after_completion'] = capacity_audit
        require(not capacity_audit.get('reason'), 'joint_exact_capacity_construction_failed')
        if capacity is not None:
            candidate = capacity
            constructed = True
        if not constructed and not complete_business_tasks:
            return None, audit
        require(np.all(candidate >= lower) and np.all(candidate <= upper), 'exact_original_bounds')
        schedule = candidate[:size].reshape(N, G, H).transpose(2, 0, 1)
        trace = validate_task_execution_schedule(task_domain.states, schedule, step=snapshot.step,
            horizon_steps=H, n_groups=G, semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
        require(all(trace[-1][i] == 0. for i in affected | complete_business_tasks),
                'actual_work_not_completed')
        for k, g in np.argwhere(np.any(schedule > 0., axis=1)):
            work = sum((Fraction(float(v)) for v in schedule[k, :, g]), Fraction())
            require(work <= Fraction(float(snapshot.group_work_capacity[g])),
                    'exact_group_capacity')
        return candidate, audit
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}
