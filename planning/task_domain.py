"""Closed task-domain relaxation shared by every time-indexed planner.

Strict positive service is an open condition. Binary support/start/finish rows
encode its closure without a made-up service quantum; every accepted original
schedule must additionally pass contracts.task_execution's independent verifier.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from contracts.models import SystemSnapshot
from contracts.task_execution import snapshot_execution_states


class TaskExecutionDomain:
    """Append task coordinates without changing existing physical variable indices."""

    def __init__(self, snapshot: SystemSnapshot, offset: int):
        self.snapshot = snapshot
        self.states = snapshot_execution_states(snapshot)
        self.H = snapshot.planning_horizon_steps
        self.G = len(snapshot.group_work_capacity)
        self.offset = offset
        self.single = [i for i, s in enumerate(self.states)
                       if not s.parallelizable and s.remaining_work > 0.]
        self.continuous = [i for i, s in enumerate(self.states)
                           if not s.interruptible and s.remaining_work > 0.]
        self.continuous_index = {i: j for j, i in enumerate(self.continuous)}
        self.group_index = {i: offset+j*self.H*self.G for j, i in enumerate(self.single)}
        active_offset = offset+len(self.single)*self.H*self.G
        self.active_index = {i: active_offset+j*self.H for j, i in enumerate(self.continuous)}
        self.finished_offset = active_offset+len(self.continuous)*self.H
        self.begun_offset = self.finished_offset+len(self.continuous)*self.H
        self.n_variables = self.begun_offset+len(self.continuous)*self.H

    def group(self, i: int, g: int, k: int) -> int:
        return self.group_index[i]+k*self.G+g

    def active(self, i: int, k: int) -> int:
        return self.active_index[i]+k

    def finished(self, i: int, k: int) -> int:
        return self.finished_offset+self.continuous_index[i]*self.H+k

    def begun(self, i: int, k: int) -> int:
        return self.begun_offset+self.continuous_index[i]*self.H+k

    def configure(self, lb: np.ndarray, ub: np.ndarray, add, a, *, prefix_factory=None) -> None:
        lb[self.offset:self.n_variables] = 0.
        ub[self.offset:self.n_variables] = 1.
        # Keep every historical task and its original allocation coordinates.
        # Exact zero remaining work already forces all service to zero through
        # business balance and nonnegative bounds. State that bound explicitly
        # and eliminate only the now-vacuous group selectors, never positive work.
        for i, state in enumerate(self.states):
            if state.remaining_work == 0.:
                for k in range(self.H):
                    for g in range(self.G):
                        ub[a(i, g, k)] = 0.
        for i in self.single:
            state = self.states[i]
            for k in range(self.H):
                add({self.group(i, g, k): 1. for g in range(self.G)}, -np.inf, 1.,
                    f'task_single_group[{i},{k}]')
                for g in range(self.G):
                    upper = min(state.remaining_work, state.max_rate_work_per_step,
                                self.snapshot.group_work_capacity[g])
                    add({a(i, g, k): 1., self.group(i, g, k): -upper}, -np.inf, 0.,
                        f'task_group_support[{i},{g},{k}]')
        for i in self.continuous:
            state = self.states[i]
            upper = min(state.remaining_work, state.max_rate_work_per_step)
            for k in range(self.H):
                service = {a(i, g, k): 1. for g in range(self.G)}
                add({**service, self.active(i, k): -upper}, -np.inf, 0.,
                    f'task_service_support[{i},{k}]')
                if prefix_factory is None:
                    cumulative = {a(i, g, t): 1. for g in range(self.G) for t in range(k+1)}
                    completion = {**cumulative, self.finished(i, k): -state.remaining_work}
                else:
                    completion = prefix_factory(i, k+1, self.finished(i, k), -state.remaining_work)
                add(completion, 0., np.inf, f'task_finished_implies_complete[{i},{k}]')
                prior = {self.begun(i, k-1): -1.} if k else {}
                started = int(state.start_time is not None) if k == 0 else 0
                add({self.begun(i, k): 1., **prior}, started, np.inf,
                    f'task_begun_monotone[{i},{k}]')
                add({self.begun(i, k): 1., self.active(i, k): -1.}, 0., np.inf,
                    f'task_service_implies_begun[{i},{k}]')
                add({self.begun(i, k): 1., self.active(i, k): -1., **prior},
                    -np.inf, started, f'task_begun_requires_service[{i},{k}]')
                continuity = {self.active(i, k): 1.}
                if k:
                    continuity[self.begun(i, k-1)] = -1.
                    continuity[self.finished(i, k-1)] = 1.
                    add({self.finished(i, k): 1., self.finished(i, k-1): -1.}, 0., np.inf,
                        f'task_finished_monotone[{i},{k}]')
                add(continuity, started, np.inf, f'task_continuity_support[{i},{k}]')

        self.normalize_zero_service_selectors(ub, a)

    def normalize_zero_service_selectors(self, ub: np.ndarray, a) -> None:
        """Choose zero support bits for exactly zero original service bounds.

        Each group bit occurs only in a <=1 sum and its own upper-support row.
        Setting it to zero when service is fixed to zero preserves all projected
        schedules and both objectives. Reapply after any later service tightening.
        """
        for i in self.single:
            for k in range(self.H):
                for g in range(self.G):
                    if ub[a(i, g, k)] == 0.:
                        ub[self.group(i, g, k)] = 0.

    def normalize_required_completion_tail(
        self, lb: np.ndarray, ub: np.ndarray, a, *, completion_steps: dict[int, int]
    ) -> None:
        """Choose tail bits after an original full-completion prefix requirement.

        The caller must already require all work by the supplied cutoff. Its
        original prefix row permits finished=1 there; positive total service
        forces begun=1. With no later service, active=0 and those tail flags
        satisfy every unchanged continuity row. No soft deadline is promoted.
        Validate every supplied tail before mutating any auxiliary bounds.
        """
        for i, due in completion_steps.items():
            if (type(i) is not int or i not in self.continuous_index
                    or type(due) is not int or not 1 <= due <= self.H):
                raise ValueError('invalid required completion cutoff')
            if any(lb[a(i, g, k)] != 0. or ub[a(i, g, k)] != 0.
                   for k in range(due, self.H) for g in range(self.G)):
                raise ValueError('required completion tail must have exact zero service bounds')
        for i, due in completion_steps.items():
            for k in range(due - 1, self.H):
                lb[self.finished(i, k)] = ub[self.finished(i, k)] = 1.
                lb[self.begun(i, k)] = ub[self.begun(i, k)] = 1.
            for k in range(due, self.H):
                ub[self.active(i, k)] = 0.

    def strengthen_current_group_domain(
        self, lb: np.ndarray, ub: np.ndarray, add, a, *, total_lower, task_lower
    ) -> dict:
        """Add integer implications of existing current-service rows only.

        The caller supplies its already encoded total/prefix lower bounds. Core
        business/rate/capacity and binary single-group support rows must exist.
        Propagate certificate uncertainty conservatively for derived cuts only;
        original rows, physical quantities and certification tolerances stay put.
        """
        from planning.certificates import PRIMAL_WITNESS_TOLERANCE

        count = len(self.states)
        requirements = np.asarray(task_lower)
        floor = np.asarray(total_lower)
        capacity = np.asarray(self.snapshot.group_work_capacity)
        current = [a(i, g, 0) for i in range(count) for g in range(self.G)]
        if (requirements.shape != (count,) or floor.ndim != 0
                or requirements.dtype.kind not in 'iuf' or floor.dtype.kind not in 'iuf'
                or not np.all(np.isfinite(requirements)) or not np.isfinite(floor)
                or np.any(requirements < 0.) or floor < 0.
                or capacity.shape != (self.G,) or not np.all(np.isfinite(capacity))
                or np.any(capacity < 0.) or lb.shape != (self.n_variables,)
                or ub.shape != lb.shape or np.any(lb[current] != 0.)
                or np.any(np.isnan(ub[current])) or np.any(ub[current] < 0.)):
            raise ValueError('invalid current service domain requirements or bounds')
        def f(value):
            return Fraction(float(value))
        total = f(total_lower)
        caps = [f(value) for value in capacity]
        # Bound row-accumulation noise with the declared window/work scales.
        # This envelope only suppresses uncertain pruning; it never changes an
        # original constraint or makes an uncertified candidate executable.
        scale = (Fraction(1) + abs(total) + sum(caps, Fraction(0))
                 + 2 * (self.H + 1) * sum(
                     (max(f(s.remaining_work), f(s.max_rate_work_per_step))
                      for s in self.states), Fraction(0))
                 + sum((abs(f(value)) for value in requirements), Fraction(0)))
        terms = max(count * self.G + 1, self.H * self.G + 1, self.G + 1)
        uncertainty = (f(PRIMAL_WITNESS_TOLERANCE)
                       + 4 * terms * f(np.finfo(np.float64).eps) * scale)
        group_upper = []
        upper = []
        zero_current = np.all(ub[current].reshape(count, self.G) == 0., axis=1)
        for i, state in enumerate(self.states):
            work, rate = f(state.remaining_work), f(state.max_rate_work_per_step)
            if work == 0 and rate >= 0 and zero_current[i] and uncertainty >= 0:
                # Exact substitution in the original inference: every group
                # limit is0; min(cap+count*u, 0+u)=u since cap>=0,count>=1,u>=0.
                # Keep this task in every subsequent upper/lower/proof entry.
                group_upper.append([Fraction(0)]*self.G)
                upper.append(min(((self.H-1)*self.G+2)*uncertainty,
                                 rate+uncertainty, self.G*uncertainty))
                continue
            limits, bound_sum = [], Fraction(0)
            for g, cap in enumerate(caps):
                limit = min(work, rate, cap)
                relaxed = cap + count * uncertainty
                if np.isfinite(ub[a(i, g, 0)]):
                    bound = f(ub[a(i, g, 0)])
                    limit = min(limit, bound)
                    relaxed = min(relaxed, bound + uncertainty)
                limits.append(limit)
                bound_sum += relaxed
            group_upper.append(limits)
            business = work + ((self.H - 1) * self.G + 2) * uncertainty
            maximum = min(business, rate + uncertainty, bound_sum)
            if i in self.group_index:
                maximum = min(maximum, max(limits, default=Fraction(0))
                              + self.G * uncertainty)
            upper.append(maximum)
        upper_sum = sum(upper, Fraction(0))
        lower = [max(Fraction(0), f(requirements[i]) - uncertainty,
                     total - uncertainty - (upper_sum - upper[i]))
                 for i in range(count)]
        pruned = [(i, g) for i in self.single for g in range(self.G)
                  if lower[i] > group_upper[i][g] + self.G * uncertainty]
        removed = set(pruned)
        conflicts = []
        for g, cap in enumerate(caps):
            available = [i for i in self.single if (i, g) not in removed]
            margin = (count + 2 * self.G - 3) * uncertainty
            for pos, i in enumerate(available):
                for j in available[pos + 1:]:
                    if lower[i] + lower[j] > cap + margin:
                        conflicts.append((i, j, g))
        # All validation and exact inference finish before any mutation.
        for i, g in pruned:
            ub[a(i, g, 0)] = ub[self.group(i, g, 0)] = 0.
        for i, j, g in conflicts:
            add({self.group(i, g, 0): 1., self.group(j, g, 0): 1.}, -np.inf, 1.,
                f'task_current_group_conflict[{i},{j},{g}]')
        def encode(value):
            return [value.numerator, value.denominator]
        return {
            'version': 'current-service-implied-group-domain-v1',
            'original_witness_tolerance': PRIMAL_WITNESS_TOLERANCE,
            'derivation_uncertainty': encode(uncertainty),
            'uncertainty_relaxes_original_constraints': False,
            'original_row_bounds_unchanged': True,
            'total_lower': encode(total), 'task_upper': [encode(v) for v in upper],
            'task_lower': [encode(v) for v in lower],
            'pruned_current_groups': [list(value) for value in pruned],
            'pairwise_group_conflicts': [list(value) for value in conflicts],
        }

    def fill_witness(self, x: np.ndarray) -> None:
        """Set auxiliary bits for an existing matrix; never modify task service."""
        x[self.offset:self.n_variables] = 0.
        for i in self.single:
            for k in range(self.H):
                for g in range(self.G):
                    x[self.group(i, g, k)] = int(x[(i*self.G+g)*self.H+k] > 0.)
        for i in self.continuous:
            state = self.states[i]
            remaining, begun = state.remaining_work, state.start_time is not None
            for k in range(self.H):
                amount = math.fsum(float(x[(i*self.G+g)*self.H+k]) for g in range(self.G))
                required = begun and remaining > 0.
                remaining -= amount
                begun = begun or amount > 0.
                # At a closure point this bit can be 1 with zero service.
                # The independent original-schedule check must reject that point.
                x[self.active(i, k)] = int(amount > 0. or required)
                x[self.finished(i, k)] = int(remaining == 0.)
                x[self.begun(i, k)] = int(begun)
