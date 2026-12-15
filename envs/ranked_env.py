"""Solver-free execution. Only currently visible, unfinished tasks can be ranked."""

import numpy as np

from envs.idc_price_env import IDCPriceEnv20D
from idc_model.allocation import execution_deadline_work, execution_order


class RankedEnv(IDCPriceEnv20D):
    energy_placement = True
    task_day_start = 0

    @property
    def task_step(self):
        return self.task_day_start + self.current_step

    def _prepare_task_execution(
        self, planned_capacity_vec, unconstrained_capacity_vec, current_time, *, task_dispatch=None
    ):
        prepared = super()._prepare_task_execution(
            planned_capacity_vec,
            unconstrained_capacity_vec,
            current_time,
            task_dispatch=task_dispatch,
        )
        chooser = getattr(self, "choose_optional_service", None)
        metered_chooser = getattr(self, "choose_metered_service", None)
        if chooser is not None or metered_chooser is not None:
            from math import fsum
            from contracts.task_execution import TASK_EXECUTION_SEMANTICS_VERSION, execution_state_from_task
            from idc_model.allocation import allocate_execution_tasks

            if task_dispatch is not None or execution_deadline_work.get() is None:
                raise ValueError("direct service needs a single active deadline ledger")
            tasks = prepared[0]
            states = [execution_state_from_task(t, step=current_time) for t in tasks]
            rows = [dict(task_id=s.task_id, remaining_work=s.remaining_work,
                         max_rate=s.max_rate_work_per_step) for s in states]
            allocation = allocate_execution_tasks(
                rows, planned_capacity_vec, states=states, step=current_time,
                semantics_version=TASK_EXECUTION_SEMANTICS_VERSION, choose_service=chooser,
                choose_metered_service=metered_chooser)
            occupied = fsum(fsum(row) for row in allocation.matrix)
            prepared = tasks, allocation, occupied, occupied
        if (
            execution_deadline_work.get() is None
            or not self.energy_placement
            or task_dispatch is not None
        ):
            return prepared
        from envs.ranked_group_power import efficient_placement

        tasks, allocation, unconstrained, feasible = prepared
        placement = efficient_placement(
            self, allocation, planned_capacity_vec, current_time - self.task_day_start
        )
        budget = getattr(getattr(self, "policy", None), "extra_group_swaps", 0)
        for _ in range(budget):
            if placement is allocation:
                break
            allocation = placement
            placement = efficient_placement(
                self, allocation, planned_capacity_vec, current_time - self.task_day_start
            )
        strategy = getattr(getattr(self, "policy", None), "placement", None)
        if strategy and strategy(self, current_time - self.task_day_start)[0]:
            from envs.ranked_group_power import compact_placement

            placement = compact_placement(
                self, placement, planned_capacity_vec, current_time - self.task_day_start
            )
        relocate = getattr(getattr(self, "policy", None), "place_purchased_work", None)
        if relocate is not None:
            placement, issued = relocate(self, placement, tasks, planned_capacity_vec)
            if issued is not planned_capacity_vec:
                # The projected vector is private to this step and consumed by execution.
                planned_capacity_vec[:] = issued
        return tasks, placement, unconstrained, feasible

    def candidates(self):
        return sorted(
            (
                t
                for t in self.tasks
                if t.arrival_time <= self.task_step
                and t.status not in ("finished", "failed")
                and not t.is_finished
            ),
            key=lambda t: str(t.task_id),
        )

    def step(self, action, *, task_order=None, deadline_work=None, deadline_useful_work=None, pv_charge_limit_kw=None, metered_soc_ceiling_kwh=None):
        tasks = self.candidates()
        ids = tuple(str(t.task_id) for t in tasks)
        if task_order is not None and (len(task_order) != len(ids) or set(task_order) != set(ids)):
            raise ValueError("task_order must contain all and only active tasks")
        before = [t.remaining_work for t in tasks]
        if deadline_work is not None and any(
            k not in ids or not np.isfinite(v) or v <= 0 for k, v in deadline_work.items()
        ):
            raise ValueError("invalid visible deadline reservation")
        token = execution_order.set(task_order)
        reservation_token = execution_deadline_work.set(deadline_work)
        try:
            obs, reward, done, truncated, info = super().step(
                action, pv_charge_limit_kw=pv_charge_limit_kw,
                metered_soc_ceiling_kwh=metered_soc_ceiling_kwh,
            )
        finally:
            execution_deadline_work.reset(reservation_token)
            execution_order.reset(token)
        info["task_order"] = task_order
        info["served_task_work"] = {
            i: w - t.remaining_work
            for i, w, t in zip(ids, before, tasks, strict=True)
            if w > t.remaining_work
        }
        # Expose actual (including physically infeasible) reservation deficits.
        # Do not silently equate a planning minimum with executed useful work.
        info["deadline_reservation_shortfall"] = {
            key: need - info["served_task_work"].get(key, 0.0)
            for key, need in ((deadline_work if deadline_useful_work is None else deadline_useful_work) or {}).items()
            if need > info["served_task_work"].get(key, 0.0)
        }
        info["actual_action"] = np.r_[
            self._loads_from_group_completion(info["completed_work_by_group"])
            / self.max_task_load_per_server,
            info["bess_discharge_power_kW"] / self.bess_discharge_power_max_kW
            - info["bess_charge_power_kW"] / self.bess_charge_power_max_kW,
        ]
        return obs, reward, done, truncated, info
