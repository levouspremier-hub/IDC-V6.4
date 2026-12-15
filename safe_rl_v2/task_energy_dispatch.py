"""Task-side placement and safe deferral on top of the enabled solar allocation model."""

import torch

from safe_rl_v2.guarded_task_shift import GuardedTaskShift
from safe_rl_v2.solar_allocation import EPS, SolarAllocationPolicy, current_service

SCHEMA = "pv60-task-energy-dispatch-v1"


class TaskEnergyDispatch(SolarAllocationPolicy):
    def __init__(self):
        super().__init__(preview_current=True, solar_follow=True)
        self.skip_extra_step = None
        self.register_buffer("task_energy_setting", torch.zeros(2, dtype=torch.int64))

    @property
    def extra_group_swaps(self):
        return int(self.task_energy_setting[0])

    def schedule_task(self, env, state, command, order, bounds):
        detail, order, wait = super().schedule_task(env, state, command, order, bounds)
        quota = int(self.task_energy_setting[1])
        if (
            not quota
            or env.task_step == self.skip_extra_step
            or detail.get("allocation")
            or detail["action"] == "advance"
        ):
            return detail, order, wait
        protected = set(wait or ())
        protected.update(
            str(t.task_id)
            for t in env.candidates()
            if t.profile_key == "model_training" and t.start_time is not None
        )
        extra = GuardedTaskShift.extra_waits(env, command, bounds, protected, quota, 1)
        if not extra:
            return detail, order, wait
        later = frozenset(set(wait or ()) | set(extra))
        before = current_service(env, command, bounds, order, wait, extra[0], False)
        after = current_service(env, command, bounds, order, later, extra[0], False)
        if before is None or after is None:
            return detail, order, wait
        # PV directly used on site offsets imports. Keep the inherited storage command.
        saving = (before["site"] - before["direct"]) - (after["site"] - after["direct"])
        if saving <= EPS or before["work"] - after["work"] <= EPS:
            return detail, order, wait
        return (
            dict(detail, extra_ids=extra, preview_work_out=before["work"] - after["work"]),
            order,
            later,
        )


METERED_SCHEMA = "pv60-task-energy-metered-solar-v1"


class MeteredTaskEnergyDispatch(TaskEnergyDispatch):
    """Phase 40 task policy with renewable-aware settlement after actual task execution."""

    metered_solar_settlement = True
