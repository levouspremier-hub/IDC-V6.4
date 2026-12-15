"""Task inventory at a completed midnight boundary, using a continuous service clock."""

from copy import deepcopy
from dataclasses import fields
from math import fsum

from contracts.cohorts import COHORT_MODEL_VERSION, CohortMember, validate_live_task_cohorts
from contracts.task_execution import execution_state_from_task
from idc_model.task import Task

PROTOCOL = "continuous-task-queue-v1"
_RUNTIME = (
    "remaining_work",
    "pause_count",
    "resume_count",
    "non_interruptible_interruption_count",
    "last_executed_time",
    "is_paused",
)


def initial_queue(origin):
    return dict(protocol=PROTOCOL, day_index=0, next_origin=origin, tasks=[], miss_ids=[])


def pack(task):
    row = {f.name: deepcopy(getattr(task, f.name)) for f in fields(Task) if f.init}
    row["load_profile"] = task.load_profile.tolist()
    row["cohort"] = task.cohort.model_dump(mode="json") if task.cohort else None
    row.update({name: getattr(task, name) for name in _RUNTIME})
    return row


def unpack(row):
    spec = {f.name: deepcopy(row[f.name]) for f in fields(Task) if f.init}
    if spec["cohort"] is not None:
        spec["cohort"] = CohortMember.model_validate(spec["cohort"])
    task = Task(**spec)
    for name in _RUNTIME:
        setattr(task, name, row[name])
    return task


def open_day(env, queue, dates):
    index = queue["day_index"]
    origin = env.formal_injection.local_origin
    if (
        queue["protocol"] != PROTOCOL
        or type(index) is not int
        or index < 0
        or queue["next_origin"] != origin
        or dates[index % len(dates)] != origin
    ):
        raise ValueError("overnight task queue does not match the next training date")
    carried = [unpack(row) for row in queue["tasks"]]
    start = env.task_day_start
    if any(t.arrival_time >= start or t.status == "not_arrived" for t in carried):
        raise ValueError("unseen arrivals in overnight task queue")
    validate_live_task_cohorts(carried, step=start, task_model_version=COHORT_MODEL_VERSION)
    for task in carried:
        execution_state_from_task(task, step=start)
    env.prior_miss_ids = set(queue["miss_ids"])
    if not env.prior_miss_ids.issubset(t.task_id for t in carried):
        raise ValueError("overnight miss record has no matching task")
    # reset() adds the synthetic opening backlog before calling this hook.
    fresh = [t for t in env.tasks if index == 0 or t.profile_key != "initial_backlog"]
    cycle = index // len(dates)
    for t in fresh:
        t.arrival_time += start
        if cycle:
            t.task_id += cycle << 63
        if t.cohort:
            identity = t.cohort.cohort_id
            t.cohort = t.cohort.model_copy(
                update=dict(
                    arrival_step=t.arrival_time,
                    task_id=str(t.task_id),
                    cohort_id=f"{cycle}/{identity}" if cycle else identity,
                )
            )
    env.tasks = carried + fresh
    env.task_opening_balances = {
        t.task_id: t.remaining_work
        for t in env.tasks
        if t.arrival_time < start or t.profile_key == "initial_backlog"
    }
    env.opening_work = fsum(env.task_opening_balances.values())


def close_day(env, dates):
    end = env.task_step
    if env.current_step != env.horizon:
        raise ValueError("cannot carry tasks across an incomplete day")

    def unit(t):
        return t.cohort.cohort_id if t.cohort else t.task_id

    pending = {unit(t) for t in env.tasks if t.remaining_work > 0 or t.latest_finish_time > end}
    kept = [t for t in env.tasks if unit(t) in pending]
    index = env.task_queue["day_index"] + 1
    misses = env.prior_miss_ids | env.deadline_miss_task_ids
    queue = dict(
        protocol=PROTOCOL,
        day_index=index,
        next_origin=dates[index % len(dates)],
        tasks=[pack(t) for t in kept],
        miss_ids=sorted(t.task_id for t in kept if t.task_id in misses),
    )
    if "workload_protocol" in env.task_queue:
        queue["workload_protocol"] = env.task_queue["workload_protocol"]
    flow = dict(
        opening_work=env.opening_work,
        new_work=fsum(t.workload for t in env.tasks if t.task_id not in env.task_opening_balances),
        closing_work=fsum(t.remaining_work for t in kept),
    )
    return queue, flow


class OvernightTaskClock:
    """Translate daily environment calls to continuous task time.

    Physical arrays and their forecasts stay on the original 48-step clock.
    The frozen formal hardware/input recipe includes the base environment's source.
    """

    task_queue = None

    def _prepare_task_execution(
        self, planned_capacity_vec, unconstrained_capacity_vec, current_time, *, task_dispatch=None
    ):
        return super()._prepare_task_execution(
            planned_capacity_vec,
            unconstrained_capacity_vec,
            self.task_day_start + current_time,
            task_dispatch=task_dispatch,
        )

    def _execute_tasks_action_guided(
        self,
        planned_capacity_vec,
        unconstrained_capacity_vec,
        current_time,
        urgent_preference,
        continuity_preference,
        prepared=None,
    ):
        if prepared is None:
            prepared = self._prepare_task_execution(
                planned_capacity_vec, unconstrained_capacity_vec, current_time
            )
        return super()._execute_tasks_action_guided(
            planned_capacity_vec,
            unconstrained_capacity_vec,
            self.task_day_start + current_time,
            urgent_preference,
            continuity_preference,
            prepared=prepared,
        )

    def _activate_arrivals(self, current_time):
        return super()._activate_arrivals(self.task_day_start + current_time)

    def _get_task_pool_features(self, current_time):
        return super()._get_task_pool_features(self.task_day_start + current_time)

    def _compute_reward_task_pressure(self, current_time):
        return super()._compute_reward_task_pressure(self.task_day_start + current_time)

    def _compute_task_classification(self, current_time):
        return super()._compute_task_classification(self.task_day_start + current_time)

    def _task_metrics_view(self):
        # The base classifiers only read fields. Give them a task-time horizon and
        # observation bound without changing the live environment's physical clock.
        from copy import copy

        view = copy(self)
        view.current_step = self.task_step
        view.horizon += self.task_day_start
        view.task_day_start = 0
        return super(OvernightTaskClock, view)

    def _compute_task_metrics(self, *, observed_through=None):
        now = self.task_step if observed_through is None else self.task_day_start + observed_through
        return self._task_metrics_view()._compute_task_metrics(observed_through=now)

    def _compute_sla_metrics(self, current_time, *, observed_through=None):
        now = self.task_step if observed_through is None else self.task_day_start + observed_through
        return self._task_metrics_view()._compute_sla_metrics(
            self.task_day_start + current_time, observed_through=now
        )

    def _task_count_ref(self):
        return self._task_metrics_view()._task_count_ref()

    def _task_scale_info(self):
        return self._task_metrics_view()._task_scale_info()

    def _arrived_available_work(self, current_time):
        return fsum(
            self.task_opening_balances.get(t.task_id, t.workload)
            for t in self.tasks
            if t.arrival_time <= self.task_day_start + current_time
        )

    def _update_deadline_miss(self, current_time):
        # Keep the base daily count local while suppressing a second miss for old debt.
        self.deadline_miss_task_ids.update(self.prior_miss_ids)
        try:
            return super()._update_deadline_miss(current_time)
        finally:
            self.deadline_miss_task_ids.difference_update(self.prior_miss_ids)
