"""M3.2 任务×组实际分配器：输出矩形非负 A[i,g]（TaskAllocation 契约）。

历史连续松弛 allocate_tasks 保留其原行为；当前硬语义入口为 allocate_execution_tasks。
两者均不直接修改 Task 对象；新入口必须显式传入真实版本化执行状态。

调度口径（本卡，待人工确认）：
- 任务按 (priority 降序, deadline 升序, arrival 升序, task_id) 排序后依次分配；
- 每任务最多分配 `min(remaining_work, max_rate)`，按组序 0→n_group-1 贪心填组。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from fractions import Fraction
from math import fsum, isfinite, nextafter

from contracts.models import TaskAllocation
from contracts.task_execution import (
    TaskExecutionState,
    validate_task_execution_schedule,
    validate_task_execution_state,
)


def allocate_tasks(
    tasks: list[dict],
    group_capacity: list[float],
) -> TaskAllocation:
    """分配任务工作到组，返回矩形非负 A[i,g]。

    约束（M3.2 验收）：
    - A[i,g] >= 0
    - 每组 sum_i A[i,g] <= group_capacity[g]
    - 每任务 sum_g A[i,g] <= min(remaining_work, max_rate)
    - 总完成量 == sum(A)
    """
    n_group = len(group_capacity)
    if n_group == 0:
        raise ValueError("group_capacity 不能为空")
    if any(not isfinite(float(c)) or float(c) < 0.0 for c in group_capacity):
        raise ValueError("group_capacity 必须是有限非负数")

    task_ids = [str(t["task_id"]) for t in tasks]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task_id 不得重复")
    for task in tasks:
        remaining = task.get("remaining_work", 0.0)
        rate = task.get("max_rate", remaining)
        if not isfinite(float(remaining)) or float(remaining) < 0.0:
            raise ValueError(f"任务 {task.get('task_id')!r} remaining_work 必须是有限非负数")
        if not isfinite(float(rate)) or float(rate) < 0.0:
            raise ValueError(f"任务 {task.get('task_id')!r} max_rate 必须是有限非负数")
    group_ids = list(range(n_group))
    matrix = [[0.0] * n_group for _ in range(len(tasks))]
    remaining_capacity = [float(c) for c in group_capacity]

    order = sorted(
        range(len(tasks)),
        key=lambda i: (
            -float(tasks[i].get("priority", 0.0)),
            int(tasks[i].get("deadline", 0)),
            int(tasks[i].get("arrival", 0)),
            str(tasks[i]["task_id"]),
        ),
    )

    for i in order:
        remaining_work = float(tasks[i].get("remaining_work", 0.0))
        max_rate = float(tasks[i].get("max_rate", remaining_work))
        demand = min(remaining_work, max_rate)
        for g in range(n_group):
            # These are existence checks, not solver feasibility tolerances:
            # a positive demand/capacity must remain in the service ledger.
            if demand <= 0.0:
                break
            if remaining_capacity[g] <= 0.0:
                continue
            take = min(demand, remaining_capacity[g])
            matrix[i][g] += take
            remaining_capacity[g] -= take
            demand -= take

    return TaskAllocation(task_ids=task_ids, group_ids=group_ids, matrix=matrix)


# The legacy environment and its asset-bound hardware recipe stay byte-identical.
# Scope the optional ordering to one synchronous environment step.

execution_order = ContextVar("execution_order", default=None)
execution_deadline_work = ContextVar("execution_deadline_work", default=None)
execution_optional_wait = ContextVar("execution_optional_wait", default=None)


def allocate_execution_tasks(
    tasks: list[dict], group_capacity: list[float], *,
    states: Sequence[TaskExecutionState], step: int, semantics_version: str,
    task_order: Sequence[str] | None = None,
    choose_service: Callable[[str, tuple[float, ...]], int] | None = None,
    choose_metered_service: Callable[[str, tuple[float, ...], tuple], int] | None = None,
) -> TaskAllocation:
    """Deterministic current-model allocation with hard single-step support.

    Reserve a positive, capacity-derived share for every running noninterruptible
    task before filling remaining demands in the existing priority order. This
    is a feasible heuristic, not an optimality or future-feasibility certificate.
    A nonparallel task retains one chosen group within this step only.
    """
    if choose_service is not None and choose_metered_service is not None:
        raise ValueError("ambiguous service chooser")
    states = validate_task_execution_state(states, step=step, semantics_version=semantics_version)
    G = len(group_capacity)
    if G == 0 or any(not isfinite(float(c)) or float(c) < 0. for c in group_capacity):
        raise ValueError('group_capacity must contain finite nonnegative capacities')
    if len(states) != len(tasks):
        raise ValueError('task execution states must match every task')
    for task, state in zip(tasks, states, strict=True):
        if (str(task['task_id']) != state.task_id
                or task.get('remaining_work') != state.remaining_work
                or task.get('max_rate') != state.max_rate_work_per_step):
            raise ValueError('task execution identity/work/rate differs from summary')
        if not isfinite(float(task.get('priority', 0.))):
            raise ValueError('task priority must be finite')
    order = sorted(range(len(tasks)), key=lambda i: (
        -float(tasks[i].get('priority', 0.)), int(tasks[i].get('deadline', 0)),
        int(tasks[i].get('arrival', 0)), states[i].task_id))
    if task_order is None:
        task_order = execution_order.get()
    if task_order is not None:
        by_id = {state.task_id: i for i, state in enumerate(states)}
        if len(task_order) != len(by_id) or set(task_order) != set(by_id):
            raise ValueError("task_order must permute exactly the active task IDs")
        order = [by_id[key] for key in task_order]
    capacity = [Fraction(float(c)) for c in group_capacity]
    demand = [Fraction(min(state.remaining_work, state.max_rate_work_per_step)) for state in states]
    matrix = [[Fraction(0) for _ in range(G)] for _ in states]

    def encoded_floor(quantity: Fraction) -> float:
        value = float(quantity)
        return nextafter(value, -float('inf')) if Fraction(value) > quantity else value

    def debits(i: int, row: Sequence[Fraction]) -> bool:
        amount = fsum(encoded_floor(cell) for cell in row)
        before = states[i].remaining_work
        return amount > 0. and before-amount < before

    deadline_work = execution_deadline_work.get()

    def take(i: int, g: int, limit: Fraction, *, require_debit: bool = False) -> bool:
        available = min(limit, demand[i], capacity[g])
        if deadline_work is None:
            exact = Fraction(encoded_floor(available))
        else:
            # Encode the final cell once. The increment need not itself be binary64.
            exact = Fraction(encoded_floor(matrix[i][g] + available)) - matrix[i][g]
        if exact <= 0:
            return False
        trial = list(matrix[i])
        trial[g] += exact
        if require_debit and not debits(i, trial):
            return False
        matrix[i][g] += exact
        demand[i] -= exact
        capacity[g] -= exact
        return True

    def release(i: int) -> None:
        for g, value in enumerate(matrix[i]):
            capacity[g] += value
            demand[i] += value
        matrix[i] = [Fraction(0) for _ in range(G)]

    required = [i for i in order if states[i].start_time is not None
                and not states[i].interruptible and states[i].remaining_work > 0.]
    for position, i in enumerate(required):
        g = max(range(G), key=lambda g: (capacity[g], -g))
        share = capacity[g] / (len(required)-position)
        if deadline_work is not None and states[i].task_id in deadline_work:
            # With a distinct positive group for each remaining continuity obligation,
            # reserve real due work now. Otherwise retain the shared-capacity fallback.
            remaining_count = len(required) - position
            if sum(c > 0 for c in capacity) >= remaining_count:
                need = min(demand[i], Fraction(deadline_work[states[i].task_id]))
                fitting = [j for j, c in enumerate(capacity) if c >= need]
                if fitting:
                    g = min(fitting, key=lambda j: (capacity[j], j))
                share = min(need, capacity[g])
        if take(i, g, share, require_debit=True):
            continue
        # Derive the least binary64 service that actually changes this Task's
        # subtraction. This is a representability boundary, not an epsilon or
        # a scientific minimum service rate. Keep other capacity unreserved.
        before = states[i].remaining_work
        least = (before-nextafter(before, 0.))/2
        if before-least == before:
            least = nextafter(least, float('inf'))
        if take(i, g, Fraction(least), require_debit=True):
            continue
        if states[i].parallelizable:
            # Several group shares may jointly debit work even though no
            # individual share can. Validate the original row only as a whole.
            for other in sorted(range(G), key=lambda g: (-capacity[g], g)):
                take(i, other, capacity[other])
                if debits(i, matrix[i]):
                    break
        if not debits(i, matrix[i]):
            raise ValueError('noninterruptible service has no representable positive capacity')
    if deadline_work is not None:
        # Fund every deadline obligation before *any* optional top-up. Protect
        # single-group jobs first: a flexible parallel job must not fragment
        # the only group in which a nonparallel reservation can fit.
        due = [i for i in order if states[i].task_id in deadline_work]
        due.sort(key=lambda i: (states[i].parallelizable,
                               -float(deadline_work[states[i].task_id])))
        for i in due:
            need = min(Fraction(deadline_work[states[i].task_id]),
                       Fraction(min(states[i].remaining_work,
                                    states[i].max_rate_work_per_step)))
            need = max(Fraction(0), need-sum(matrix[i]))
            if not need:
                continue
            if states[i].parallelizable:
                for g in sorted(range(G), key=lambda g: (-capacity[g], g)):
                    before = sum(matrix[i])
                    take(i, g, need)
                    need -= sum(matrix[i])-before
                    if need <= 0:
                        break
            else:
                occupied = [g for g in range(G) if matrix[i][g] > 0]
                fitting = [g for g in range(G) if capacity[g] >= need]
                g = (occupied[0] if occupied else
                     min(fitting, key=lambda g: (capacity[g], g)) if fitting else
                     max(range(G), key=lambda g: (capacity[g], -g)))
                take(i, g, need)
    wait = execution_optional_wait.get()
    waiting = wait if isinstance(wait, frozenset) else frozenset(() if wait is None else (wait,))
    if waiting and (deadline_work is None or not waiting.issubset(s.task_id for s in states)):
        raise ValueError("optional waiting requires an active task and a deadline ledger")
    for i in order:
        # All continuity and deadline allocations above stay on the physical ledger.
        held = states[i].task_id in waiting
        if choose_service is not None or choose_metered_service is not None:
            if deadline_work is None:
                raise ValueError("explicit service requires the deadline ledger")
            base = tuple(matrix[i])
            groups = range(G) if states[i].parallelizable else [
                next((g for g in range(G) if base[g]), max(range(G), key=capacity.__getitem__))]
            # Build exact attainable witnesses on the real residual group ledger.
            # Reclaim the unselected part before examining the next task.
            if not held:
                for g in groups:
                    take(i, g, capacity[g])
            full = tuple(matrix[i])
            half = tuple(Fraction(encoded_floor((lo + hi) / 2)) for lo, hi in zip(base, full))
            choices = {}
            for row in (base, half, full):
                amount = fsum(map(float, row))
                if amount == 0 or states[i].remaining_work - amount < states[i].remaining_work:
                    choices.setdefault(amount, row)
            if choose_metered_service is None:
                index = choose_service(states[i].task_id, tuple(choices))
            else:
                # Residual capacity already includes every floor and this full witness.
                # Add each alternative back to the occupation of all other jobs.
                others = [Fraction(float(c)) - left - cell
                          for c, left, cell in zip(group_capacity, capacity, full, strict=True)]
                loads = tuple(tuple(float(a + b) for a, b in zip(others, row, strict=True))
                              for row in choices.values())
                price_options = getattr(choose_metered_service, "price_options", None)
                if price_options is not None and len(choices) > 1:
                    price_options(states, matrix, i, choices, group_capacity)
                index = choose_metered_service(states[i].task_id, tuple(choices), loads)
            if type(index) is not int or not 0 <= index < len(choices):
                raise ValueError("invalid service option index")
            chosen = tuple(choices.values())[index]
            for g, (old, new) in enumerate(zip(full, chosen)):
                capacity[g] += old - new
                demand[i] += old - new
            matrix[i] = list(chosen)
            continue
        if held:
            continue
        if states[i].parallelizable:
            for g in range(G):
                take(i, g, capacity[g])
        else:
            occupied = [g for g in range(G) if matrix[i][g] > 0]
            g = occupied[0] if occupied else max(range(G), key=lambda g: (capacity[g], -g))
            take(i, g, capacity[g])
        if not debits(i, matrix[i]):
            # A new/interruptible task may receive no service. Return unusable
            # nominal shares to the exact capacity ledger for subsequent tasks.
            release(i)
    encoded = [[encoded_floor(value) for value in row] for row in matrix]
    if states:
        validate_task_execution_schedule(
            states, [encoded], step=step, horizon_steps=1, n_groups=G,
            semantics_version=semantics_version)
    return TaskAllocation(task_ids=[state.task_id for state in states],
                          group_ids=list(range(G)), matrix=encoded)
