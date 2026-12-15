"""Reserve current service power without reading realized exogenous arrays."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from contracts.inventory import ArrivedServiceReserve
from contracts.task_execution import (
    TASK_EXECUTION_SEMANTICS_VERSION,
    advance_task_execution_states,
    validate_task_execution_state,
)
from idc_model.allocation import allocate_execution_tasks

SERVICE_GUARD_VERSION = "arrived-service-reserve-v3"


def _floor_binary64(value):
    """Encode an exact nonnegative service quantity without overstating it."""
    rounded = float(value)
    return float(np.nextafter(rounded, -np.inf)) if Fraction(rounded) > value else rounded


def service_progress_bounds(work, rate, required_end, required_due, horizon, due, step):
    """Outward encode redundant prefix bounds implied by the original task/rate.

    Computing end - rate*n in binary64 can create an empty interval even when
    exact arithmetic is feasible (e.g. rate=.3, end=1.2, n=3). Do not clamp an
    inconsistent requirement: round the exact implied lower down and upper up.
    The original task/rate constraints remain authoritative.
    """
    rate_exact = Fraction(float(rate))
    lower = max(Fraction(0), Fraction(float(required_end)) - rate_exact*(horizon-step-1))
    if step < due:
        lower = max(lower, Fraction(float(required_due)) - rate_exact*(due-step-1))
    upper = min(Fraction(float(work)), (step+1)*rate_exact)
    encoded_upper = float(upper)
    if Fraction(encoded_upper) < upper:
        encoded_upper = float(np.nextafter(encoded_upper, np.inf))
    return _floor_binary64(lower), encoded_upper


def power_upper_envelope(env, temperature):
    """Derivative bound for existing IT/COP model over loads [base, 1].

    k in [1,2] makes IT increasing and concave. Its maximum derivative is
    at base; COP's minimum and maximum IT bound the cooling derivative.
    This is a power majorant under the declared temperature assumption,
    not a bound on forecast error or realized temperature.
    """
    model = env.model
    base_load = float(env.base_load)
    if (not 0 <= base_load <= 1 or not 1 <= model.k <= 2
            or np.any(model.P_max < model.P_idle)):
        raise ValueError("unregistered nonlinear power envelope domain")
    cop_min = max(model.alpha * (model.T_target - float(temperature))
                  + model.beta * (1. if model.beta < 0 else base_load) + model.gamma, .1)
    it_max = float(model.calc_it_power(np.ones(model.N)))
    it_derivative = (model.P_max - model.P_idle) * (
        2. - model.k * base_load ** (model.k - 1.))
    derivative = it_derivative * (1. + 1. / cop_min)
    derivative += it_max * max(-model.beta, 0.) / (model.N * cop_min ** 2)
    rates = np.asarray(model.C_server) * float(env.delta_t_hours)
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0.0):
        raise ValueError("physical group capacity per step must be finite and positive")
    coefficients = derivative / rates / 1000.
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("physical power envelope coefficients must be representable")
    base = float(env._idc_power_kw(np.full(model.N, base_load), float(temperature)))
    return base, coefficients


def build_current_execution_power(env):
    """Observe only t, never a future realized input or a forecast substitution."""
    from contracts.models import CurrentExecutionPowerEnvelope
    step = env.current_step
    if type(step) is not int or step < 0:
        raise ValueError('current execution power requires the actual integer step')
    if not 0 <= float(env.base_load) + float(env.max_task_load_per_server) <= 1:
        raise ValueError('current execution power load domain must remain within [base,1]')
    temperature = float(env.T_amb[step])
    base, coefficients = power_upper_envelope(env, temperature)
    # Outward encode positive derivative coefficients; an exactly zero term stays zero.
    coefficients = np.where(coefficients > 0., np.nextafter(coefficients, np.inf), coefficients)
    return CurrentExecutionPowerEnvelope(observed_step=step,
        delta_t_hours=float(env.delta_t_hours), temperature_c=temperature,
        pv_available_kw=max(float(env.pv_t[step]), 0.),
        wind_available_kw=max(float(env.wt_t[step]), 0.), base_idc_power_kw=base,
        group_power_coeff_kw_per_work=tuple(float(c) for c in coefficients))


def _coupled_reserve(env, summaries, states, capacity, floor, order, temperature, arrival, margin,
                     *, current_allocation=None):
    remaining = [dict(task) for task in summaries]
    initial_work = [Fraction(float(task['remaining_work'])) for task in summaries]
    outstanding = list(initial_work)
    rates = [Fraction(float(task['max_rate'])) for task in summaries]
    cutoffs = [max(0, min(len(temperature), task['deadline'] - int(env.current_step)))
               for task in summaries]
    due_remaining = list(initial_work)
    schedule, bases, coefficients, powers, limits = [], [], [], [], []
    arrivals, served, backlog = [], [], [0.]
    power_cache = {}
    for k, temp in enumerate(temperature):
        if k == 0 and current_allocation is not None:
            allocation = current_allocation
        else:
            allocation = allocate_execution_tasks(
                remaining, list(capacity), states=states, step=int(env.current_step)+k,
                semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
        matrix = np.asarray(allocation.matrix).reshape(len(summaries), len(capacity))
        group = matrix.sum(axis=0)
        amount = 0. if k == 0 else max(float(arrival[k]), 0.)
        demand = backlog[-1] + amount
        aggregate_work = min(demand, max(sum(capacity) - float(group.sum()), 0.))
        backlog.append(max(demand - aggregate_work, 0.))
        effective_temperature = float(temp) + margin
        # Local to this immutable planning input; never reuse across real steps.
        key = effective_temperature.hex()
        if key not in power_cache:
            power_cache[key] = power_upper_envelope(env, effective_temperature)
        base, coefficient = power_cache[key]
        power = base + float(coefficient @ group) + float(coefficient.max()) * aggregate_work
        schedule.append(allocation.matrix)
        bases.append(base)
        coefficients.append(coefficient.tolist())
        powers.append(power)
        limits.append(min(float(env.bess_charge_power_max_kW),
                          max(float(env.access_limit_kw) - power, 0.)))
        arrivals.append(amount)
        served.append(aggregate_work)
        states = advance_task_execution_states(
            states, allocation.matrix, step=int(env.current_step)+k, n_groups=len(capacity),
            semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
        for i in range(len(summaries)):
            # Account physical service against both remaining work and rate.
            # Binary64 group fragments can sum a few ULPs above demand. Exact
            # accounting cannot credit that excess or accumulate it over time.
            allocated = sum((Fraction(float(v)) for v in matrix[i]), Fraction(0))
            completed = min(allocated, outstanding[i], rates[i])
            outstanding[i] -= completed
            remaining[i]['remaining_work'] = states[i].remaining_work
            if k + 1 == cutoffs[i]:
                due_remaining[i] = outstanding[i]
    # Derive required service from the SAME outstanding-work ledger used to
    # generate the schedule. Independently summing the group/time matrix can
    # demand 27.000000000000004 units from a task with only 27, creating an
    # inverted planner interval. This does not clamp a model constraint or
    # alter allocation: an arrived task can only lose its original work.
    end = [_floor_binary64(work - rest) for work, rest in zip(
        initial_work, outstanding, strict=True)]
    due = [_floor_binary64(work - rest) for work, rest in zip(
        initial_work, due_remaining, strict=True)]
    shortfall = float(sum((max(rest, due_rest) for rest, due_rest in zip(
        outstanding, due_remaining, strict=True)), Fraction(0)))
    return ArrivedServiceReserve(
        version=env.terminal_service_guard_version,
        task_execution_semantics_version=TASK_EXECUTION_SEMANTICS_VERSION,
        known_task_parallelizable=[t["parallelizable"] for t in summaries],
        temperature_margin_c=margin,
        charge_limit_kw=limits[0], charge_limits_kw=limits,
        reserved_service_power_kw=powers[0], group_work_floor=floor.sum(axis=0).tolist(),
        current_allocation=floor.tolist(), known_service_allocation=schedule,
        known_task_interruptible=[t["interruptible"] for t in summaries],
        known_task_started=[t["started"] for t in summaries],
        known_service_order=order, known_service_required_end_work=end,
        known_service_required_due_work=due, known_service_shortfall_work=shortfall,
        reserve_base_power_kw=bases, reserve_power_coefficients_kw_per_work=coefficients,
        aggregate_arrival_work=arrivals, aggregate_service_work=served,
        aggregate_backlog_work=backlog,
        note="Charging power is coupled to optimized known service and aggregate backlog; "
        "charge_limits_kw describe the complete service witness, not fixed planner bounds. "
        "Forecast arrivals are aggregate reservations with conserved carryover, not future tasks. "
        "Zero renewables and B6 temperature plus registered train margin are assumptions; "
        "reachability is not a realized physical impossibility proof.")


def build_service_guard(env, tasks, capacity, *, temperature, arrival):
    version = getattr(env, "terminal_service_guard_version", None)
    if version is None:
        return None
    if version != SERVICE_GUARD_VERSION:
        raise ValueError("historical service guard version cannot enter current task semantics")
    if not bool(getattr(env, "terminal_inventory_enabled", False)):
        raise ValueError("service guard requires terminal inventory contract")
    margin = float(getattr(env, "terminal_service_temperature_margin_c", 0.))
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("invalid service temperature margin")
    now = int(env.current_step)
    live = {str(t.task_id): t for t in env.tasks if t.status != "not_arrived"}
    summaries = [dict(task_id=t.task_id, remaining_work=t.remaining_work,
                      max_rate=t.max_rate_work_per_step, priority=t.priority,
                      deadline=t.deadline, arrival=int(live[t.task_id].arrival_time),
                      interruptible=live[t.task_id].interruptible,
                      parallelizable=live[t.task_id].parallelizable,
                      started=live[t.task_id].start_time is not None)
                 for t in tasks]
    states = validate_task_execution_state(
        [t.execution_state for t in tasks], step=now,
        semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
    for summary, state in zip(summaries, states, strict=True):
        if (summary["task_id"] != state.task_id
                or summary["remaining_work"] != state.remaining_work
                or summary["max_rate"] != state.max_rate_work_per_step
                or type(summary["interruptible"]) is not bool
                or type(summary["parallelizable"]) is not bool
                or summary["interruptible"] is not state.interruptible
                or summary["parallelizable"] is not state.parallelizable
                or summary["started"] != (state.start_time is not None)):
            raise ValueError("service execution metadata differs from live task state")
        summary["parallelizable"] = state.parallelizable
    order = sorted(range(len(tasks)), key=lambda i: (
        -summaries[i]["priority"], summaries[i]["deadline"],
        summaries[i]["arrival"], summaries[i]["task_id"]))
    # Only the existing deadline/prefix requirement creates a numeric floor.
    # Continuity itself is strict positive service, not a full-rate lower bound.
    prefix, required = Fraction(0), Fraction(0)
    for i in order:
        task = tasks[i]
        demand = min(Fraction(task.remaining_work), Fraction(task.max_rate_work_per_step))
        effective_rate = task.max_rate_work_per_step
        if not states[i].parallelizable:
            effective_rate = min(effective_rate, max(capacity))
        future = max(min(task.deadline, int(env.horizon)) - now - 1, 0)
        deadline_need = max(Fraction(task.remaining_work) - Fraction(float(effective_rate))*future,
                            Fraction(0))
        need = min(demand, deadline_need)
        if need > 0:
            required = max(required, prefix + need)
        prefix += demand
    full = allocate_execution_tasks(
        summaries, list(capacity), states=states, step=now,
        semantics_version=TASK_EXECUTION_SEMANTICS_VERSION)
    # A floor is a lower-bound submatrix, not an actual execution witness. Its
    # zero rows do not prove a pause; the complete schedule is checked separately.
    floor = np.zeros((len(tasks), len(capacity)))
    for i in order:
        for g, value in enumerate(full.matrix[i]):
            take = min(Fraction(float(value)), required)
            floor[i, g] = _floor_binary64(take)
            required -= Fraction(float(floor[i, g]))
    return _coupled_reserve(
        env, summaries, states, capacity, floor, order, temperature, arrival, margin,
        current_allocation=full)
