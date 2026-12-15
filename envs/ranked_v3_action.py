"""Causal raw-action mapping for the frozen v3 train-only candidate."""

import numpy as np


def fill_within_power(env, low, high, budget, temperature):
    """Monotone hardware curve along one componentwise increasing load segment."""

    def power(x):
        return env._idc_power_kw(env.base_load + x * env.max_task_load_per_server, temperature)

    if power(high) <= budget:
        return high
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if power(low + mid * (high - low)) <= budget:
            lo = mid
        else:
            hi = mid
    return low + lo * (high - low)


def map_action(env, action, order, *, deadline_work=None, _control_probe=False):
    raw = np.asarray(action, dtype=float)
    if (
        raw.shape != (21,)
        or not np.isfinite(raw).all()
        or np.any(raw[:-1] < 0)
        or np.any(abs(raw) > 1)
    ):
        raise ValueError("invalid v3 raw action")
    m = env.model
    if not (
        1 <= m.k <= 2
        and m.beta <= 0
        and np.all(m.P_max >= m.P_idle)
        and m.delta_P_loss >= 0
        and m.P_others >= 0
    ):
        raise ValueError("unverified hardware power bounds")

    t = env.current_step
    temp = env.T_amb[t]
    supply = env.access_limit_kw + max(0.0, env.pv_t[t]) + max(0.0, env.wt_t[t])
    base = env._idc_power_kw(env.base_load, temp)
    caps = env._group_capacity_per_step() * env.max_task_load_per_server
    work = np.zeros_like(caps)
    active = {str(task.task_id): task for task in env.candidates()}
    # Construct a single-group placement even for parallelizable required jobs.
    # Demand is one actual service quantum, capped by work, rate and available group space.
    required = []
    for key in order:
        job = active[key]
        demand = deadline_work.get(key, 0.0) if deadline_work is not None else 0.0
        if not job.interruptible and job.start_time is not None:
            required.append(key)
            demand = max(demand, min(job.remaining_work, job.workload / job.duration))
        if demand > 0:
            free = caps - work
            for g in np.argsort(-free, kind="stable"):
                take = min(demand, free[g])
                work[g] += take
                demand -= take
                if deadline_work is None or not job.parallelizable or demand <= 0:
                    break

    strategy = getattr(getattr(env, "policy", None), "placement", None)
    _, relocate, concentrate = strategy(env, t) if strategy else (False, False, False)
    if relocate:
        from envs.ranked_group_power import economical_reserve

        work = economical_reserve(env, work, caps, t)
    dt, capacity = env.delta_t_hours, env.bess_capacity_kWh
    eta_c, eta_d = env.bess_charge_efficiency, env.bess_discharge_efficiency
    e = env.bess_soc * capacity
    target = env.bess_soc_target * capacity
    # No future weather, arrival or renewable production lower bound. A discharge
    # up to the IT idle floor can always be absorbed while the grid serves base.
    # Even under base shortfall discharge itself adds its power to the served budget.
    idle = (m.P_idle.sum() + m.delta_P_loss + m.P_others) / 1000.0
    future_drop = (env.horizon - t - 1) * dt / eta_d * min(idle, env.bess_discharge_power_max_kW)
    max_discharge = min(
        env.bess_discharge_power_max_kW,
        base,
        max(0.0, e - env.bess_soc_min * capacity) * eta_d / dt,
    )
    # If the grid plus visible renewables can advance the required jobs, fund the
    # reserve there. Draw on the battery for continuity only when that headroom is exhausted.
    reserve_budget = supply if supply > base else supply + max_discharge
    reserve = fill_within_power(env, np.zeros_like(work), work / caps, reserve_budget, temp)
    reserve_kw = env._idc_power_kw(env.base_load + reserve * env.max_task_load_per_server, temp)
    charge = min(env.bess_charge_power_max_kW, max(0.0, supply - reserve_kw))
    # Use additional battery power if necessary for the reserved service.
    forced_discharge = min(max_discharge, max(0.0, reserve_kw - supply))
    physical_lo = max(env.bess_soc_min * capacity, e - max_discharge * dt / eta_d)
    physical_hi = min(
        env.bess_soc_max * capacity, e + charge * dt * eta_c - forced_discharge * dt / eta_d
    )
    continuous = getattr(env, "continuous_battery", False)
    if continuous:
        lo, hi = physical_lo, physical_hi
    else:
        lo, hi = max(physical_lo, target), min(physical_hi, target + future_drop)
    reachable = lo <= hi
    if not reachable:
        # Closest physically attainable point. Only claim conditional recovery
        # when a subsequent, currently uncertified recharge would be needed.
        lo = hi = float(np.clip(target, physical_lo, physical_hi))
    neutral = np.clip(e, lo, hi)
    u = raw[-1]
    end = neutral + (-u) * (hi - neutral) if u < 0 else neutral - u * (neutral - lo)
    closing = getattr(env, "closing_kwh", None)
    corridor={}
    inventory_control=getattr(env,'inventory_control',None)
    from envs.pv_surplus_control import FOLLOW_COMMAND, RESERVE, reserve_interval
    if inventory_control not in (None,'causal-corridor-v1',RESERVE):
        raise ValueError('unknown inventory control protocol')
    if inventory_control == RESERVE:
        proposed = reserve + raw[:-1] * (1. - reserve) if active else reserve
        requested_kw = env._idc_power_kw(env.base_load + proposed * env.max_task_load_per_server, temp)
        lo, hi, corridor = reserve_interval(env, physical_lo, physical_hi, future_drop, requested_kw)
        corridor.update(start_kwh=float(e), request_surplus_ac_kwh=float(max(0.,env.pv_t[t]-requested_kw)*dt),
                        charge_efficiency=eta_c, rated_ac_charge_kwh=dt*env.bess_charge_power_max_kW,
                        future_guaranteed_charge_kwh=0.)
        neutral = np.clip(e, lo, hi)
        if getattr(env, 'pv_following_action', False) and u == FOLLOW_COMMAND:
            end = neutral
            corridor['pv_charge_limit_kw'] = max(0., (hi-e)/(dt*eta_c))
        else:
            end = neutral + (-u) * (hi-neutral) if u < 0 else neutral - u * (neutral-lo)
    elif closing is not None and inventory_control=='causal-corridor-v1':
        from envs.inventory_corridor import closing_interval
        lo,hi,corridor=closing_interval(env,physical_lo,physical_hi,future_drop)
        neutral=np.clip(e,lo,hi)
        end=neutral+(-u)*(hi-neutral) if u<0 else neutral-u*(neutral-lo)
    elif closing is not None:
        # Only on the final day. Restore through actual metered power after
        # reserving mandatory task capacity. Discharge can only serve site demand.
        end = float(np.clip(closing, physical_lo, physical_hi))
        lo = hi = end
    if (closing is None or inventory_control is not None) and deadline_work is not None and end < e:
        # Even with every proposed server load fully used, discharge above this
        # deficit would only displace wind/PV. hi still enforces terminal recovery.
        ceiling = reserve + raw[:-1] * (1.0 - reserve) if active else np.zeros_like(reserve)
        max_idc = env._idc_power_kw(env.base_load + ceiling * env.max_task_load_per_server, temp)
        possible_grid_draw = max(0.0, max_idc - max(0.0, env.pv_t[t]) - max(0.0, env.wt_t[t]))
        end = min(hi, max(end, e - possible_grid_draw * dt / eta_d))
    signed_kw = (e - end) / (dt * eta_c) if end >= e else (e - end) * eta_d / dt
    rating = env.bess_charge_power_max_kW if signed_kw < 0 else env.bess_discharge_power_max_kW
    battery = float(np.float32(signed_kw / rating))
    if getattr(env, "safe_wait", False) and np.any(reserve):
        # The actual environment consumes binary32 commands. Fund the covering
        # (rounded UP) task reservation before committing charging headroom.
        # Rounding charging up used to shrink *all* task capacities afterwards.
        covering = reserve.astype(np.float32)
        under = covering.astype(np.float64) < reserve
        covering[under] = np.nextafter(covering[under], np.float32(1.0))
        cover_kw = env._idc_power_kw(
            env.base_load + covering.astype(float) * env.max_task_load_per_server, temp
        )
        required_kw = cover_kw - supply
        if required_kw <= max_discharge:
            minimum = required_kw / (
                env.bess_charge_power_max_kW if required_kw < 0 else env.bess_discharge_power_max_kW
            )
            if battery < minimum:
                battery = float(np.float32(minimum))
                if battery < minimum:
                    battery = float(np.nextafter(np.float32(battery), np.float32(1.0)))
            # A few ULPs of encoding headroom prevent a second projection due
            # solely to the base environment's subtraction/addition order.
            if battery < 0:
                battery = float(np.nextafter(np.float32(battery), np.float32(0.0)))
            reserve = covering.astype(float)
    # The base environment accepts binary32 commands; budget the encoded value.
    rating = env.bess_charge_power_max_kW if battery < 0 else env.bess_discharge_power_max_kW
    budget = supply + battery * rating
    groups = fill_within_power(env, reserve, reserve + raw[:-1] * (1 - reserve), budget, temp)
    if getattr(env, "safe_wait", False) and np.any(reserve):
        # Rounding a reserved group down can strand a due task a few ULPs short.
        # Use the first representable covering command only if site power permits.
        encoded = groups.astype(np.float32)
        over = encoded.astype(np.float64) > groups
        encoded[over] = np.nextafter(encoded[over], np.float32(0.0))
        encoded = np.maximum(encoded, reserve.astype(np.float32))
        loads = env.base_load + encoded.astype(np.float64) * env.max_task_load_per_server
        if env._idc_power_kw(loads, temp) <= budget:
            groups = encoded
    if concentrate:
        from envs.ranked_group_power import concentrate_optional

        groups = concentrate_optional(env, groups, reserve, caps, budget, t)
    controllable=bool(hi>lo)
    if inventory_control is not None and not _control_probe:
        # Conditional on sampled compute/order, ask whether ANY battery action
        # can change the encoded command. This is independent of the sampled
        # battery sign, advantage and reward; it also handles PV displacement.
        extremes=[]
        for value in (-1.,1.):
            probe=raw.copy();probe[-1]=value
            encoded,_=map_action(env,probe,order,deadline_work=deadline_work,_control_probe=True)
            extremes.append(float(encoded[-1]))
        controllable=extremes[0]!=extremes[1]
    return np.r_[groups, battery], dict(
        required_ids=required,
        reserved_group_work=(reserve * caps).tolist(),
        reserved_idc_kw=float(reserve_kw),
        supply_kw=float(supply),
        base_kw=float(base),
        physical_interval_kwh=[physical_lo, physical_hi],
        energy_interval_kwh=[lo, hi],
        **({} if corridor else {"future_guaranteed_charge_kwh":0.0}),
        future_discharge_capability_kwh=float(future_drop),
        recovery_status=(
            "early_opportunity_reserve" if "reserve_hours_left" in corridor else
            "forecast_conditional_corridor" if closing is not None and inventory_control else "sequence_end_restoration"
            if closing is not None
            else "physical_bounds_only"
            if continuous
            else "within_certified_envelope"
            if reachable
            else "outside_certified_envelope"
        ),
        requested_end_kwh=float(end),
        battery_controllable=controllable,
        **corridor,
    )
