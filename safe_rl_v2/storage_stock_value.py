"""Causal inventory budget for a discrete battery policy on an issued tariff horizon."""

import numpy as np

from envs.pv_surplus_control import FOLLOW_COMMAND, PRICE_REFERENCE


def needed_stock(load, free, grid, buy, sell, threshold, terminal, usable, free_cost):
    """Stored kWh needed now to cover dearer deficits before cheaper refills arrive."""
    need = terminal
    for i in range(len(load) - 1, 0, -1):
        if sell[i] > threshold and load[i] > 0:
            need += load[i]
        elif buy[i] <= threshold:
            need -= free[i] + grid[i]
        elif free_cost <= threshold:
            need -= free[i]
        need = min(usable, max(0.0, need))
    return need


def room_after_dearer_demand(free, dearer_load, usable):
    """Reserve reachable room for PV without spending stock needed before it arrives."""
    room = 0.0
    for charge, demand in zip(free[::-1], dearer_load[::-1], strict=True):
        room = min(usable, max(0.0, room + charge - demand))
    return room


def inventory_law(
    env, net, price, support, original, *, solar_room=False, protect_peak=False, defer_grid=False
):
    dt = env.delta_t_hours
    eta_c, eta_d = env.bess_charge_efficiency, env.bess_discharge_efficiency
    wear = env.bess_degradation_cost_per_kWh
    minimum = env.bess_soc_min * env.bess_capacity_kWh
    usable = env.bess_soc_max * env.bess_capacity_kWh - minimum
    target = env.bess_soc_target * env.bess_capacity_kWh - minimum
    available = env.bess_energy_kWh - minimum
    # Internal kWh limits include conversion, converter and grid connection headroom.
    load = np.minimum(np.maximum(net, 0.0), env.bess_discharge_power_max_kW) * dt / eta_d
    free_kw = np.minimum(np.maximum(-net, 0.0), env.bess_charge_power_max_kW)
    headroom = np.minimum(np.maximum(env.access_limit_kw - net, 0.0), env.bess_charge_power_max_kW)
    free, grid = free_kw * dt * eta_c, (headroom - free_kw) * dt * eta_c
    buy, sell = (price + wear) / eta_c, (price - wear) * eta_d
    ends = env.task_step + len(price) == env.economic_sequence_end

    # Beyond the last issued price, value the target inventory at the pre-existing tariff reference.
    def reserve(threshold, future_sell=sell, future_buy=buy):
        terminal = target if ends or (PRICE_REFERENCE - wear) * eta_d > threshold else 0.0
        return needed_stock(
            load, free, grid, future_buy, future_sell, threshold, terminal, usable, wear / eta_c
        )

    discharge_bids = sell
    purchase_bids = buy
    if protect_peak:
        # The current tariff is settled. When it is already above the visible median,
        # do not hold stock for a small, uncertain improvement in a later forecast bid.
        typical = np.median(np.r_[env.price_t[: env.current_step], price])
        margin = min(max(0.0, price[0] - typical), 2.0 * wear)
        discharge_bids = sell.copy()
        discharge_bids[1:] -= margin * eta_d
        if defer_grid and np.any(free[1:] > 0):
            # An affordable later grid slot lets us wait for a better PV reading.
            # The backward reserve still funds any earlier expensive load first.
            tolerance = min(max(0.0, typical - price[0]), 2.0 * wear)
            purchase_bids = buy.copy()
            purchase_bids[1:] -= tolerance / eta_c

    for_release, for_purchase = (
        reserve(sell[0], discharge_bids),
        reserve(buy[0], future_buy=purchase_bids),
    )
    headroom_target = 0.0
    if solar_room:
        dearer = np.where(discharge_bids[1:] > sell[0], load[1:], 0.0)
        if protect_peak:
            headroom_target = room_after_dearer_demand(free[1:], dearer, usable)
        else:
            # Preserve the original phase56 inventory law for reproducible comparisons.
            drift = np.cumsum(free[1:] - dearer)
            headroom_target = min(usable, max(0.0, drift.max(initial=0.0)))
        ceiling = usable - headroom_target
        for_purchase = min(for_purchase, ceiling)
        if sell[0] > wear / eta_c:
            for_release = min(for_release, ceiling)
    discharge = min(load[0], max(0.0, available - for_release))
    buy_now = min(grid[0], max(0.0, for_purchase - available - free[0]))
    if buy_now > 1e-8:
        limit = min(usable - available, free[0] + grid[0])
        fraction = (free[0] + buy_now) / max(1e-8, limit)
        desired = -1.0 if fraction >= 0.75 else -0.5 if fraction >= 0.25 else FOLLOW_COMMAND
    elif discharge > 1e-8 and sell[0] > 0:
        fraction = discharge / max(1e-8, min(load[0], available))
        desired = 1.0 if fraction >= 0.75 else 0.5 if fraction >= 0.25 else FOLLOW_COMMAND
    else:
        desired = FOLLOW_COMMAND
    index = int((support == desired).nonzero().item())
    # Preserve full conditional support for subsequent PPO updates.
    probs = original.softmax(0) * 0.05
    probs[index] += 0.95
    return probs.log(), dict(
        release_floor=float(for_release + minimum),
        buy_target=float(for_purchase + minimum),
        solar_headroom_kwh=float(headroom_target),
        desired=desired,
        issued_steps=len(price),
    )
