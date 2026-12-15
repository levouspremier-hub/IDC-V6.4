"""PV60 operating reserve and reward for actual useful solar consumption."""

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG

VERSION = 'v5.5'
LEGACY_FRESH_PROTOCOL = 'pv60-v55-fresh-joint-ppo-v1'  # archived mixed reward
FRESH_PROTOCOL = 'pv60-v55-fresh-storage-reward-v2'
RESERVE = 'early-opportunity-reserve-v1'
LEGACY_REWARD = 'metered-useful-solar-v1'  # archived task and storage credit
REWARD = 'metered-surplus-storage-only-v1'
FOLLOW_COMMAND = -.75  # Optional sixth raw command in the PV-following protocol.
ACTOR_CREDIT = 'conditional-voluntary-solar-uptake-v1'
START_HOURS = 48.
READY_HOURS = 12.
CHEAP_PRICE = .12
PRICE_REFERENCE = .188
CARBON_REFERENCE = .402
SOLAR_POINTS = BILL_POINTS_PER_SGD * PRICE_REFERENCE + CARBON_POINTS_PER_KG * CARBON_REFERENCE


def configure(cfg):
    training = cfg['training']
    training['inventory_control'] = RESERVE
    training['solar_reward'] = REWARD
    training.pop('solar_action_credit', None)
    training['control_learning'].pop('forecast_charge_margin', None)


def configure_legacy(cfg):
    """Reproduce the registered v5.5 auxiliary-loss experiment."""
    configure(cfg)
    cfg['training'].update(solar_reward=LEGACY_REWARD, solar_action_credit=ACTOR_CREDIT)


def reserve_interval(env, physical_lo, physical_hi, future_drop, requested_site_kw):
    """Honor current service and equipment first. No future generation is credited."""
    dt = env.delta_t_hours
    hours = (env.economic_sequence_end - env.task_step) * dt
    if hours <= 0:
        raise ValueError('terminal inventory clock has expired')
    if hours > START_HOURS:
        return physical_lo, physical_hi, {}
    energy = env.bess_energy_kWh
    target = env.closing_kwh if env.closing_kwh is not None else env.bess_soc_target * env.bess_capacity_kWh
    minimum = env.bess_soc_min * env.bess_capacity_kWh
    fraction = min(1., (START_HOURS - hours + dt) / (START_HOURS - READY_HOURS))
    floor = minimum + fraction * (target - minimum)
    t = env.current_step
    pv = max(0., env.pv_t[t])
    free_kw = max(0., pv - requested_site_kw)
    cheap = env.price_t[t] <= CHEAP_PRICE
    headroom_kw = max(0., env.access_limit_kw + pv + max(0., env.wt_t[t]) - requested_site_kw)
    conversion = dt * env.bess_charge_efficiency
    free_target = min(target, energy + free_kw * conversion) if free_kw > 0 else minimum
    cheap_target = minimum
    if cheap and headroom_kw > 0:
        cheap_target = min(target, floor + .25 * (target - minimum), energy + headroom_kw * conversion)
    requested = max(floor, free_target, cheap_target)
    high = min(physical_hi, target + future_drop) if env.closing_kwh is not None else physical_hi
    high = max(physical_lo, high)
    low = min(high, max(physical_lo, requested))
    return low, high, dict(reserve_hours_left=float(hours), scheduled_floor_kwh=float(floor),
        opportunity_floor_kwh=float(requested), solar_headroom_kw=float(free_kw), cheap_now=bool(cheap),
        required_charge_kwh=float(max(0., low-energy)), reserve_shortfall_kwh=float(max(0., floor-high)),
        future_guaranteed_charge_kwh=0.)


def storage_credit(pv, site, charge, round_trip):
    """Credit only actual AC charging supplied by PV left after the site's metered draw."""
    spare = max(0., pv - site)
    solar_charge = min(spare, charge)
    points = float(SOLAR_POINTS * round_trip * solar_charge)
    return dict(surplus_kwh=float(spare), solar_charge_kwh=float(solar_charge),
                storage_points=points, points=points)


def solar_credit(pv, site, useful_site, base, charge, discharge, round_trip):
    """Archived v5.5 reward with direct task and displacement terms."""
    credit = storage_credit(pv, site, charge, round_trip)
    displaced = min(pv, site) - min(pv, max(0., site-discharge))
    direct = min(pv, useful_site) - min(pv, base)
    direct_points = SOLAR_POINTS * (direct - displaced)
    credit.update(direct_task_kwh=float(direct), displaced_kwh=float(displaced),
                  direct_points=float(direct_points), points=float(credit['storage_points'] + direct_points))
    return credit


def metered_credit(env, trace):
    t = trace['step']
    dt = env.delta_t_hours
    site = trace['idc_kwh']
    pv = max(0., env.pv_t[t]) * dt
    charge = trace['charge_kwh']
    round_trip = env.bess_charge_efficiency * env.bess_discharge_efficiency
    if env.solar_reward == REWARD:
        return storage_credit(pv, site, charge, round_trip)
    if env.solar_reward != LEGACY_REWARD:
        raise ValueError('unknown solar reward protocol')
    useful_site = site
    if trace['restore_work'] > 0:
        useful_load = env.base_load + env._loads_from_group_completion(env.useful_by_group)
        useful_site = min(site, dt * env._idc_power_kw(useful_load, env.T_amb[t]))
    return solar_credit(pv, site, useful_site, trace['bounds']['base_kw']*dt,
                        charge, trace['discharge_kwh'], round_trip)


def settle_metered_solar(env, site_kw, pv_kw, wind_kw, charge_kw, discharge_kw, ceiling_kwh):
    """Reconcile optional AC flows after service. The mapped action already funds reservations."""
    dt = env.delta_t_hours
    room = ceiling_kwh - env.bess_energy_kWh
    required_discharge = max(0., -room) * env.bess_discharge_efficiency / dt
    deficit = max(0., site_kw - pv_kw - wind_kw)
    discharge = min(discharge_kw, max(required_discharge, deficit))
    charge_limit = min(
        max(0., room) / (dt * env.bess_charge_efficiency), env.bess_charge_power_max_kW
    )
    charge = 0. if discharge > 0. else min(max(charge_kw, pv_kw - site_kw), charge_limit)
    if (getattr(getattr(env, "policy", None), "precise_terminal_meter", False)
            and env.closing_kwh == ceiling_kwh and env.task_step + 1 == env.economic_sequence_end):
        # The sampled binary32 command can undershoot a binding terminal inventory.
        # Meter the representational remainder only when the actual AC paths can carry it.
        charge_target = max(0., room) / (dt * env.bess_charge_efficiency)
        discharge_target = required_discharge
        measured = dt * (charge * env.bess_charge_efficiency - discharge / env.bess_discharge_efficiency)
        if (abs(room - measured) <= 1e-6 and
                charge_target <= min(env.bess_charge_power_max_kW,
                                     max(0., env.access_limit_kw + pv_kw + wind_kw - site_kw)) and
                discharge_target <= min(env.bess_discharge_power_max_kW, site_kw)):
            charge, discharge = charge_target, discharge_target
    return charge, discharge
