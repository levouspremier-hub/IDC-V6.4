"""Targeted regressions for the paper's deterministic online comparator."""

from types import SimpleNamespace

import numpy as np

from evaluation.joint_rolling_milp import expected_new_work, solve_slot


def plant():
    return SimpleNamespace(
        task_step=0,
        economic_sequence_end=2,
        delta_t_hours=0.5,
        base_load=0.0,
        model=SimpleNamespace(
            N=1, calc_pue_and_total_power=lambda loads, temp: (1000 * (5 + loads[:, 0]),)
        ),
        _group_capacity_per_step=lambda: np.array([10.0]),
        max_task_load_per_server=1.0,
        bess_energy_kWh=50.0,
        bess_capacity_kWh=100.0,
        bess_soc_min=0.1,
        bess_soc_max=0.9,
        bess_soc_target=0.5,
        bess_charge_efficiency=0.95,
        bess_discharge_efficiency=0.95,
        bess_charge_power_max_kW=0.0,
        bess_discharge_power_max_kW=0.0,
        bess_degradation_cost_per_kWh=0.02,
        access_limit_kw=18.0,
    )


def window(price, pv=(0.0, 0.0)):
    return dict(
        price=np.array(price),
        temperature=np.ones(2) * 25,
        pv=np.array(pv),
        wind=np.zeros(2),
        arrival=np.zeros(2),
    )


def test_batch_moves_to_lower_price_or_spilled_pv():
    env = plant()
    job = SimpleNamespace(
        latest_finish_time=2,
        workload=5.0,
        remaining_work=5.0,
        duration=1,
        parallelizable=False,
        interruptible=False,
        requires_immediate_response=False,
        start_time=None,
        profile_key="batch_inference",
        is_paused=False,
    )
    bounds = {"energy_interval_kwh": [50.0, 50.0]}
    for win, now in [
        (window([0.3, 0.05]), 0.0),
        (window([0.05, 0.3]), 5.0),
        (window([0.3, 0.05], [10.0, 0.0]), 5.0),
    ]:
        service, end, status = solve_slot(env, win, {"1": job}, bounds)
        assert status == 0 and abs(end - 50.0) < 1e-8
        assert abs(service["1"] - now) < 1e-8
    job.requires_immediate_response = True
    service, _, _ = solve_slot(env, window([0.3, 0.05]), {"1": job}, bounds)
    assert abs(service["1"] - 5.0) < 1e-8


def test_battery_stores_free_pv_and_restores_inventory():
    env = plant()
    env.bess_charge_power_max_kW = env.bess_discharge_power_max_kW = 20.0
    _, end, status = solve_slot(
        env, window([0.1, 0.4], [12.0, 0.0]), {}, {"energy_interval_kwh": [10.0, 90.0]}
    )
    assert status == 0 and np.isclose(end, 50.0 + 0.5 * 5.0 / 0.95)


def test_future_cohort_does_not_duplicate_arrived_jobs():
    both = expected_new_work([999.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert both[0] == 0.0 and np.isclose(both.sum(), 10.0)
    assert np.array_equal(both, expected_new_work([0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
