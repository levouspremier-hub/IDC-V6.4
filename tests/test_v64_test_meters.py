import pytest

from evaluation.solar_accounting import readings


def test_battery_displaces_direct_solar_and_curtailment_balances():
    # Available PV 8 kWh, load 9 kWh, battery supplies 4 kWh.
    slot = dict(
        bounds={"supply_kw": 34.0},
        idc_kwh=9.0,
        charge_kwh=0.0,
        discharge_kwh=4.0,
        grid_kw=0.0,
        price_sgd_per_kwh=0.1,
        served_deferrable_work=1.0,
    )
    meters = readings([{"action_trace": [slot] * 48}])
    assert meters["direct"][0] == pytest.approx(5.0)
    assert meters["spill"][0] == pytest.approx(3.0)
