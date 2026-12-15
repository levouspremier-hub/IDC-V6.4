from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.v64_forecast_stress import current_forecasts
from scripts import train_v64_ablation as arm


def test_zero_spill_changes_only_economic_cost(monkeypatch):
    monkeypatch.setattr(arm.baseline, "outcome", lambda ds: ds)
    for spill in (0, 100):
        totals = {"wear_bill": 19.25, "spill_kwh": spill}
        assert arm.cost_without_spill(totals) == 19.25
        assert arm.baseline.cost(totals) == pytest.approx(19.25 + 0.188 * spill)
    assert arm.baseline.PRICE_REFERENCE == 0.188


def test_original_seed0_executor_boundary():
    for s, n, is_legacy in [(0, 151, True), (0, 152, False), (1, 0, False), (2, 0, False)]:
        with arm.executor(s, n):
            assert (arm.ranked_dispatch.restart_reservation is arm.early_reservation) == is_legacy


@pytest.mark.leakage
def test_unsettled_decision_ignores_unobserved_realizations():
    f = dict(
        pv_forecast_t=np.array([1.0, 2.0, 3.0]),
        price_forecast_t=np.array([0.2, 0.4, 0.1]),
        temperature_forecast_t=np.array([27.0, 28.0, 29.0]),
    )
    for z in (0.0, 999.0):
        env = SimpleNamespace(
            current_step=1,
            pv_t=np.array([0.5, z, z]),
            price_t=np.array([0.1, z, z]),
            T_amb=np.array([26.0, z, z]),
            **f,
        )
        view = current_forecasts(env)
        for key, expected in [
            ("pv_t", [0.5, 0.5, 3]),
            ("price_t", [0.1, 0.4, 0.1]),
            ("T_amb", [26, 28, 29]),
        ]:
            np.testing.assert_array_equal(getattr(view, key), expected)
            assert getattr(env, key)[1] == z


def test_seed0_recovery_keeps_training_state_and_original_journal(tmp_path, monkeypatch):
    import torch

    from scripts import recover_v64_section34_seed0 as retry

    b = arm.baseline
    parent = tmp_path / "runs" / retry.RECOVERY["parent_run"]
    parent.mkdir(parents=True)
    cursor = retry.RECOVERY["revised_executor_from_window"]
    actor = {"weight": torch.tensor([0.2])}
    journal = parent / f"batch_{cursor:05}.pt"
    journal.write_bytes(b"archived prefix under original binding")
    row = dict(
        journal=journal.name,
        sha=b.sha(journal),
        steps=cursor * 192,
        after=b.policy_state_hash(actor),
    )
    spec = dict(
        run=retry.result_run_name(0),
        schema=b.SCHEMA,
        parent_binding="original",
        early_executor_windows=cursor,
        initial_sha="zero",
    )
    original = dict(
        schema=b.SCHEMA,
        binding="original",
        actor=actor,
        cursor=cursor,
        initial_sha="zero",
        history=[row],
        checks={},
        optimizer={"steps": 13},
        rng=torch.get_rng_state(),
    )
    b.atomic_json(parent / "progress.json", row)
    path = parent / "boundary.pt"
    b.save_checkpoint(path, original)
    parent_sha = b.sha(path)
    monkeypatch.setattr(retry, "ROOT", tmp_path)
    monkeypatch.setattr(retry, "registration", lambda: spec)

    journal.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="journal"):
        retry.prepare()
    assert not parent.with_name(spec["run"]).exists()
    journal.write_bytes(b"archived prefix under original binding")
    target, _ = retry.prepare()
    assert retry.prepare()[0] == target
    ck = b.read_checkpoint(target / "boundary.pt")
    assert ck["binding"] == b.digest(spec)
    assert ck["history"] == original["history"] and ck["cursor"] == cursor
    assert ck["optimizer"] == original["optimizer"]
    assert torch.equal(ck["actor"]["weight"], actor["weight"])
    assert torch.equal(ck["rng"], original["rng"])
    assert b.sha(target / journal.name) == row["sha"]
    assert b.sha(path) == parent_sha
    with pytest.raises(ValueError, match="Unexpected window"):
        retry.sample((actor, 0, cursor - 1))
    assert [retry.result_run_name(s) for s in (1, 2)] == [arm.run_name(1), arm.run_name(2)]


def test_later_window_uses_year_clock_and_window_only_inputs(tmp_path, monkeypatch):
    import json

    from scripts import evaluate_v64_section34 as replay
    from scripts.ranked_experiment import _replay_calendar

    dates = [day * 48 for day in range(1, 13)]
    window = dates[6:]
    queue = {"day_index": 6}
    (tmp_path / "window_07.json").write_text(
        json.dumps({"records": [{"arm": "joint0", "queue_sha": replay.digest(queue)}]})
    )
    day = SimpleNamespace(start="2024-10-08")
    monkeypatch.setattr(replay, "errors", lambda d: {"slots": 48})

    class CalendarVerified(Exception):
        pass

    def inspect(*args):
        _, clock, inputs = _replay_calendar.get()
        assert list(clock) == dates
        assert clock[queue["day_index"]] == window[0]
        assert all(inputs(origin) is day for origin in window)
        with pytest.raises(ValueError, match="window"):
            inputs(dates[0])
        raise CalendarVerified

    monkeypatch.setattr(replay, "controller", inspect)
    with pytest.raises(CalendarVerified):
        replay.run_window(
            {},
            {"split": "test"},
            2024,
            7,
            "base",
            0,
            dates,
            queue,
            lambda origin: day,
            tmp_path,
            tmp_path,
            ["joint0"],
        )
