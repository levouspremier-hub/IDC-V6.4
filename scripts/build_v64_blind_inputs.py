"""Build a separate 2025 evaluation dataset using the frozen 2024 observation and task laws."""

import json
import pickle
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from scenario.arrival_mapper import canonical_mapper_manifest_path, map_arrival_slot
from scenario.env_injection import _provenance_hash, materialize_pristine_tasks, partition_for_execution
from scenario.exogenous_drivers import carbon_intensity, generate_arrival
from scenario.exogenous_drivers_b6 import expected_arrival, load_v2_arrival_template
from scenario.forecast import seasonal_naive_forecast
from scenario.formal_scenario import pv_forecast, wind_forecast
from scripts.audit_grid_pv_training import sha
from scripts.ranked_experiment import atomic_json, digest
from scripts.ranked_train_inputs import ROOT, load_input

SPEC = ROOT / "configs/experiments/v64-blind-2025.json"
OUT = ROOT / "runs/v64_blind_inputs25"
ZONE = "Asia/Singapore"


def market_weather(spec):
    raw = ROOT / "data/raw/v64_blind_2025"
    files = dict(
        price=raw / "USEP_2025.zip",
        weather=raw / "era5.csv",
        load=ROOT / "data/raw/singapore_2024/sasea_demand_2024.zip",
    )
    if {k: sha(p) for k, p in files.items()} != spec["raw_sha256"]:
        raise ValueError("raw data changed")
    with zipfile.ZipFile(files["price"]) as archive:
        months = [pd.read_csv(archive.open(f"USEP_{m}-2025.csv")) for m in ("Feb", "Mar")]
    price = pd.concat(months, ignore_index=True)
    if set(price["INFORMATION TYPE"]) != {"USEP"} or not price["PERIOD"].between(1, 48).all():
        raise ValueError("invalid settlement product or period")
    period = pd.to_datetime(price["DATE"], format="%d-%b-%Y") + pd.to_timedelta(
        (price["PERIOD"] - 1) * 30, unit="m"
    )
    price.index = pd.DatetimeIndex(period).tz_localize(ZONE)
    if not price.index.equals(
        pd.date_range("2025-02-01", "2025-04-01", freq="30min", tz=ZONE, inclusive="left")
    ):
        raise ValueError("price timeline has gaps or repeated rows")
    means = price["USEP ($/MWh)"].groupby(price.index.strftime("%Y-%m")).mean().round(2).to_dict()
    if means != spec["validation_monthly_mean_sgd_mwh"]:
        raise ValueError("price file disagrees with EMC monthly averages")
    index = pd.date_range(
        spec["history_start"],
        pd.Timestamp(spec["last_settlement_date"]) + pd.Timedelta(days=1),
        freq="30min",
        tz=ZONE,
        inclusive="left",
    )
    with zipfile.ZipFile(files["load"]) as archive:
        demand = pd.read_csv(
            archive.open("data/raw/raw_SGP_demand.csv"), parse_dates=["datetime"]
        ).set_index("datetime")
    demand = demand.loc[spec["history_start"] : spec["last_settlement_date"]].tz_localize(ZONE)
    if not demand.index.equals(index):
        raise ValueError("system demand timeline is incomplete")
    meta = pd.read_csv(files["weather"], nrows=1).iloc[0]
    if (meta.timezone, meta.latitude, meta.longitude, meta.utc_offset_seconds) != (
        ZONE,
        1.5,
        103.75,
        28800,
    ):
        raise ValueError("weather grid or timestamp convention changed")
    weather = (
        pd.read_csv(files["weather"], skiprows=3, parse_dates=["time"])
        .set_index("time")
        .tz_localize(ZONE)
    )
    hours = index.floor("h")
    if not weather.index.is_unique or not hours.isin(weather.index).all():
        raise ValueError("ERA5 hour missing or repeated")
    frame = pd.DataFrame(index=index)
    frame["price"] = price["USEP ($/MWh)"].loc[index] / 1000
    frame["load"] = demand.system_demand
    for k, col in [
        ("temp", "temperature_2m (°C)"),
        ("wind", "wind_speed_10m (m/s)"),
        ("ghi", "shortwave_radiation (W/m²)"),
    ]:
        frame[k] = weather.loc[hours, col].to_numpy()
    if not np.isfinite(frame).all().all():
        raise ValueError("nonfinite source values")
    return frame


def task_spec(t):
    fields = (
        "task_id",
        "profile_key",
        "name",
        "arrival_time",
        "duration",
        "workload",
        "deadline",
        "priority",
        "interruptible",
        "parallelizable",
    )
    spec = {key: getattr(t, key) for key in fields}
    spec.update(
        load_profile=tuple(map(float, t.load_profile)), cohort=t.cohort.model_dump(mode="json")
    )
    if t.response_mode is not None:
        spec["response_mode"] = t.response_mode
    return spec


def injection(frame, origin, ledger, expected, anchor, mapper, source_ids):
    day = frame.iloc[origin : origin + 48]
    start = day.index[0]
    global_origin = int((start - pd.Timestamp("2024-01-01", tz=ZONE)) / pd.Timedelta(minutes=30))

    def lag(k):
        return seasonal_naive_forecast(frame[k].to_numpy(), origin=origin, forecast_cutoff=48)

    arrival = tuple(map(float, expected[origin : origin + 48]))
    carbon = tuple(map(float, carbon_intensity(48)))
    forecasts = dict(
        price_forecast=lag("price"),
        temperature_forecast=lag("temp"),
        pv_forecast=pv_forecast(day.index, lag("ghi"), lag("temp"), lag("wind")),
        wind_forecast=wind_forecast(lag("wind")),
        carbon_forecast=carbon,
        arrival_forecast=arrival,
    )
    slots = tuple(
        map_arrival_slot(
            "test",
            origin=origin,
            slot_index=global_origin + i,
            arrival_step=i,
            seed=0,
            aggregate_micro=int(a) * 1_000_000,
            payload=mapper,
        )
        for i, a in enumerate(ledger[origin : origin + 48])
    )
    tasks = tuple(t for s in slots for t in s.tasks)
    obj = replace(
        anchor,
        split="test",
        start=start.isoformat(),
        local_origin=origin,
        global_origin=global_origin,
        price_sgd_per_kwh=tuple(day.price),
        temperature_deg_c=tuple(day.temp),
        carbon_kg_per_kwh=carbon,
        local_pv_kw=pv_forecast(day.index, day.ghi, day.temp, day.wind),
        wind_generation_kw=wind_forecast(day.wind),
        causal_forecasts=forecasts,
        arrival_forecast=arrival,
        ledger_micro=tuple(s.aggregate_micro for s in slots),
        slots=slots,
        tasks=tasks,
        task_specs=tuple(task_spec(t) for t in tasks),
        sources=source_ids,
        provenance_hash="",
    )
    materialize_pristine_tasks(obj)
    return replace(obj, provenance_hash=_provenance_hash(obj))


def main():
    spec = json.loads(SPEC.read_text())
    frame = market_weather(spec)
    anchor = load_input(48)
    mapper_path = canonical_mapper_manifest_path()
    mapper = json.loads(mapper_path.read_text())
    if mapper["task_partition"] != anchor.partition_spec.model_dump(mode="json"):
        raise ValueError("mapper differs from the frozen training partition")
    mapper["task_partition"] = partition_for_execution(anchor.partition_spec).model_dump(mode="json")
    intensity_path = ROOT / "data/manifest/m13f_arrival_intensity_policy_v1.json"
    intensity = json.loads(intensity_path.read_text())
    template = load_v2_arrival_template()
    expected = expected_arrival(frame.index, template, intensity)
    realized = generate_arrival(
        frame.index,
        template,
        seed=spec["workload_seed"],
        mean_per_half_hour=intensity["main_expected_amount_work_per_half_hour"],
    )
    if min(realized) <= 0 or digest(anchor.formal_refs) != digest(load_input(96).formal_refs):
        raise ValueError("workload domain or frozen references changed")
    sources = tuple(
        sorted(
            {
                **spec["raw_sha256"],
                "blind_2025_protocol": sha(SPEC),
                "mapper": sha(mapper_path),
                "intensity": sha(intensity_path),
                "template": digest(template.tolist()),
                "frozen_refs": digest(anchor.formal_refs),
                "builder": sha(Path(__file__)),
            }.items()
        )
    )
    OUT.mkdir(exist_ok=False)
    index = {}
    for origin in range(48, len(frame), 48):
        inj = injection(frame, origin, realized, expected, anchor, mapper, sources)
        out = OUT / f"{origin}.pkl"
        out.write_bytes(pickle.dumps(inj, protocol=4))
        issued = frame.index[origin]
        index[str(origin)] = dict(
            sha256=sha(out),
            provenance=inj.provenance_hash,
            start=inj.start,
            forecast_source="frozen 48-slot seasonal naive and B6 expected arrivals",
            history_start=frame.index[origin - 48].isoformat(),
            issued_at=issued.isoformat(),
            history_end_exclusive=issued.isoformat(),
            visible_until_exclusive=(issued + pd.Timedelta(days=1)).isoformat(),
        )
    atomic_json(OUT / "inputs.json", index)
    atomic_json(
        OUT / "dataset.json",
        dict(
            spec=sha(SPEC),
            sha_inputs=sha(OUT / "inputs.json"),
            sources=dict(sources),
            daily_origins=len(index),
            market_weather_halfhours=len(frame),
            time_zone=ZONE,
            workload_seed=spec["workload_seed"],
            expected_mean=float(expected.mean()),
            price_monthly_check=spec["validation_monthly_mean_sgd_mwh"],
        ),
    )
    frame.to_parquet(OUT / "market_weather.parquet")
    print(len(index), "verified 2025 test days", sha(OUT / "inputs.json"))


if __name__ == "__main__":
    main()
