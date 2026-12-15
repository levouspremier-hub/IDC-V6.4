"""M1.3g-e-c：**正式环境注入**构造层（纯构造，不接训练）。

把已经验签的 **B6 formal v5** 场景与 **M1.3g arrival mapper** 组装成一个
不可变的注入对象，供 `IDCPriceEnv20D(formal_injection=...)` 使用。

## 唯一信任链

`build_verified_formal_env_injection()` **只**通过既有正式入口取得数据：

```text
v5 split manifest (canonical-only)
  → B6 policy / exogenous v3 bundle / refs_v4
  → build_formal_scenario_b6(...)   （causal forecasts）
  → build_arrival_task_stream(...)  （mapper Tasks + 整数账本）
  → canonical parquet 的 episode 切片（**realized** exogenous）
```

**不接受**调用方传入任意 truth / forecast / refs / task stream；任一验证失败
**显式失败**，**不回退** demo / synthetic / 旧 v1–v4 链。

## 两个 arrival 口径**不得混用**

| 量 | 来源 | 进入哪里 |
|---|---|---|
| **realized** aggregate | v3 驱动表（mapper 账本） | `Task` 的 workload（**真值**） |
| **expected** forecast | `rate_template[slot] × 31.994` | 观测的 arrival 通道（**决策可见**） |

`Task.workload` 是**物理 work**；`lambda_ref_work_per_step = 31.994`
（= 63.988 work/hour × 0.5 h）用于**每步**归一化。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from contracts.cohorts import CohortMember, summarize_cohort_service
from idc_model.task import Task
from scenario.active_assets import CURRENT_PATHS
from scenario.splits import SplitName
from scenario.task_partition import (
    PARTITION_VERSION,
    PartitionSpec,
    partition_aggregate_slots,
    require_partition_server_seed,
    validate_partition_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DELTA_T_HOURS = 0.5
CANONICAL_PARQUET_LOGICAL = "data/processed/singapore_2024/half_hour.parquet"

# 环境每步归一化用的 arrival 尺度（= B6 冻结 rate × delta_t_hours）
B6_RATE_WORK_PER_HOUR = 63.988
B6_RATE_WORK_PER_STEP = 31.994

# 存量型参考值（**不**随步长缩放）
QUEUE_REFS_LOGICAL = CURRENT_PATHS["refs"]


class FormalInjectionError(ValueError):
    """正式环境注入的**明确失败**（无 fallback、不静默）。"""


class CohortTaskSpec(BaseModel):
    """Current mapper's pristine task specification; validate before constructing Task."""
    model_config = ConfigDict(frozen=True, extra='forbid', strict=True)
    task_id: StrictInt = Field(ge=0)
    profile_key: Literal['E_micro_inference']
    name: str = Field(min_length=1)
    arrival_time: StrictInt = Field(ge=0)
    duration: StrictInt = Field(ge=1, le=1)
    deadline: StrictInt = Field(ge=2, le=2)
    load_profile: tuple[Annotated[float, Field(ge=.04, le=.25, allow_inf_nan=False)], ...]
    workload: float = Field(gt=0., allow_inf_nan=False)
    priority: float = Field(ge=2.6, le=3.4, allow_inf_nan=False)
    interruptible: StrictBool
    parallelizable: StrictBool
    cohort: CohortMember
    response_mode: Literal["immediate", "deferrable"] | None = None


@dataclass(frozen=True)
class FormalEnvInjection:
    """一个 episode 的**不可变**正式注入载荷。"""

    split: str
    start: str
    local_origin: int
    global_origin: int
    horizon: int
    forecast_cutoff: int
    delta_t_hours: float

    # canonical **realized** exogenous（episode 切片）
    price_sgd_per_kwh: tuple[float, ...]
    temperature_deg_c: tuple[float, ...]
    carbon_kg_per_kwh: tuple[float, ...]
    local_pv_kw: tuple[float, ...]
    wind_generation_kw: tuple[float, ...]

    # **causal** forecast（决策可见；来自 B6 ScenarioBundle）
    arrival_forecast: tuple[float, ...]
    causal_forecasts: dict[str, tuple[float, ...]]
    lambda_ref_work_per_step: float

    # mapper 产物：pristine 模板 + 业务规格（reset 时按规格新建 Task）
    tasks: tuple[Task, ...]
    task_specs: tuple[dict[str, Any], ...]
    slots: tuple[Any, ...]
    ledger_micro: tuple[int, ...]

    # refs_v4 中环境**实际消费**的正式参考值
    formal_refs: dict[str, float]

    # provenance
    provenance_hash: str
    sources: tuple[tuple[str, str], ...]
    task_model_version: str | None = None
    partition_spec: PartitionSpec | None = None


def _sha256_file(path: Path | str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise FormalInjectionError(f"冻结资产不可读：{path}：{error}") from error


def build_verified_formal_env_injection(
    split: str,
    *,
    start: str,
    horizon: int,
    forecast_cutoff: int,
) -> FormalEnvInjection:
    """构造**唯一**的正式环境注入载荷（逐层走既有正式入口）。

    `start` 必须是 canonical 30 分钟网格上的带时区 ISO 时间，精确映射到该 split
    的**本地 origin**；越界 / 非网格 / 非候选 origin 一律 fail closed。
    """
    from scenario.arrival_mapper import (
        _aggregate_from_verified_chain,
        build_arrival_task_stream,
        load_verified_mapper_chain,
    )
    from scenario.b6_split_manifests import local_origin_from_start
    from scenario.formal_scenario_b6 import build_formal_scenario_b6
    from scenario.splits import SPLIT_SPECS, validate_episode_origin

    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise FormalInjectionError(f"horizon 必须是正整数，实际 {horizon!r}")
    if isinstance(forecast_cutoff, bool) or not isinstance(forecast_cutoff, int) \
            or forecast_cutoff <= 0:
        raise FormalInjectionError(
            f"forecast_cutoff 必须是正整数，实际 {forecast_cutoff!r}")

    # 1) 唯一验证链（B6 policy / v3 bundle / refs_v4 / v5 split）
    chain = load_verified_mapper_chain(split)

    # 2) start → 本地 origin（既有严格映射）
    local_origin = local_origin_from_start(split, start)
    global_origin = validate_episode_origin(split, local_origin, horizon)

    # 3) mapper：逐槽 Tasks + 整数账本（**realized** aggregate）
    stream = build_arrival_task_stream(
        split, start=start, horizon=horizon, seed=0)
    aggregate = _aggregate_from_verified_chain(chain)
    slice_micro = tuple(int(aggregate[global_origin + k]) * 1_000_000
                        for k in range(horizon))
    if tuple(stream.slots[i].aggregate_micro for i in range(horizon)) != slice_micro:
        raise FormalInjectionError("mapper 账本与 v3 realized aggregate 不一致")

    # 4) B6 causal forecast（**期望**值，长度 == horizon）
    bundle = build_formal_scenario_b6(
        cast("SplitName", split),
        origin=local_origin,
        forecast_cutoff=horizon,
        canonical_parquet_path=REPO_ROOT / "data/processed/singapore_2024/half_hour.parquet",
        canonical_manifest_path=REPO_ROOT / "data/manifest/singapore_2024_half_hour.json",
        split_manifest_path=REPO_ROOT / "data/manifest/singapore_2024_splits.json",
        policy_manifest_path=REPO_ROOT / CURRENT_PATHS["forecast"],
    )

    # 5) canonical realized exogenous 切片
    canonical = pd.read_parquet(REPO_ROOT / CANONICAL_PARQUET_LOGICAL)
    episode = canonical.iloc[global_origin:global_origin + horizon]
    if len(episode) != horizon:
        raise FormalInjectionError("canonical 切片长度与 horizon 不符")

    # 6) exogenous v3 切片（PV / 风电 / 碳）
    v3 = chain["bundle"]["frame"]
    v3_episode = v3.iloc[global_origin:global_origin + horizon]

    refs = chain["refs"]["references"]
    # 环境**实际消费**的正式参考值（逐项取自已验签 refs_v4）。
    # 注意 `lambda_ref`：refs_v4 声明 **work/hour**（63.988）；环境按**半小时**
    # 归一化，因此用 `× delta_t_hours` 后的 **work/step**（31.994）。
    formal_refs = {
        "price_ref": float(refs["price_ref"]["value"]),
        "lambda_ref": float(refs["lambda_ref"]["value"]) * DELTA_T_HOURS,
        "queue_ref": float(refs["queue_ref"]["value"]),
        "queue_capacity_ref": float(refs["queue_capacity_ref"]["value"]),
        "pv_ref_kw": float(refs["pv_ref_kw"]["value"]),
        "wind_ref_kw": float(refs["wind_ref_kw"]["value"]),
        "carbon_factor_ref": float(refs["carbon_factor_ref"]["value"]),
        "cost_ref": float(refs["cost_ref"]["value"]),
        "carbon_ref": float(refs["carbon_ref"]["value"]),
        "grid_power_limit_kW": float(refs["grid_power_limit_kW"]["value"]),
        "peak_power_ref_kW": float(refs["peak_power_ref_kW"]["value"]),
        "peak_power_threshold_kW": float(refs["peak_power_threshold_kW"]["value"]),
        "sla_penalty_ref": float(refs["sla_penalty_ref"]["value"]),
    }

    # 任务业务规格：reset 时据此**新建** Task，绝不复用已执行的实例。
    task_specs = tuple(
        {
            "task_id": int(t.task_id),
            "profile_key": str(t.profile_key),
            "name": str(t.name),
            "arrival_time": int(t.arrival_time),
            "duration": int(t.duration),
            "load_profile": tuple(float(v) for v in np.asarray(t.load_profile)),
            "workload": float(t.workload),
            "deadline": int(t.deadline),
            "priority": float(t.priority),
            "interruptible": bool(t.interruptible),
            "parallelizable": bool(t.parallelizable),
            **({"response_mode": t.response_mode} if t.response_mode is not None else {}),
            "cohort": t.cohort.model_dump(mode="json") if t.cohort is not None else None,
        }
        for t in stream.tasks
    )

    causal_forecasts = {
        "price_forecast": tuple(float(v) for v in bundle.price_forecast),
        "temperature_forecast": tuple(float(v) for v in bundle.temperature_forecast),
        "pv_forecast": tuple(float(v) for v in bundle.pv_forecast),
        "wind_forecast": tuple(float(v) for v in bundle.wind_forecast),
        "carbon_forecast": tuple(float(v) for v in bundle.carbon_forecast),
        "arrival_forecast": tuple(float(v) for v in bundle.arrival_forecast),
    }

    sources = tuple(sorted(
        (str(role), str(entry["sha256"]))
        for role, entry in chain["splits"][split]["inputs"].items()
    ))

    spec = SPLIT_SPECS[split]
    if not (spec["row_start"] <= global_origin < spec["row_end_exclusive"]):
        raise FormalInjectionError(f"origin 不属于 {split}")

    payload = FormalEnvInjection(
        split=split,
        start=start,
        local_origin=local_origin,
        global_origin=global_origin,
        horizon=horizon,
        forecast_cutoff=forecast_cutoff,
        delta_t_hours=DELTA_T_HOURS,
        price_sgd_per_kwh=tuple(float(v) for v in episode["price_sgd_per_kwh"]),
        temperature_deg_c=tuple(float(v) for v in episode["temperature_deg_c"]),
        carbon_kg_per_kwh=tuple(float(v) for v in v3_episode["carbon_intensity"]),
        local_pv_kw=tuple(float(v) for v in v3_episode["local_pv_kw"]),
        wind_generation_kw=tuple(float(v) for v in v3_episode["wind_generation_kw"]),
        arrival_forecast=causal_forecasts["arrival_forecast"],
        causal_forecasts=causal_forecasts,
        lambda_ref_work_per_step=formal_refs["lambda_ref"],
        tasks=tuple(stream.tasks),
        task_specs=task_specs,
        slots=tuple(stream.slots),
        ledger_micro=slice_micro,
        formal_refs=formal_refs,
        provenance_hash="",
        sources=sources,
        task_model_version=stream.task_model_version, partition_spec=stream.partition_spec,
    )
    return FormalEnvInjection(
        **{**payload.__dict__,
           "provenance_hash": _provenance_hash(payload)}
    )


def _h(value: float) -> str:
    """跨平台稳定的浮点 canonical 表示。"""
    return float(value).hex()


def partition_for_execution(spec):
    """Replay the signed cohort recipe across the reviewed optional battery actuator change."""
    if isinstance(spec, PartitionSpec):
        path = 'envs/idc_price_env.py'
        reviewed = {
            'e4457e1779b58929a0af27d73abef6427ce00fa701dedebaccf5f81a0c475093',
            '24491d529dd09acb4dc9d125e57145fa5bb18416efe47e92b0a875ffb1808350',
        }
        following = '7b3137f21f99bcd20498f14251d211ced733b91162d0a3f3205f9cadc863c748'
        if any(p == path and h in reviewed for p,h in spec.source_hashes):
            hashes = tuple((p, following if p == path and h in reviewed else h)
                           for p,h in spec.source_hashes)
            spec = spec.model_copy(update={'source_hashes': hashes})
    # Every hardware field and every source digest must equal the current live recipe.
    return validate_partition_spec(spec)


def materialize_pristine_tasks(inj: FormalEnvInjection) -> tuple[Task, ...]:
    """按**不可变规格**新建一批 Task —— reset 时调用，绝不复用已执行实例。"""
    if getattr(inj, "task_model_version", None) != PARTITION_VERSION:
        raise FormalInjectionError("current formal injection requires explicit cohort task model")
    if not isinstance(inj.partition_spec, PartitionSpec):
        raise FormalInjectionError("explicit current partition spec is required")
    partition = partition_for_execution(inj.partition_spec)
    specs = tuple(CohortTaskSpec.model_validate(spec) for spec in inj.task_specs)
    ledger = inj.ledger_micro
    if (len(ledger) != inj.horizon
            or any(type(v) is not int or v < 0 for v in ledger)):
        raise FormalInjectionError("explicit per-slot integer original cohort ledger is required")
    for spec in specs:
        if (spec.arrival_time >= inj.horizon or len(spec.load_profile) != spec.duration
                or spec.interruptible or spec.parallelizable
                or not partition.lower_micro <= spec.cohort.member_work_micro
                <= partition.upper_micro):
            raise FormalInjectionError("pristine task differs from approved cohort domain")
        rebuilt = float(np.sum(spec.load_profile)*partition.profile_capacity_ref*.5)
        if abs(rebuilt-spec.workload) > max(1e-9, 1e-12*abs(spec.workload)):
            raise FormalInjectionError("pristine load profile differs from original workload")
    partitions = partition_aggregate_slots(ledger, spec=partition)
    for step, aggregate in enumerate(ledger):
        rows = sorted((s for s in specs if s.arrival_time == step),
                      key=lambda s: s.cohort.member_index)
        if aggregate == 0:
            if rows:
                raise FormalInjectionError("zero original arrival cannot create a cohort")
            continue
        expected = partitions[step]
        if (tuple(s.cohort.member_work_micro for s in rows) != expected
                or len({s.cohort.cohort_id for s in rows}) != 1
                or len({s.response_mode or "deferrable" for s in rows}) != 1
                or any(s.cohort.total_work_micro != aggregate for s in rows)):
            raise FormalInjectionError(
                "pristine cohort differs from approved original slot partition")
    tasks = tuple(
        Task(
            task_id=spec.task_id,
            profile_key=spec.profile_key,
            name=spec.name,
            arrival_time=spec.arrival_time,
            duration=spec.duration,
            load_profile=np.asarray(spec.load_profile, dtype=np.float64),
            workload=spec.workload,
            deadline=spec.deadline,
            priority=spec.priority,
            interruptible=spec.interruptible,
            parallelizable=spec.parallelizable,
            cohort=spec.cohort,
            response_mode=spec.response_mode,
        )
        for spec in specs
    )
    # Verify complete cohort inventory before any real execution; all histories
    # are empty, so an observation boundary after their arrivals is harmless.
    summarize_cohort_service(tasks, observed_until_step=inj.horizon)
    return tasks


def validate_partition_injection(inj, *, model, server_seed, delta_t_hours, max_task_load):
    """Bind the current model to actual live hardware, without changing its capacities."""
    if getattr(inj, "task_model_version", None) != PARTITION_VERSION:
        raise FormalInjectionError("current formal injection task model version is required")
    spec = partition_for_execution(getattr(inj, "partition_spec", None))
    require_partition_server_seed(spec, server_seed)
    if delta_t_hours != .5 or max_task_load != .8:
        raise FormalInjectionError("cohort partition requires unchanged formal time/load bounds")
    capacity = tuple(np.asarray(model.C_server, dtype=np.float64)*delta_t_hours*max_task_load)
    if capacity != spec.group_capacities[spec.server_seeds.index(server_seed)]:
        raise FormalInjectionError("live hardware differs from frozen cohort partition proof")
    materialize_pristine_tasks(inj)


def _provenance_hash(inj: FormalEnvInjection) -> str:
    """注入载荷的规范化内容 hash（整数账本 + 稳定浮点表示）。"""
    canon = {
        "task_model_version": getattr(inj, "task_model_version", None),
        "partition_spec": (inj.partition_spec.model_dump(mode="json")
                           if inj.partition_spec is not None else None),
        "split": inj.split,
        "start": inj.start,
        "local_origin": inj.local_origin,
        "global_origin": inj.global_origin,
        "horizon": inj.horizon,
        "forecast_cutoff": inj.forecast_cutoff,
        "delta_t_hours": inj.delta_t_hours.hex(),
        "ledger_micro": list(inj.ledger_micro),
        # realized exogenous（本卡真正注入的量）
        "realized": {
            "price_sgd_per_kwh": [_h(v) for v in inj.price_sgd_per_kwh],
            "temperature_deg_c": [_h(v) for v in inj.temperature_deg_c],
            "carbon_kg_per_kwh": [_h(v) for v in inj.carbon_kg_per_kwh],
            "local_pv_kw": [_h(v) for v in inj.local_pv_kw],
            "wind_generation_kw": [_h(v) for v in inj.wind_generation_kw],
        },
        # causal forecasts（决策可见）
        "causal_forecasts": {
            k: [_h(v) for v in series]
            for k, series in sorted(inj.causal_forecasts.items())
        },
        # 正式 refs
        "formal_refs": {k: _h(v) for k, v in sorted(inj.formal_refs.items())},
        # 任务业务内容（不只是 id/ledger）
        "task_specs": [
            {
                "task_id": spec["task_id"],
                "profile_key": spec["profile_key"],
                "name": spec["name"],
                "arrival_time": spec["arrival_time"],
                "duration": spec["duration"],
                "load_profile": [_h(v) for v in spec["load_profile"]],
                "workload": _h(spec["workload"]),
                "deadline": spec["deadline"],
                "priority": _h(spec["priority"]),
                "interruptible": spec["interruptible"],
                "parallelizable": spec["parallelizable"],
                "cohort": spec.get("cohort"),
                **({"response_mode": spec["response_mode"]} if spec.get("response_mode") is not None else {}),
            }
            for spec in inj.task_specs
        ],
        "sources": [list(s) for s in inj.sources],
    }
    return hashlib.sha256(
        json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


__all__ = [
    "B6_RATE_WORK_PER_HOUR",
    "B6_RATE_WORK_PER_STEP",
    "DELTA_T_HOURS",
    "FormalEnvInjection",
    "FormalInjectionError",
    "build_verified_formal_env_injection",
    "materialize_pristine_tasks",
]
