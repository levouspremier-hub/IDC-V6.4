"""User-approved A2 maximal-count partition; necessary bounds never prove a schedule."""
from __future__ import annotations

import hashlib
import inspect
import math
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from contracts.cohorts import COHORT_MODEL_VERSION

PARTITION_VERSION: Final[Literal['independent-cohort-sharding-v2']] = COHORT_MODEL_VERSION
PARTITION_APPROVAL: Final = 'HO-user-approved-2026-10-23-A2'
ROOT = Path(__file__).resolve().parent.parent
RECIPE_PATHS = ('scenario/task_partition.py', 'idc_model/power_model.py',
                'idc_model/task_model.py', 'envs/idc_price_env.py',
                'safe_rl_v2/formal_train_loop.py')
PositiveInt = Annotated[StrictInt, Field(gt=0)]
Capacity = Annotated[float, Field(strict=True, gt=0., allow_inf_nan=False)]


class PartitionSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    version: Literal['independent-cohort-sharding-v2'] = PARTITION_VERSION
    approval: Literal['HO-user-approved-2026-10-23-A2'] = PARTITION_APPROVAL
    selection_rule: Literal['largest-feasible-count-hamilton-v1']
    server_seeds: tuple[StrictInt, ...]
    group_capacities: tuple[tuple[Capacity, ...], ...]
    source_hashes: tuple[tuple[str, str], ...]
    profile_capacity_ref: Capacity
    lower_micro: PositiveInt
    original_upper_micro: PositiveInt
    upper_micro: PositiveInt
    max_tasks_per_slot: StrictInt = 4
    work_unit_scale: StrictInt = 1_000_000
    duration_steps: StrictInt = 1
    deadline_steps: StrictInt = 2


def build_partition_spec() -> PartitionSpec:
    """Use the registered 0/1/2 master seeds + server offset 1, with live hardware.

    This only constructs deterministic hardware arrays, without Tasks, an env,
    scientific data, solver or policy. New hardware recipes require a new review.
    """
    from envs.idc_price_env import IDCPriceEnv20D
    from idc_model.task_model import IDCEnergyTaskModel

    env_defaults = inspect.signature(IDCPriceEnv20D.__init__).parameters
    model_defaults = inspect.signature(IDCEnergyTaskModel.__init__).parameters
    expected_env = dict(num_server_groups=20, server_group_size=1,
                        enable_server_group_model=False, max_task_load_per_server=.8)
    expected_model = dict(N=20, C_IDC=500., server_capacity_variation=.25)
    def differs(defaults, expected):
        return any(type(defaults[k].default) is not type(v) or defaults[k].default != v
                   for k, v in expected.items())
    if differs(env_defaults, expected_env) or differs(model_defaults, expected_model):
        raise ValueError('partition hardware recipe changed; new scientific approval is required')
    models = {seed: IDCEnergyTaskModel(server_seed=seed, task_seed=0) for seed in (0, 1, 2, 3)}
    capacities = tuple(tuple(float(v) for v in
        np.asarray(models[seed].C_server, dtype=np.float64)*.5*.8) for seed in (1, 2, 3))
    bound = min(2*max(Fraction(c) for c in row) for row in capacities)
    reference = float(models[0]._task_workload_capacity_ref())
    lower = math.ceil(.04*reference*.5*1_000_000)
    original_upper = math.floor(.25*reference*.5*1_000_000)
    upper = min(original_upper, int(bound*1_000_000))
    while Fraction(float(upper/1_000_000)) > bound:
        upper -= 1
    return PartitionSpec(selection_rule='largest-feasible-count-hamilton-v1',
        server_seeds=(1, 2, 3), group_capacities=capacities,
        profile_capacity_ref=reference,
        source_hashes=tuple((p, hashlib.sha256((ROOT/p).read_bytes()).hexdigest())
                            for p in RECIPE_PATHS),
        lower_micro=lower, original_upper_micro=original_upper, upper_micro=upper)


def validate_partition_spec(spec: PartitionSpec) -> PartitionSpec:
    if not isinstance(spec, PartitionSpec):
        raise ValueError('explicit versioned partition spec is required')
    value = PartitionSpec.model_validate({k: getattr(spec, k) for k in PartitionSpec.model_fields})
    if value != build_partition_spec():
        raise ValueError('partition spec differs from approved live hardware/source recipe')
    return value


def require_partition_server_seed(spec: PartitionSpec, seed: int) -> None:
    value = validate_partition_spec(spec)
    if type(seed) is not int or seed not in value.server_seeds:
        raise ValueError('server seed is outside the frozen partition proof domain')


def partition_aggregate_micro(aggregate_micro: int, *, spec: PartitionSpec) -> tuple[int, ...]:
    return _partition_validated_aggregate(aggregate_micro, validate_partition_spec(spec))


def partition_aggregate_slots(ledger, *, spec: PartitionSpec) -> tuple[tuple[int, ...], ...]:
    """Validate live immutable hardware once for this complete integer input batch."""
    value = validate_partition_spec(spec)
    values = tuple(ledger)
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError('slot ledger requires nonnegative integers')
    return tuple(() if v == 0 else _partition_validated_aggregate(v, value) for v in values)


def _partition_validated_aggregate(aggregate_micro: int, value: PartitionSpec) -> tuple[int, ...]:
    if type(aggregate_micro) is not int or aggregate_micro <= 0:
        raise ValueError('aggregate_micro must be a strictly positive integer')
    smallest = max(1, (aggregate_micro+value.upper_micro-1)//value.upper_micro)
    largest = min(value.max_tasks_per_slot, aggregate_micro//value.lower_micro)
    for count in range(largest, smallest-1, -1):
        base, extra = divmod(aggregate_micro, count)
        parts = tuple(base+int(i < extra) for i in range(count))
        if all(value.lower_micro <= p <= value.upper_micro for p in parts):
            return parts
    raise ValueError('aggregate cannot be conserved within approved work bounds and 4-task limit')
