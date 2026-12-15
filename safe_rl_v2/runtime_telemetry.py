"""Bounded runtime measurements; never consume the algorithm's random stream."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import math
import time


class DiagnosticBudgetExceeded(RuntimeError):
    """An incomplete diagnostic, never an admission success."""


class StageTimings:
    def __init__(self, sample_limit=4096, *, step_budget=None, wall_budget_s=None):
        if sample_limit < 1:
            raise ValueError("sample_limit must be positive")
        if step_budget is not None and (not isinstance(step_budget, int) or step_budget < 1):
            raise ValueError("step_budget must be a positive integer")
        if wall_budget_s is not None and (not math.isfinite(wall_budget_s) or wall_budget_s <= 0):
            raise ValueError("wall budget must be positive and finite")
        self.sample_limit = sample_limit
        self.rows = {}
        self.steps = 0
        self.slow_solves = []
        self.step_budget = step_budget
        self.wall_budget_s = wall_budget_s
        self.started = time.perf_counter()

    def record(self, stage, duration):
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("duration must be nonnegative and finite")
        row = self.rows.setdefault(stage, {"count": 0, "total_s": 0.0, "max_s": 0.0, "samples": []})
        row["count"] += 1
        row["total_s"] += duration
        row["max_s"] = max(row["max_s"], duration)
        samples = row["samples"]
        if len(samples) < self.sample_limit:
            samples.append(duration)
        else:
            position = (
                int.from_bytes(
                    hashlib.sha256(f"{stage}:{row['count']}".encode()).digest()[:8], "big"
                )
                % row["count"]
            )
            if position < self.sample_limit:
                samples[position] = duration

    def summary(self):
        result = {}
        for stage, row in self.rows.items():
            samples = sorted(row["samples"])

            def quantile(q, samples=samples):
                index = (len(samples) - 1) * q
                lo = math.floor(index)
                hi = math.ceil(index)
                return samples[lo] + (samples[hi] - samples[lo]) * (index - lo)

            result[stage] = {k: row[k] for k in ("count", "total_s", "max_s")}
            result[stage].update(
                sample_count=len(samples),
                p50_s=quantile(0.5),
                p95_s=quantile(0.95),
                quantile_scope="deterministic_bounded_reservoir",
            )
        return result

    def observe_corrector(self, info, observation, raw_action):
        import numpy as np

        audit = info.get("inventory_audit") or {}
        for key in (
            "model_build_time_s",
            "stage_b_transform_time_s",
            "stage_a_certificate_time_s",
            "stage_b_certificate_time_s",
        ):
            if audit.get(key) is not None:
                self.record(key, float(audit[key]))
        duration = info.get("correction_total_wall_s")
        if duration is None:
            return
        if float(duration) >= 0.25:

            def digest(value):
                array = np.ascontiguousarray(value)
                return hashlib.sha256(
                    str((array.dtype.str, array.shape)).encode() + array.tobytes()
                ).hexdigest()

            self.slow_solves.append(
                {
                    "elapsed_s": float(duration),
                    "transition": self.steps,
                    "observation_sha256": digest(observation),
                    "raw_action_sha256": digest(raw_action),
                    **{key: info.get(key) for key in ("stage_a_status", "stage_b_status")},
                    **{
                        key: audit.get(key)
                        for key in (
                            "stage_a_mip_node_count",
                            "stage_b_mip_node_count",
                            "stage_a_message",
                            "stage_b_message",
                        )
                    },
                }
            )
            self.slow_solves.sort(key=lambda row: row["elapsed_s"], reverse=True)
            del self.slow_solves[64:]

    def check_budget(self, phase):
        if (
            self.wall_budget_s is not None
            and time.perf_counter() - self.started >= self.wall_budget_s
        ):
            raise DiagnosticBudgetExceeded(f"wall budget exhausted at {phase}; steps={self.steps}")
        if (
            phase == "before_step"
            and self.step_budget is not None
            and self.steps >= self.step_budget
        ):
            raise DiagnosticBudgetExceeded(
                f"step budget exhausted before transition {self.steps + 1}"
            )

    def completed_step(self):
        self.steps += 1


ACTIVE = contextvars.ContextVar("idc_runtime_timings", default=None)


@contextlib.contextmanager
def profiling(**kwargs):
    timing = StageTimings(**kwargs)
    token = ACTIVE.set(timing)
    try:
        yield timing
    finally:
        ACTIVE.reset(token)


@contextlib.contextmanager
def measure(stage):
    timing = ACTIVE.get()
    if timing is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        timing.record(stage, time.perf_counter() - started)


def timed(stage):
    """Instrument an existing operation without changing its arguments or results."""
    import functools

    def decorate(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            with measure(stage):
                return function(*args, **kwargs)

        return call

    return decorate


class TrainingStopRequested(RuntimeError):
    """Signal stop: recover from the last complete update boundary only."""
