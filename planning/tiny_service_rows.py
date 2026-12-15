"""Exact power-of-two copies keep tiny mandatory current service visible natively."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from planning.certificates import PRIMAL_WITNESS_TOLERANCE
from planning.task_domain import TaskExecutionDomain

TINY_SERVICE_ROWS_VERSION = "exact-binary-row-and-current-allocation-units-v3-capped"


def verified_tiny_current_service_rows(
    *, snapshot, task_domain, matrix, row_names, row_lower, row_upper, lb, ub, integrality
):
    """Append equivalent original rows; never change task work or native tolerances.

    Only an original full-current-work equality and all original binary group
    support rows are copied. A bounded exact binary scale normalizes the positive
    RHS while preserving each binary64 coefficient and bound as a rational.
    Unsupported premises return no rows; original certification remains required.
    """
    audit = dict(
        version=TINY_SERVICE_ROWS_VERSION,
        verified=False,
        native_extra_rows=0,
        original_model_unchanged=True,
    )
    try:

        def require(condition, reason):
            if not condition:
                raise ValueError(reason)

        d = task_domain
        require(
            isinstance(d, TaskExecutionDomain)
            and d.snapshot is snapshot
            and matrix.shape == (len(row_names), d.n_variables)
            and len(set(row_names)) == len(row_names)
            and len(row_lower) == len(row_upper) == len(row_names)
            and all(np.asarray(v).shape == (d.n_variables,) for v in (lb, ub, integrality)),
            "original_tiny_service_domain",
        )
        index = {name: r for r, name in enumerate(row_names)}
        cuts, tasks = [], []
        for i in d.single:
            work = snapshot.tasks[i].remaining_work
            if not (math.isfinite(work) and 0.0 < work <= PRIMAL_WITNESS_TOLERANCE):
                continue
            # Keep the established coefficient ceiling. A smaller positive work
            # need not reach order one: capped equivalent scaling still exposes
            # its actual required service without discarding it or changing rows.
            exponent = min(-math.frexp(work)[1], 40)
            require(0 <= exponent <= 40, "outside_bounded_exact_binary_row_scale")
            factor = math.ldexp(1.0, exponent)
            current = [(i * d.G + g) * d.H for g in range(d.G)]
            r = index[f"known_service_progress_bounds[{i},0]"]
            if not (row_lower[r] == row_upper[r] == work):
                continue
            require(
                np.all(np.asarray(lb)[current] >= 0.0)
                and np.all(np.asarray(ub)[current] >= np.asarray(lb)[current]),
                "original_nonnegative_tiny_service",
            )
            expected = [(r, {c: 1.0 for c in current}, work, work)]
            for g, c in enumerate(current):
                selector = d.group(i, g, 0)
                require(
                    integrality[selector] == 1 and 0.0 <= lb[selector] <= ub[selector] <= 1.0,
                    "original_binary_support",
                )
                maximum = min(
                    work, snapshot.tasks[i].max_rate_work_per_step, snapshot.group_work_capacity[g]
                )
                require(math.isfinite(maximum) and maximum >= 0.0, "original_tiny_service_scale")
                expected.append(
                    (
                        index[f"task_group_support[{i},{g},0]"],
                        {c: 1.0, selector: -maximum},
                        -np.inf,
                        0.0,
                    )
                )
            for r, row, lower, upper in expected:
                actual = matrix.getrow(r)
                encoded = {
                    int(c): float(v) for c, v in zip(actual.indices, actual.data, strict=True)
                }
                require(
                    encoded == row and row_lower[r] == lower and row_upper[r] == upper,
                    "original_required_service_template",
                )
                scaled = {c: v * factor for c, v in row.items()}
                require(
                    all(
                        math.isfinite(scaled[c])
                        and Fraction(scaled[c]) == Fraction(v) * Fraction(factor)
                        for c, v in row.items()
                    ),
                    "inexact_binary_coefficient_scale",
                )
                sides = [v * factor for v in (lower, upper)]
                require(
                    all(
                        not math.isfinite(v)
                        or (math.isfinite(new) and Fraction(new) == Fraction(v) * Fraction(factor))
                        for v, new in zip((lower, upper), sides, strict=True)
                    ),
                    "inexact_binary_bound_scale",
                )
                cuts.append(
                    dict(
                        row=scaled,
                        row_lower=sides[0],
                        row_upper=sides[1],
                        original_row=r,
                        factor=factor,
                    )
                )
            tasks.append(i)
        return cuts, {
            **audit,
            "verified": bool(cuts),
            "native_extra_rows": len(cuts),
            "tasks": tasks,
            "all_original_points_preserved": True,
            "exact_binary_scaling": True,
        }
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        return [], {**audit, "reason": str(error)}


def scale_tiny_service_columns(*, cuts, matrix, objective, bounds, integrality):
    """Use x=units*y only on continuous current columns; prove exact binary conversion."""
    from scipy.optimize import Bounds

    def require(condition, reason):
        if not condition:
            raise ValueError(reason)

    count = matrix.shape[1]
    units = np.ones(count)
    if not cuts:
        return units, objective, matrix, bounds, dict(applied=False, columns=[])
    cost = np.asarray(objective)
    integer = np.asarray(integrality)
    lower, upper = np.asarray(bounds.lb), np.asarray(bounds.ub)
    require(
        cost.shape == integer.shape == lower.shape == upper.shape == (count,)
        and cost.dtype == lower.dtype == upper.dtype == matrix.data.dtype == np.float64
        and np.isfinite(matrix.data).all()
        and np.isfinite(cost).all()
        and not np.isnan(lower).any()
        and not np.isnan(upper).any()
        and np.all(lower <= upper),
        "invalid_original_task_unit_domain",
    )
    for cut in cuts:
        factor = cut["factor"]
        require(
            type(factor) is float
            and math.isfinite(factor)
            and 1.0 <= factor <= 2.0**40
            and math.frexp(factor)[0] == 0.5,
            "nonbinary_task_row_factor",
        )
        if cut["row_lower"] != cut["row_upper"] or not cut["row_lower"] > 0.0:
            continue
        for c in cut["row"]:
            require(
                integer[c] == 0 and cut["row"][c] == factor and units[c] in (1.0, 1.0 / factor),
                "noncontinuous_or_conflicting_task_units",
            )
            units[c] = 1.0 / factor
    selected = np.flatnonzero(units != 1.0)
    require(selected.size > 0, "missing_required_current_task_columns")
    scaled = matrix.copy()
    factors = units[scaled.indices]
    scaled.data *= factors
    converted_cost = cost * units
    converted_lower, converted_upper = lower / units, upper / units
    require(
        np.isfinite(scaled.data).all()
        and np.array_equal(scaled.data / factors, matrix.data)
        and np.isfinite(converted_cost).all()
        and np.array_equal(converted_cost / units, cost),
        "inexact_task_coefficient_units",
    )
    for original, converted in ((lower, converted_lower), (upper, converted_upper)):
        finite = np.isfinite(original)
        require(
            np.isfinite(converted[finite]).all()
            and np.array_equal(converted[finite] * units[finite], original[finite])
            and np.array_equal(converted[~finite], original[~finite]),
            "inexact_task_bound_units",
        )
    return (
        units,
        converted_cost,
        scaled,
        Bounds(converted_lower, converted_upper),
        dict(
            version=TINY_SERVICE_ROWS_VERSION,
            applied=True,
            columns=selected.tolist(),
            units=units[selected].tolist(),
            exact_binary_conversion=True,
            integer_columns_unchanged=True,
            original_coordinates_required_for_certification=True,
        ),
    )
