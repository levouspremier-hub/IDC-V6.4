"""Reversible native input map; the original full model certifies every candidate."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds
from scipy.sparse import csr_matrix

FIXED_ZERO_COLUMN_VERSION = 'exact-zero-fixed-native-column-map-v2-mip-metadata'
EARLY_ZERO_COEFFICIENT_VERSION = 'exact-zero-fixed-coordinate-coefficient-substitution-v1'


@dataclass(frozen=True)
class ZeroFixedColumnMap:
    objective: np.ndarray
    matrix: csr_matrix
    integrality: np.ndarray
    bounds: Bounds
    kept_columns: np.ndarray
    original_columns: int
    audit: dict

    def expand(self, candidate):
        """Return full original coordinates, or preserve a missing native point."""
        if candidate is None:
            return None
        values = np.asarray(candidate)
        if (values.shape != self.kept_columns.shape or values.dtype != np.float64
                or not np.all(np.isfinite(values))):
            raise ValueError('invalid native candidate shape or numerical domain')
        full = np.zeros(self.original_columns, dtype=np.float64)
        full[self.kept_columns] = values
        return full


def compact_zero_fixed_columns(objective, matrix, integrality, bounds) -> ZeroFixedColumnMap:
    """Substitute only x_j=0, without changing any row RHS or nonzero constant.

    Native coefficients/objective retain their original binary64 values. All
    returned buffers are owned. The nonempty native shape is kept when every
    original column is fixed to zero; no analytical solver result is fabricated.
    """
    cost = np.asarray(objective)
    integer = np.asarray(integrality)
    rows = matrix.tocsr(copy=True)
    lower, upper = np.asarray(bounds.lb), np.asarray(bounds.ub)
    if (cost.ndim != 1 or cost.size == 0 or integer.shape != cost.shape
            or rows.shape[1] != cost.size):
        raise ValueError('invalid zero-column model shapes')
    try:
        lower = np.broadcast_to(lower, cost.shape)
        upper = np.broadcast_to(upper, cost.shape)
    except ValueError as error:
        raise ValueError('invalid zero-column bound shapes') from error
    if any(v.dtype != np.float64 for v in (cost, rows.data, lower, upper)):
        raise TypeError('zero-column model must use original real binary64 coordinates')
    if (integer.dtype.kind not in 'fiub' or not np.all(np.isfinite(integer))
            or not np.all(np.isin(integer, (0, 1)))
            or not np.all(np.isfinite(cost)) or not np.all(np.isfinite(rows.data))
            or np.any(np.isnan(lower)) or np.any(np.isnan(upper))
            or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper))):
        raise ValueError('invalid zero-column model numerical domain')
    keep = np.flatnonzero(~((lower == 0.) & (upper == 0.)))
    all_zero = keep.size == 0
    if all_zero:
        keep = np.arange(cost.size, dtype=np.int64)
    preserved_integer = None
    if np.any(integer == 1) and not np.any(integer[keep] == 1):
        # SciPy omits native MIP bounds for an integer-free input, even when
        # the original model is a MIP. Retain one ORIGINAL fixed-zero column;
        # its bounds, objective and coefficients stay exact. Never invent a bound.
        preserved_integer = int(np.flatnonzero(integer == 1)[0])
        keep = np.sort(np.r_[keep, preserved_integer])
    keep = np.asarray(keep, dtype=np.int64)
    reduced = rows[:, keep].tocsr(copy=True)
    audit = {
        'version': FIXED_ZERO_COLUMN_VERSION,
        'original_columns': int(cost.size), 'native_columns': int(keep.size),
        'omitted_exact_zero_columns': int(cost.size - keep.size),
        'original_rows': int(rows.shape[0]), 'native_rows': int(reduced.shape[0]),
        'original_nonzeros': int(rows.nnz), 'native_nonzeros': int(reduced.nnz),
        'kept_columns_sha256': hashlib.sha256(keep.tobytes()).hexdigest(),
        'nonzero_constants_preserved': True, 'all_original_rows_preserved': True,
        'all_zero_native_shape_preserved': bool(all_zero),
        'preserved_mip_metadata_column': preserved_integer,
    }
    keep.setflags(write=False)
    return ZeroFixedColumnMap(
        cost[keep].copy(), reduced, integer[keep].copy(),
        Bounds(lower[keep].copy(), upper[keep].copy()), keep, int(cost.size), audit)


VACUOUS_NATIVE_ROW_VERSION = 'exact-empty-feasible-native-row-substitution-v1'


@dataclass(frozen=True)
class VacuousNativeRowMap:
    matrix: csr_matrix
    lower: np.ndarray
    upper: np.ndarray
    kept_rows: np.ndarray
    audit: dict


def strip_vacuous_native_rows(matrix, row_lower, row_upper) -> VacuousNativeRowMap:
    """Omit ONLY the exact tautology lower<=0<=upper on a zero native row.

    Contradictory empty intervals and every positive subnormal coefficient
    remain. No feasibility/optimality result is inferred. Full original model
    certification still applies; the caller retains actual native failure math.
    """
    rows = matrix.tocsr(copy=True)
    lower, upper = np.array(row_lower, copy=True), np.array(row_upper, copy=True)
    count = rows.shape[0]
    if (lower.shape != (count,) or upper.shape != (count,)
            or any(v.dtype != np.float64 for v in (rows.data, lower, upper))
            or not np.isfinite(rows.data).all()
            or np.isnan(lower).any() or np.isnan(upper).any()):
        raise ValueError('invalid native row model shapes or numerical domain')
    empty = np.diff(rows.indptr) == 0
    if np.any(rows.data == 0.):
        active = np.zeros(count, dtype=bool)
        np.logical_or.at(active, np.repeat(np.arange(count), np.diff(rows.indptr)),
                         rows.data != 0.)
        empty = ~active
    tautology = empty & (lower <= 0.) & (upper >= 0.)
    keep = np.asarray(np.flatnonzero(~tautology), dtype=np.int64)
    reduced = rows[keep].tocsr(copy=True)
    keep.setflags(write=False)
    return VacuousNativeRowMap(reduced, lower[keep].copy(), upper[keep].copy(), keep, {
        'version': VACUOUS_NATIVE_ROW_VERSION,
        'original_native_rows': int(count), 'native_rows': int(keep.size),
        'omitted_exact_tautologies': int(np.count_nonzero(tautology)),
        'contradictory_empty_rows_preserved': int(np.count_nonzero(empty & ~tautology)),
        'kept_rows_sha256': hashlib.sha256(keep.tobytes()).hexdigest(),
        'all_nonzero_rows_preserved': True, 'original_complete_certificate_required': True,
        'feasibility_claimed': False, 'optimality_claimed': False,
    })


def strip_exact_zero_coefficients(matrix, bounds):
    """Substitute only exact y_j=0 in an owned native matrix, keeping all axes.

    Intended after original coordinate translation and bound proofs. Nonzero
    constants, every surviving subnormal, row intervals and original full model
    remain untouched. Subsequent reversible transforms/final inverse mapping
    still certify against that original model. No feasibility result is inferred.
    The existing all-zero-variable native special path keeps its coefficients.
    """
    rows = matrix.tocsr(copy=True)
    size = rows.shape[1]
    try:
        lower = np.broadcast_to(np.asarray(bounds.lb), (size,))
        upper = np.broadcast_to(np.asarray(bounds.ub), (size,))
    except ValueError as error:
        raise ValueError('invalid exact-zero coefficient bound shapes') from error
    if any(value.dtype != np.float64 for value in (rows.data, lower, upper)):
        raise TypeError('exact-zero coefficients require original real binary64 inputs')
    if (not np.isfinite(rows.data).all() or np.isnan(lower).any() or np.isnan(upper).any()
            or np.isposinf(lower).any() or np.isneginf(upper).any()):
        raise ValueError('invalid exact-zero coefficient numerical domain')
    fixed = (lower == 0.) & (upper == 0.)
    special = bool(np.all(fixed))
    keep = np.ones(rows.nnz, dtype=bool) if special else ~fixed[rows.indices]
    removed = int(np.count_nonzero(~keep))
    original_nonzeros = rows.nnz
    if removed:
        # Prefix counts handle repeated indptr values/empty rows without row
        # expansion, preserving every kept coefficient's original binary64 bits.
        prefix = np.empty(rows.nnz+1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(keep, dtype=np.int64, out=prefix[1:])
        indptr = prefix[rows.indptr].astype(rows.indptr.dtype)
        rows.data = rows.data[keep].copy()
        rows.indices = rows.indices[keep].copy()
        rows.indptr = indptr
    return rows, dict(version=EARLY_ZERO_COEFFICIENT_VERSION, applied=True,
        exact_zero_only=True, original_rows=rows.shape[0], original_columns=size,
        original_nonzeros=original_nonzeros, native_preparation_nonzeros=rows.nnz,
        exact_zero_coordinates=int(np.count_nonzero(fixed)),
        omitted_coefficient_entries=removed, all_coordinate_axes_preserved=True,
        nonzero_constants_preserved=True, original_full_model_unchanged=True,
        original_complete_certificate_required=True,
        all_zero_native_special_path_preserved=special,
        feasibility_claimed=False, optimality_claimed=False)
