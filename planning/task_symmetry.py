"""Select one primary representative only after an exact full-model automorphism proof."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, isspmatrix_csr

from contracts.cohorts import COHORT_MODEL_VERSION

PRIMARY_TASK_SYMMETRY_VERSION = 'verified-original-model-primary-task-symmetry-v2'


def _csr_row_exchange(matrix, permutation, lower, upper):
    """Compare full canonical rows as lossless byte strings, without hash digests."""
    if (not isspmatrix_csr(matrix) or not matrix.has_canonical_format
            or matrix.dtype != np.float64 or not np.isfinite(matrix.data).all()):
        return False, 0
    # A row without a nonzero moved coordinate is exactly its own image and
    # cancels from both multisets. Compare the moved coefficients too: a row
    # containing both equal swapped terms is also invariant. Admission above
    # still checks the full model.
    moved = (matrix.data != 0.) & (permutation[matrix.indices] != matrix.indices)
    moved_prefix = np.r_[0, np.cumsum(moved, dtype=np.int64)]
    affected = csr_matrix((matrix.data[moved], matrix.indices[moved],
                           moved_prefix[matrix.indptr]), shape=matrix.shape)
    image = csr_matrix((affected.data.copy(),
                        permutation[affected.indices].astype(affected.indices.dtype),
                        affected.indptr.copy()), shape=affected.shape)
    image.sort_indices()
    different_moved = ((affected.indices != image.indices) | (affected.data != image.data))
    changed_prefix = np.r_[0, np.cumsum(different_moved, dtype=np.int64)]
    selected = np.flatnonzero(changed_prefix[affected.indptr[1:]]
                              != changed_prefix[affected.indptr[:-1]])
    if not selected.size:
        return True, 0
    original = matrix[selected].copy()
    original.eliminate_zeros()
    mapped = csr_matrix((original.data.copy(),
                         permutation[original.indices].astype(original.indices.dtype),
                         original.indptr.copy()), shape=original.shape)
    mapped.sort_indices()
    # The bijection keeps row lengths; prefix counts also handle empty rows.
    different = ((original.indices != mapped.indices) | (original.data != mapped.data))
    prefix = np.r_[0, np.cumsum(different, dtype=np.int64)]
    changed = np.flatnonzero(prefix[original.indptr[1:]] != prefix[original.indptr[:-1]])
    def key(value, k):
        start, stop = value.indptr[k:k+2]
        row = selected[k]
        return (float(lower[row]), float(upper[row]), value.indices[start:stop].tobytes(),
                value.data[start:stop].tobytes())
    # Python dict hashes only index the complete keys. Collisions still require
    # exact equality of every coefficient/index byte and both original bounds.
    before = Counter(key(original, k) for k in changed)
    after = Counter(key(mapped, k) for k in changed)
    return before == after, int(changed.size)


def _unstarted_key(task):
    state, member = task.execution_state, task.cohort
    if (state is None or member is None or member.version != COHORT_MODEL_VERSION
            or state.start_time is not None or state.last_service_step is not None
            or state.service_steps != 0 or state.parallelizable
            or task.remaining_work <= 0. or task.status != 'waiting'):
        return None
    # Priority/identity are deliberately not assumed equal. The entire current
    # optimization model is independently proved invariant below; this does not
    # assert that the tasks' future environment trajectories are interchangeable.
    return (member.cohort_id, member.member_count, member.member_work_micro,
            member.total_work_micro, member.arrival_step, member.deadline_steps,
            member.work_unit_scale, task.remaining_work, task.max_rate_work_per_step,
            task.deadline, task.profile_key, task.status, state.semantics_version,
            state.remaining_work, state.max_rate_work_per_step, state.interruptible)


def verified_primary_task_symmetry(
    *, snapshot, task_domain, rows, row_lower, row_upper, lb, ub, integrality,
    objectives, business_offset, deadline_offset, matrix=None,
):
    """Try at most one pair; exact equality is required, including every row RHS.

    The involution swaps all columns of two identical unstarted hard task
    domains. A verified row/bounds/objective automorphism maps every original
    feasible point to an equal-objective feasible point. One of the pair has
    nonpositive current group-score difference, so retaining that representative
    preserves the primary optimum. Original certification and stage B use the
    unmodified model. No floating tolerance is used to authorize the cut.
    """
    audit = dict(version=PRIMARY_TASK_SYMMETRY_VERSION, verified=False,
                 original_rows=len(rows), native_extra_rows=0)
    eligible = {}
    pair = None
    for i in task_domain.single:
        key = _unstarted_key(snapshot.tasks[i])
        if key is None:
            continue
        if key in eligible:
            pair = eligible[key], i
            break
        eligible[key] = i
    if pair is None:
        return None, {**audit, 'reason': 'no_eligible_pair'}
    i, j = pair
    audit['task_pair'] = [i, j]
    H, G, n = task_domain.H, task_domain.G, len(lb)
    pairs = [((i*G+g)*H+k, (j*G+g)*H+k) for g in range(G) for k in range(H)]
    pairs.extend((offset+i, offset+j) for offset in (business_offset, deadline_offset))
    pairs.extend((task_domain.group(i, g, k), task_domain.group(j, g, k))
                 for k in range(H) for g in range(G))
    if i in task_domain.continuous_index:
        if j not in task_domain.continuous_index:
            return None, {**audit, 'reason': 'different_continuous_domain'}
        pairs.extend((getattr(task_domain, field)(i, k), getattr(task_domain, field)(j, k))
                     for field in ('active', 'finished', 'begun') for k in range(H))
    columns = [col for pair in pairs for col in pair]
    if len(set(columns)) != len(columns) or min(columns) < 0 or max(columns) >= n:
        return None, {**audit, 'reason': 'invalid_task_column_permutation'}
    swap = {left: right for left, right in pairs}
    swap.update({right: left for left, right in pairs})
    permutation = np.arange(n)
    permutation[columns] = [swap[col] for col in columns]
    current = [task_domain.group(t, g, 0) for t in (i, j) for g in range(G)]
    free = int(np.count_nonzero(lb[current] != ub[current]))
    audit['current_free_selector_columns'] = free
    if free == 0:
        return None, {**audit, 'reason': 'no_free_current_selector'}
    if (not objectives or any(np.asarray(value).shape != (n,)
                             or not np.array_equal(value, value[permutation])
                             for value in (lb, ub, integrality, *objectives))):
        return None, {**audit, 'reason': 'asymmetric_bounds_domain_or_objective'}
    if (np.asarray(row_lower).shape != (len(rows),)
            or np.asarray(row_upper).shape != (len(rows),)
            or np.isnan(row_lower).any() or np.isnan(row_upper).any()):
        return None, {**audit, 'reason': 'invalid_row_bounds'}
    if matrix is not None:
        if matrix.shape != (len(rows), n):
            return None, {**audit, 'reason': 'invalid_original_matrix_shape'}
        symmetric, changed_count = _csr_row_exchange(matrix, permutation, row_lower, row_upper)
    else:
        original: Counter = Counter()
        permuted: Counter = Counter()
        for row, lower, upper in zip(rows, row_lower, row_upper, strict=True):
            if all(value == row.get(swap.get(col, col), 0.) for col, value in row.items()):
                continue
            terms = tuple(sorted((col, float(value)) for col, value in row.items() if value != 0.))
            other = tuple(sorted((swap.get(col, col), value) for col, value in terms))
            original[(float(lower), float(upper), terms)] += 1
            permuted[(float(lower), float(upper), other)] += 1
        symmetric, changed_count = original == permuted, sum(original.values())
    if not symmetric:
        return None, {**audit, 'reason': 'asymmetric_original_row_multiset'}
    row = {task_domain.group(i, g, 0): float(g+1) for g in range(G)}
    row.update({task_domain.group(j, g, 0): -float(g+1) for g in range(G)})
    return row, {**audit, 'verified': True, 'native_extra_rows': 1,
                 'swapped_coordinate_pairs': len(pairs), 'changed_rows': changed_count,
                 'reason': 'exact_original_model_automorphism',
                 'certification_uses_original_rows': True}
