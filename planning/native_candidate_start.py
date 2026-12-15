"""Same-model native starts with owned witnesses and unchanged SciPy result authority."""
from __future__ import annotations

import hashlib
import importlib
import inspect
import math
import types
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import scipy.optimize
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint

from planning.certificates import certify_witness

NATIVE_CANDIDATE_START_VERSION = 'original-native-certified-candidate-start-v1'
NATIVE_START_OBSERVER_VERSION = 'reference-only-native-start-observer-v1'
_SEAL = object()
_REAL_MILP = importlib.import_module('scipy.optimize._milp').milp
_WRAPPER = importlib.import_module('scipy.optimize._highspy._highs_wrapper')._highs_wrapper
_EXPECTED_WRAPPER = 'c15a943a0985bf716d84b93719d0b2f572e698373655ab0258614b4b2ab67303'
_EXPECTED_MILP = '2a224121e3e41d53571b1b23ac94b280daae46182b5e55f762db1dad4c020adb'
try:
    _ABI_OK = (scipy.__version__ == '1.18.1'
        and _REAL_MILP.__globals__.get('_highs_wrapper') is _WRAPPER
        and hashlib.sha256(Path(inspect.getfile(_WRAPPER)).read_bytes()).hexdigest()
        == _EXPECTED_WRAPPER
        and hashlib.sha256(inspect.getsource(_REAL_MILP).encode()).hexdigest() == _EXPECTED_MILP)
except (OSError, TypeError):
    _ABI_OK = False


class NativeStartError(RuntimeError):
    """No retry or execution claim follows a rejected native-start protocol."""


class NativeStartDeadlineExpired(NativeStartError):
    """The shared deadline expired before the native run."""


@dataclass(frozen=True, eq=False)
class _PreparedStart:
    point: NDArray[np.float64]
    model_sha256: str
    audit: dict[str, Any]
    _seal: object
    consumed: bool = False


def supports_solver(solver: Any) -> bool:
    """Respect injected public solvers and opt-in reference-only observers."""
    if not _ABI_OK or solver is not scipy.optimize.milp:
        return False
    if solver is _REAL_MILP:
        return True
    return (getattr(solver, '__wrapped__', None) is _REAL_MILP
        and getattr(solver, 'native_start_observer_version', None) == NATIVE_START_OBSERVER_VERSION
        and callable(getattr(solver, 'native_start_observer', None)))


def _fingerprint(c, integrality, bounds, matrix, lower, upper):
    digest = hashlib.sha256(repr(matrix.shape).encode())
    for value in (c, integrality, bounds.lb, bounds.ub, matrix.data, matrix.indices,
                  matrix.indptr, lower, upper):
        array = np.asarray(value)
        digest.update(array.dtype.str.encode())
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _exact_objective(cost, point):
    return sum((Fraction(float(c))*Fraction(float(x)) for c, x in zip(cost, point, strict=True)
                if c), Fraction())


def prepare_native_candidate(*, point, task_units, kept_columns, original_matrix,
        original_bounds, original_integrality, original_lower, original_upper, original_objective,
        native_matrix, native_bounds, native_integrality, native_lower, native_upper,
        native_objective, strict_check):
    audit: dict[str, Any] = dict(version=NATIVE_CANDIDATE_START_VERSION, verified=False,
        native_own_bound_required=True, execution_claimed=False, no_retry=True, native_runs=0)
    try:
        values, units, kept = map(np.asarray, (point, task_units, kept_columns))
        if (values.ndim != 1 or values.dtype != np.float64 or not np.isfinite(values).all()
                or units.shape != values.shape or units.dtype != np.float64
                or not np.isfinite(units).all() or np.any(units <= 0.)
                or kept.ndim != 1 or kept.dtype.kind not in 'iu' or not kept.size
                or np.any(kept < 0) or np.any(kept >= values.size)
                or np.any(kept[1:] <= kept[:-1])):
            raise ValueError('invalid_original_native_candidate_coordinates')
        omitted = np.ones(values.size, dtype=bool)
        omitted[kept] = False
        if np.any(values[omitted] != 0.):
            raise ValueError('nonzero_omitted_original_coordinate')
        native_point = (values/units)[kept]
        native_point, native_proof = certify_witness(native_point, native_bounds.lb,
            native_bounds.ub, native_integrality, native_matrix, native_lower, native_upper)
        if native_point is None:
            raise ValueError('uncertified_native_start')
        expanded = np.zeros(values.size, dtype=np.float64)
        expanded[kept] = native_point
        expanded *= units
        checked, original_proof = certify_witness(expanded, original_bounds.lb, original_bounds.ub,
            original_integrality, original_matrix, original_lower, original_upper)
        if checked is None or not np.array_equal(checked, expanded):
            raise ValueError('uncertified_expanded_original_start')
        strict = strict_check(expanded)
        if strict.get('passed') is not True:
            raise ValueError('uncertified_strict_task_start')
        if _exact_objective(original_objective, expanded) != _exact_objective(
                native_objective, native_point):
            raise ValueError('native_start_objective_not_exact_original_image')
        fingerprint = _fingerprint(native_objective, native_integrality, native_bounds,
                                   native_matrix, native_lower, native_upper)
        owned = np.frombuffer(native_point.tobytes(), dtype=np.float64)
        audit.update(verified=True, original_certificate=original_proof,
                     native_certificate=native_proof, strict_task_execution_verified=True,
                     model_sha256=fingerprint,
                     candidate_sha256=hashlib.sha256(owned.tobytes()).hexdigest())
        return _PreparedStart(owned, fingerprint, audit, _SEAL), audit
    except (ValueError, TypeError, IndexError, KeyError, OverflowError) as error:
        return None, {**audit, 'reason': str(error)}


def _isolate_milp(base, wrapper, point, *, time_limit_s, remaining):
    owned = np.frombuffer(np.asarray(point, dtype=np.float64).tobytes(), dtype=np.float64)
    columns = np.arange(owned.size, dtype=np.int32)
    core = wrapper.__globals__['_h']
    audit: dict[str, Any] = dict(native_runs=0, native_objects=0, submission_status=None,
                               captured_time_limit_s=float(time_limit_s), isolated_globals=True)

    class HighsWithCandidate:
        def __init__(self):
            if audit['native_objects']:
                raise NativeStartError('native_start_already_consumed')
            audit['native_objects'] += 1
            self.real = core._Highs()

        def __getattr__(self, name):
            return getattr(self.real, name)

        def run(self):
            status = self.real.setSolution(owned.size, columns, owned.copy())
            audit['submission_status'] = str(status)
            if status != core.HighsStatus.kOk:
                raise NativeStartError('native_start_submission_rejected')
            value = float(remaining())
            if not math.isfinite(value):
                raise NativeStartError('nonfinite_native_remaining_budget')
            if value <= 0.:
                raise NativeStartDeadlineExpired('shared_deadline_expired_before_native_run')
            limit = min(value, float(time_limit_s))
            audit['remaining_native_time_limit_s'] = limit
            if self.real.setOptionValue('time_limit', limit) != core.HighsStatus.kOk:
                raise NativeStartError('native_remaining_budget_option_rejected')
            final_remaining = float(remaining())
            if not math.isfinite(final_remaining):
                raise NativeStartError('nonfinite_native_remaining_budget_after_setup')
            if final_remaining <= 0.:
                raise NativeStartDeadlineExpired('shared_deadline_expired_during_native_setup')
            audit['native_runs'] += 1
            return self.real.run()

    class IsolatedCore:
        _Highs = HighsWithCandidate

        def __getattr__(self, name):
            return getattr(core, name)

    isolated_wrapper = types.FunctionType(wrapper.__code__,
        dict(wrapper.__globals__, _h=IsolatedCore()), wrapper.__name__,
        wrapper.__defaults__, wrapper.__closure__)
    isolated_wrapper.__kwdefaults__ = wrapper.__kwdefaults__
    isolated = types.FunctionType(base.__code__,
        dict(base.__globals__, _highs_wrapper=isolated_wrapper), base.__name__,
        base.__defaults__, base.__closure__)
    isolated.__kwdefaults__ = base.__kwdefaults__
    return isolated, audit


def _make_isolated_milp(point, *, time_limit_s, remaining):
    return _isolate_milp(_REAL_MILP, _WRAPPER, point, time_limit_s=time_limit_s,
                        remaining=remaining)


def _kwargs_fingerprint(values):
    constraints = values['constraints']
    if len(constraints) != 1 or not isinstance(constraints[0], LinearConstraint):
        raise NativeStartError('unexpected_native_constraint_contract')
    constraint = constraints[0]
    return _fingerprint(values['c'], values['integrality'], values['bounds'],
                        constraint.A, constraint.lb, constraint.ub)


def run_native_with_start(solver, prepared, *, remaining, **kwargs):
    if (not supports_solver(solver) or type(prepared) is not _PreparedStart
            or prepared._seal is not _SEAL or prepared.consumed):
        raise NativeStartError('unsupported_or_consumed_native_start')
    if _kwargs_fingerprint(kwargs) != prepared.model_sha256:
        raise NativeStartError('native_model_changed_before_start')
    options = kwargs['options']
    limit = options.get('time_limit')
    if (type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0.
            or options.get('threads') != 1 or options.get('mip_rel_gap') != 0.
            or options.get('mip_abs_gap') != 0.):
        raise NativeStartError('native_start_requires_original_budget_gaps_and_thread_contract')
    object.__setattr__(prepared, 'consumed', True)
    executor, native_audit = _make_isolated_milp(prepared.point, time_limit_s=limit,
                                               remaining=remaining)
    try:
        observer = getattr(solver, 'native_start_observer', None)
        if observer is None:
            result = executor(**kwargs)
        else:
            frame = inspect.currentframe()
            assert frame is not None and frame.f_back is not None
            owner = frame.f_back.f_locals
            result = observer(executor, kwargs, owner)
        if _kwargs_fingerprint(kwargs) != prepared.model_sha256:
            raise NativeStartError('native_model_changed_during_start')
        return result
    finally:
        prepared.audit.update(native_audit)
