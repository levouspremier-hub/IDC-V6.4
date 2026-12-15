"""Explicit CPU policy for the current qualified native solver chain."""
from __future__ import annotations

NATIVE_SOLVER_THREADS = 1
NATIVE_EXECUTION_VERSION = 'qualified-native-single-thread-v1'


def native_execution_contract() -> dict:
    return {'version': NATIVE_EXECUTION_VERSION, 'threads': NATIVE_SOLVER_THREADS}


def require_single_thread_native_options(options) -> None:
    if (not isinstance(options, dict) or type(options.get('threads')) is not int
            or options['threads'] != NATIVE_SOLVER_THREADS):
        raise ValueError('current qualified native solver requires explicit threads=1')
