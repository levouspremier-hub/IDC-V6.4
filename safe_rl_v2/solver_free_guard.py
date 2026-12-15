"""Fail on any attempted solver/old-corrector call, even if an evaluator catches it."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import scipy.optimize

from planning import corrector, model
from safe_rl import corrector_wrapper


@contextmanager
def forbid_online_optimization():
    calls = []

    def block(name):
        def forbidden(*args, **kwargs):
            calls.append(name)
            raise RuntimeError(f"forbidden online optimization: {name}")

        return forbidden

    with ExitStack() as stack:
        for module, names in [
            (scipy.optimize, ("milp", "linprog")),
            (
                model,
                (
                    "linprog",
                    "solve_time_indexed_lp",
                    "solve_time_indexed_mip",
                    "solve_time_indexed_mip_raw_projection",
                ),
            ),
            (corrector, ("correct",)),
            (corrector_wrapper, ("correct",)),
            (corrector_wrapper.CorrectorWrapper, ("__init__",)),
        ]:
            for name in names:
                stack.enter_context(patch.object(module, name, block(f"{module.__name__}.{name}")))
        try:
            yield
        finally:
            if calls:
                raise RuntimeError(f"solver-free execution invoked forbidden entries: {calls}")
