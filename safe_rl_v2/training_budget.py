"""Batch-boundary budgets: time mode closes once after reaching requested active seconds."""
import math


def budget_values(batches, minutes):
    if batches is not None and minutes is not None:
        raise ValueError('choose a batch budget or a time budget, not both')
    if minutes is not None:
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError('minutes must be finite and positive')
        return None, float(minutes)*60.
    batches = 64 if batches is None else batches
    if type(batches) is not int or batches < 1:
        raise ValueError('batches must be a positive integer')
    return batches, None


def closing_batch(cursor, elapsed, batches, seconds):
    if cursor < 0 or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('invalid training progress')
    return elapsed >= seconds if seconds is not None else cursor == batches-1
