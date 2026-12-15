"""Undiscounted Monte Carlo value/advantage for a terminal binary service cost."""

import numpy as np


def day_targets(values_by_day, failures):
    failures = np.asarray(failures)
    if (
        len(values_by_day) != len(failures)
        or not len(failures)
        or not np.isin(failures, [0, 1]).all()
        or any(not len(day) for day in values_by_day)
    ):
        raise ValueError("every attempted date requires samples and one binary outcome")
    target = np.repeat(failures, [len(day) for day in values_by_day])
    return target - np.concatenate(values_by_day), target, failures


def update_day_multiplier(value, failures, learning_rate, maximum):
    return float(np.clip(value + learning_rate * (np.mean(failures) - 0.05), 0, maximum))
