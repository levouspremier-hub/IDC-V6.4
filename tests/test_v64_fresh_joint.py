import numpy as np
import torch

from safe_rl_v2.v64_joint import COMMON, HEADS, JointActor, JointController
from scripts.v64_inputs import HOLD, load


def test_fresh_policy_has_weak_priors_and_independent_raw_heads():
    torch.manual_seed(0)
    actor = JointActor()
    for h, n, k in zip(HEADS, (COMMON, COMMON + 1, COMMON + 10), (3, 6, 3), strict=True):
        p = actor.law(h, [0.0] * n, list(range(k))).exp()
        assert 0.1 < p.min() and p.max() < 0.5
    ctrl = JointController(actor, 10, nameplate=60)
    x = [0.4] * (COMMON + 10)
    draw = ctrl.draw("task", x, [0, 2], 456, "789")
    alternative = 1 - draw["a_raw"]
    ctrl.flip = (456, "task", "789", alternative)
    other = ctrl.draw("task", x, [0, 2], 456, "789")
    assert other["a_raw"] == alternative and draw["law"] == other["law"]
    assert other["logp"] == other["law"][alternative]
    assert np.isclose(np.exp(other["law"]).sum(), 1.0)


def test_training_window_and_reference_are_disjoint():
    train = load("train")
    refs = load("benchmark")
    held = {date for w in refs.values() for date in w["dates"]}
    assert set(map(int, refs)) == set(HOLD)
    assert len(train["windows"]) == 147
    for k, w in train["windows"].items():
        assert not held.intersection(w["dates"])
        assert w["queue"]["day_index"] == int(k) and w["queue"]["next_origin"] == w["dates"][0]
        assert set(w) == {"dates", "queue"}
