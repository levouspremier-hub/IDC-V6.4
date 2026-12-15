"""Fit only the compute gate using economically comparable, executable action pairs."""

from itertools import combinations

import torch
from torch import nn

from safe_rl_v2.compute_shift_policy import REGIMES, compute_context
from safe_rl_v2.v6_joint_ppo import JointPPOPolicy, compute_law

PROTOCOL = "pv60-compute-only-paired-dispatch-v1"
WORK_EPS = 1e-6
METER_EPS = 1e-4


class ComputeOnlyPolicy(JointPPOPolicy):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        # Interactions allow the same SOC or deadline margin to matter differently
        # on a solar-surplus slot than on a high-price deficit slot.
        self.gate = nn.Parameter(torch.zeros(len(REGIMES), 3, 9, dtype=torch.float64))

    def adjustment(self, regime, features):
        x = torch.cat((features.double(), features.new_ones(1).double()))
        return self.adjustment_batch(regime, x)

    def adjustment_batch(self, regime, x):
        return 3.0 * ((self.gate[regime] @ x.unsqueeze(-1)).squeeze(-1) / 3.0).tanh()

    def decision(self, state):
        logits, values, scores, native, flexible, regime = super().decision(state)
        if flexible:
            _, features = compute_context(state)
            native = native + self.adjustment(regime, features)
            logits = torch.cat((compute_law(native, True), logits[3:]))
        return logits, values, scores, native, flexible, regime


def preferences(state, counts):
    """Each returned pair changes *actual* work with same initial battery request/order."""
    arms = state["compute_arms"]
    pairs = []
    for a, b in combinations(range(3), 2):
        counts["attempted_pairs"] += 1
        if len(arms) != 3 or any(not arms[i]["matched"] or arms[i]["missed"] for i in (a, b)):
            counts["unmatched"] += 1
            continue
        if any(state["conditional_batteries"][i] != state["sampled_battery"] for i in (a, b)):
            counts["battery_changed"] += 1
            continue
        for i in (a, b):
            actual = arms[i]["first"]
            if (
                abs(actual["work"] - state["work_at_fixed_battery"][i]) > WORK_EPS
                or actual["raw_compute"] != (0.0, 0.5, 1.0)[i]
                or actual["raw_battery"] != arms[state["sampled_compute"]]["first"]["raw_battery"]
            ):
                raise ValueError("fork execution differs from fixed-battery probe")
        if abs(arms[a]["first"]["work"] - arms[b]["first"]["work"]) <= WORK_EPS:
            counts["equal_executed_work"] += 1
            continue
        # A unanimous comparison avoids trading service, carbon or battery wear for a tariff win.
        delta = [
            arms[b][k] - arms[a][k] for k in ("purchase_sgd", "wear_bill_delta_sgd", "carbon_kg")
        ]
        if min(delta) > METER_EPS:
            pairs.append((a, b))
        elif max(delta) < -METER_EPS:
            pairs.append((b, a))
        else:
            counts["tradeoff_or_negligible"] += 1
            continue
        counts["used_pairs"] += 1
    return pairs
