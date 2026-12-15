"""A shared correction to the monetary terms of each attainable task grade."""

import torch

from safe_rl_v2.v63_repair import RepairHeads


class TaskPriceHead(RepairHeads):
    """Retain the frozen battery layout and price all task grades with the same weights."""

    def __init__(self):
        super().__init__()
        del self.task
        self.task_price = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))

    def logits(self, head, features, base, indices):
        if head != "task":
            return super().logits(head, features, base, indices)
        terms = torch.as_tensor(features, dtype=torch.float64)
        # The first three columns already enter the base quote. Keep their signs:
        # PPO can reprice them but cannot reward paying more for identical service.
        adjustment = terms @ self.task_price.tanh()
        return (torch.as_tensor(base, dtype=torch.float64) + adjustment).float()


class SolarTaskHead(RepairHeads):
    """Local PPO corrections for finite solar bookings, marginal purchases and spill."""

    def __init__(self):
        super().__init__()
        del self.task
        self.solar_bid = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))

    def logits(self, head, features, base, indices):
        if head != "task":
            return super().logits(head, features, base, indices)
        features = torch.as_tensor(features, dtype=torch.float64)
        return (
            torch.as_tensor(base, dtype=torch.float64) + features @ self.solar_bid.tanh()
        ).float()


def heads_from(weights):
    if "solar_bid" in weights:
        return SolarTaskHead()
    return TaskPriceHead() if "task_price" in weights else RepairHeads()
