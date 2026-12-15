"""Protect the last feasible service slots of arrived interruptible jobs."""
import torch

from safe_rl_v2.task_window_policy import TaskWindowPolicy
from safe_rl_v2.green_dispatch_policy import grid_context


class ServiceMarginTaskPolicy(TaskWindowPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('margin_fit',torch.zeros(3))

    def adjust_task_dispatch(self,state,compute,order):
        shifted, ranks = super().adjust_task_dispatch(state,compute,order)
        margin, handover, peak_discount = self.margin_fit
        if peak_discount and state.past_prices is not None:
            price, _, pv, _ = grid_context(state)
            # This many *observed* cheaper slots already put a lower bound on
            # today's rank, regardless of how the remaining forecast evolves.
            cheaper_seen = (state.past_prices < price-1e-7).sum()
            if pv < 16. and cheaper_seen >= 34:
                shifted = shifted - peak_discount*shifted.new_tensor([0.,0.,1.])
        if not margin:
            return shifted,ranks
        # The known dispatch horizon is in the policy observation. Carry both
        # the physical inventory and every unfinished job through the handover.
        steps_left = (state.obs[-1]*192).round()
        if steps_left > handover:
            return shifted, ranks
        jobs = state.tasks
        # Paused model-training work loses 10% of its next occupied slot.
        # Other arrived interruptible jobs may also compete for that slot.
        slack = jobs[:,8]*48 - .1*((jobs[:,4]>.5) & (jobs[:,7]>.5)).float()
        deadline = (48*jobs[:,1]).round()
        crosses_handover = (deadline > steps_left) & (deadline <= steps_left+4)
        long_training = (jobs[:,3]>.5) & (jobs[:,4]>.5) & (jobs[:,9]<.5)
        at_risk = long_training & crosses_handover & (slack<margin)
        if at_risk.any():
            ranks = ranks + 16*at_risk
            # Once slack is tight, serve the queue while there are still enough
            # slots. Keep the R6 battery conditional on the resulting compute.
            shifted = compute + compute.new_tensor([0.,0.,20.])
        return shifted,ranks
