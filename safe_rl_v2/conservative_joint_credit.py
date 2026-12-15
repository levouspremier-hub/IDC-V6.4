"""Conservative compute improvement and separately trained battery credit."""
import torch
from safe_rl_v2.joint_metered_credit import MeteredPolicy


class ConservativePolicy(MeteredPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('parent_compute_mass',torch.tensor(.9,dtype=torch.float64))

    def parameters_for(self,state):
        candidate,values,order=super().parameters_for(state)
        # Both component distributions depend on the current observation. Record and
        # sample the actual mixture through the normal joint raw-likelihood contract.
        from safe_rl_v2.battery_refinement import features
        original=self.base.actor(features(state))[:3]
        p=self.parent_compute_mass
        compute=torch.logaddexp(original.double().log_softmax(0)+p.log(),
            candidate[:3].double().log_softmax(0)+torch.log1p(-p))
        return torch.cat((compute,candidate[3:].double())),values,order
