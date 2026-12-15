"""Limit discretionary storage to supported opportunities and present net site demand."""
import torch
from safe_rl_v2.green_dispatch_policy import GreenDispatchPolicy,grid_context


class DeficitStoragePolicy(GreenDispatchPolicy):
    def __init__(self,count):
        super().__init__(count)
        self.register_buffer('guard',torch.zeros(3,dtype=torch.float64))

    def fitted_storage(self,state):
        original=super().fitted_storage(state)
        if self.guard[0]==0:
            return original
        _,cutoff,level=self.guard
        price,prices,renewable,_=grid_context(state)
        p=torch.stack((original[self.battery_support<0].sum(),original[self.battery_support>0].sum()))
        # Only open discretionary positions with evidence; holding carries unused mass.
        confidence=torch.sigmoid((p-cutoff)/.045)
        # Site can serve the conservative 14 kW floor directly from renewable power.
        # Encode no more than its present deficit even at the 20 kW maximum rating.
        deficit=(14.-renewable).clamp_min(0.)
        allowed=(self.battery_support>0)&(self.battery_support.double()<=level)&(20*self.battery_support.double()<=deficit)
        pos=self.battery_support[allowed].max() if allowed.any() else price.new_zeros(())
        # Suppress back-to-back purchases or sales that cannot clear wear and losses
        # at ANY price in the issued window. A current surplus lowers the buy cost.
        buy=(prices.max()*.95**2-price-.02*(1+.95**2)+(renewable-14.).clamp(0,6)*price/6)
        sell=price-prices.min()/.95**2-.02*(1+1/.95**2)
        edges=torch.stack((buy,sell))
        directional=p*confidence*torch.sigmoid(edges/.025)
        buy_p,sell_p=directional
        if pos==0:sell_p=sell_p*0.
        out=torch.full_like(self.battery_support.double(),1e-8)
        out[self.battery_support==-level]+=(1-13e-8)*buy_p
        if pos>0:out[self.battery_support==pos]+=(1-13e-8)*sell_p
        out[self.battery_support==0]+=(1-13e-8)*(1-buy_p-sell_p)
        return out
