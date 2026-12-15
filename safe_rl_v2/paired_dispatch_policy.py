"""State-conditioned categorical heads fitted by settled interventions on real train dates."""
import torch
from safe_rl_v2.continuation_storage_value import ContinuationStoragePolicy


def price_context(state):
    slot=round((1-float(state.obs[522]))*48)
    forecast=state.obs[136:184][slot:slot+12].double()*4.5
    price=state.obs[1].double()*4.5
    return price, forecast


def mix(original,proposal,mass):
    return ((1-mass)*original.double().softmax(-1)+mass*proposal).log()


class PairedDispatchPolicy(ContinuationStoragePolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('task_fit',torch.zeros(3,dtype=torch.float64))
        self.register_buffer('storage_fit',torch.zeros(4,dtype=torch.float64))

    def compute_probabilities(self,state,price,forecast):
        _,amplitude,slope=self.task_fit
        contrast=((price-forecast.mean())/.035).clamp(-5,5)
        # A learned bounded probability of delaying optional service. Mandatory
        # work and group capacities are handled by the unchanged physical mapper.
        defer=amplitude*torch.sigmoid(slope*contrast)
        half=.03*torch.ones_like(defer)
        return torch.stack((defer,half,1-defer-half))

    def storage_probabilities(self,state,price,forecast):
        _,gain,margin,feedback=self.storage_fit
        # Buy/sell references use a physical inventory error, the issued prices,
        # and the same charge/discharge efficiency and wear used by the meter.
        soc=(state.obs[520].double()-.5)/.4
        lower=torch.quantile(forecast,.25)
        upper=torch.quantile(forecast,.75)
        buy=(upper*.95**2-price-.02*(1+.95**2))/.05-feedback*soc
        sell=(price-lower/.95**2-.02*(1+1/.95**2))/.05+feedback*soc
        directional=torch.stack((gain*buy-margin,torch.zeros_like(price),gain*sell-margin)).softmax(0)
        # Preserve the exact thirteen-action space and finite raw probabilities.
        proposed=torch.full_like(self.battery_support.double(),1e-8)
        proposed[[1,6,11]]+=(1-13e-8)*directional
        return proposed

    def parameters_for(self,state):
        logits,values,order=super().parameters_for(state)
        price,forecast=price_context(state)
        c,b=logits[:3],logits[3:]
        if self.task_fit[0]>0:
            c=mix(c,self.compute_probabilities(state,price,forecast),self.task_fit[0])
        if self.storage_fit[0]>0:
            b=mix(b,self.storage_probabilities(state,price,forecast),self.storage_fit[0])
        return torch.cat((c,b)),values,order
