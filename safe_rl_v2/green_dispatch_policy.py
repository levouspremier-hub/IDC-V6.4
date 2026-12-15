"""Conditional raw actions using issued tariffs, site wind/PV and measured opportunity labels."""
import torch

from safe_rl_v2.paired_dispatch_policy import PairedDispatchPolicy,mix,price_context


def grid_context(state):
    price,prices=price_context(state)
    step=round(48*(1-float(state.obs[522])))
    forecast=state.obs[136:520].double().reshape(8,48)[:,step:step+12]
    pv_ref=350.9073696124661
    wind_ref=262.3178613166015
    now=pv_ref*state.obs[523].double().expm1()+wind_ref*state.obs[524].double().expm1()
    generation=forecast[3]*pv_ref+forecast[4]*wind_ref
    return price,prices,now,generation


def observed_features(state):
    price,prices,green,future=grid_context(state)
    return torch.stack((price/.12,(price-prices.min())/.07,(prices.max()-price)/.07,
        (price-prices.mean())/.05,green/12,future.max()/12,(future.max()-green)/10,
        state.obs[4].double()*.6,state.obs[5].double()*.6))


class GreenDispatchPolicy(PairedDispatchPolicy):
    def __init__(self,count):
        super().__init__()
        self.register_buffer('examples',torch.zeros((count,9),dtype=torch.float64))
        self.register_buffer('labels',torch.zeros(count,dtype=torch.int64))
        self.register_buffer('kernel',torch.zeros(4,dtype=torch.float64))
        self.register_buffer('green_task',torch.zeros(4,dtype=torch.float64))

    def fitted_storage(self,state):
        mass,width,weight,brake=self.kernel
        if width==0:
            p=self.student_prior.clone()
        else:
            d=((self.examples-observed_features(state))**2).sum(1)
            one_hot=torch.nn.functional.one_hot(self.labels,3).double()
            votes=torch.exp(-d/(2*width.square()))@one_hot
            counts=one_hot.sum(0).clamp_min(1)
            votes=votes/counts.pow(weight)
            # Outside fitting support, revert continuously to a holding prior.
            votes=votes+.015*self.student_prior
            deviation=(state.obs[520].double()-.5)*10
            penalty=torch.stack((deviation.clamp_min(0),deviation*0,(-deviation).clamp_min(0)))
            p=(votes.log()-brake*penalty).softmax(0)
        distribution=torch.full_like(self.battery_support.double(),1e-8)
        distribution[[1,6,11]]+=(1-13e-8)*p
        return distribution

    def parameters_for(self,state):
        logits,values,order=super().parameters_for(state)
        c,b=logits[:3],logits[3:]
        if self.kernel[0]>0:
            b=mix(b,self.fitted_storage(state),self.kernel[0])
        mass,cap,slope,green_weight=self.green_task
        if mass>0:
            price,prices,green,future=grid_context(state)
            # With surplus generation the marginal grid cost of extra service falls.
            premium=(price-prices.mean())/.035
            opportunity=(future.mean().clamp(max=18)-green.clamp(max=18))/6
            defer=cap*torch.sigmoid(slope*premium+green_weight*opportunity)
            half=.03*torch.ones_like(defer)
            c=mix(c,torch.stack((defer,half,1-defer-half)),mass)
        return torch.cat((c,b)),values,order
