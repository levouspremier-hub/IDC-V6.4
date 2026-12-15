"""Issued-forecast terminal inventory corridor; never a future-feasibility guarantee."""
import numpy as np
from envs.idc_price_env import visible_window_slice

PROTOCOL='causal-corridor-v1'


def closing_interval(env, physical_lo, physical_hi, future_drop):
    now=env.current_step
    _,stop=visible_window_slice(now,env.forecast_cutoff,env.horizon)
    if stop!=env.horizon:
        raise ValueError('closing corridor needs an issued window through its endpoint')
    for forecast,actual in [('temperature_forecast_t','T_amb'),('pv_forecast_t','pv_t'),
                            ('wind_forecast_t','wt_t')]:
        if np.shares_memory(getattr(env,forecast),getattr(env,actual)):
            raise ValueError('closing corridor rejects future-truth aliases')
    future=slice(now+1,stop)
    # Forecast task demand, including a spread of current visible backlog. Only
    # half the resulting headroom is credited: a preregistered engineering margin,
    # not a claimed robust bound on unknown weather or future arrivals.
    caps=env._group_capacity_per_step().sum()
    n=stop-now-1
    arrived=sum(t.remaining_work for t in env.candidates())
    predicted=np.maximum(0.,env.task_arrival_forecast[future])
    predicted=predicted+arrived/max(1,n)
    loads=env.base_load+np.clip(predicted/caps,0.,env.max_task_load_per_server)
    demand=np.array([env._idc_power_kw(np.full(env.model.N,load),temp)
                     for load,temp in zip(loads,env.temperature_forecast_t[future],strict=True)])
    supply=env.access_limit_kw+np.maximum(0.,env.pv_forecast_t[future])+np.maximum(0.,env.wind_forecast_t[future])
    charge=np.minimum(env.bess_charge_power_max_kW,np.maximum(0.,supply-demand))
    credit=.5*float(charge.sum())*env.delta_t_hours*env.bess_charge_efficiency
    target=float(env.closing_kwh)
    low=max(physical_lo,target-credit);high=min(physical_hi,target+future_drop)
    feasible=low<=high
    if not feasible:
        # Actual nearest attainable point. Endpoint failure is checked by the
        # sequence runner; neither the task queue nor the battery state is reset.
        low=high=float(np.clip(target,physical_lo,physical_hi))
    return low,high,dict(forecast_charge_credit_kwh=credit,forecast_margin=.5,
        forecast_window_end=stop,forecast_conditional_feasible=bool(feasible),
        future_guaranteed_charge_kwh=0.)
