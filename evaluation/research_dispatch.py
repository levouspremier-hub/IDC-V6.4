"""Causal references, separate from learned policies. MPC optimizes storage only.

Task timing uses an explicit price/green heuristic and the common service guard.
The storage MILP has approximate aggregate demand, no future task truth, exact
charge/discharge modes, and an issued-price terminal inventory value. Not a full joint
task-placement optimum and not a learned control result.
"""
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from envs.idc_price_env import visible_window_slice
from envs.ranked_dispatch import dispatch_command
from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG

ARMS = ('fixed', 'task_rule', 'battery_rule', 'joint_rule', 'task_rule_storage_mpc')


def causal_window(env, horizon=12):
    now = env.current_step
    _, end = visible_window_slice(now, env.forecast_cutoff, env.horizon)
    end = min(end, now + horizon)
    result = {}
    for key, forecast, actual in (
        ('price', 'price_forecast_t', 'price_t'),
        ('pv', 'pv_forecast_t', 'pv_t'), ('wind', 'wind_forecast_t', 'wt_t'),
        ('temperature', 'temperature_forecast_t', 'T_amb'),
        ('carbon', 'carbon_forecast_t', 'carbon_factor_t')):
        values = np.asarray(getattr(env, forecast)[now:end], dtype=float).copy()
        if np.shares_memory(getattr(env, forecast), getattr(env, actual)):
            raise ValueError('reference controller refuses future-truth forecast aliases')
        values[0] = getattr(env, actual)[now]
        result[key] = values
    result['arrival'] = np.asarray(env.task_arrival_forecast[now:end], dtype=float).copy()
    result['issued_window_end'] = end
    return result


def demand_estimate(env, window, gate):
    capacities = env._group_capacity_per_step()
    work = np.clip(window['arrival'], 0., capacities.sum() * env.max_task_load_per_server)
    # Only arrived unfinished tasks enter the current demand estimate.
    available = sum(min(t.remaining_work, t.workload / t.duration) for t in env.candidates())
    mandatory = sum(min(t.remaining_work, t.workload / t.duration) for t in env.candidates()
                    if t.requires_immediate_response or (not t.interruptible and t.start_time is not None)
                    or t.latest_finish_time <= env.task_step + 1)
    work[0] = mandatory + gate * max(0., available - mandatory)
    fraction = np.clip(work / capacities.sum(), 0., env.max_task_load_per_server)
    requested = np.array([env._idc_power_kw(np.full(env.model.N, env.base_load + f), temp)
                          for f, temp in zip(fraction, window['temperature'], strict=True)])
    base = np.array([env._idc_power_kw(env.base_load, temp) for temp in window['temperature']])
    # The task dispatcher already caps execution to physical supply. A storage-
    # only forecaster must not force requested (unexecuted) compute into an
    # inflexible load. Use a no-storage supply-capped estimate; deferred jobs
    # remain in the real queue. This approximation is NOT a task feasibility proof.
    return np.minimum(requested, np.maximum(base, env.access_limit_kw + window['pv'] + window['wind']))


def storage_plan(price, carbon, renewable, demand, energy, *, grid_limit=18.,
                 power=20., low=10., high=90., efficiency=.95, wear=.02, dt=.5):
    """kW variables g,c,d,curtail and binary charge mode; kWh state trajectory."""
    arrays = [np.asarray(x, dtype=float) for x in (price, carbon, renewable, demand)]
    price, carbon, renewable, demand = arrays
    h = len(price)
    if h < 1 or any(x.shape != (h,) or not np.isfinite(x).all() for x in arrays) or not low <= energy <= high:
        raise ValueError('invalid storage planning inputs')
    # g[0:h], c[h:2h], d[2h:3h], curtail[3h:4h], mode[4h:5h], E[5h:6h+1].
    n = 6*h+1
    lower = np.zeros(n); upper = np.full(n, np.inf); objective = np.zeros(n)
    upper[:h] = grid_limit; upper[h:3*h] = power
    upper[3*h:4*h] = np.maximum(0., renewable); upper[4*h:5*h] = 1.
    lower[5*h:] = low; upper[5*h:] = high
    lower[5*h] = upper[5*h] = energy
    objective[:h] = dt*(price + carbon*CARBON_POINTS_PER_KG/BILL_POINTS_PER_SGD)
    objective[h:3*h] = dt*wear
    # A short visible window may contain only a deficit. Forcing its ending SOC
    # to equal the opening SOC would falsely make that window infeasible. Value
    # its inventory at the issued median replacement price instead. Actual run
    # endpoints remain enforced by the shared metered final-day restoration.
    terminal_value = max(0., float(np.median(price + carbon*CARBON_POINTS_PER_KG/BILL_POINTS_PER_SGD))) * efficiency
    objective[-1] = -terminal_value
    matrix=[]; lb=[]; ub=[]
    for i in range(h):
        row=np.zeros(n); row[i]=1; row[h+i]=-1; row[2*h+i]=1; row[3*h+i]=-1
        matrix.append(row); lb.append(demand[i]-renewable[i]); ub.append(lb[-1])
        row=np.zeros(n); row[5*h+i+1]=1; row[5*h+i]=-1
        row[h+i]=-efficiency*dt; row[2*h+i]=dt/efficiency
        matrix.append(row); lb.append(0.); ub.append(0.)
        row=np.zeros(n); row[h+i]=1; row[4*h+i]=-power
        matrix.append(row); lb.append(-np.inf); ub.append(0.)
        row=np.zeros(n); row[2*h+i]=1; row[4*h+i]=power
        matrix.append(row); lb.append(-np.inf); ub.append(power)
    integrality=np.zeros(n); integrality[4*h:5*h]=1
    start=time.perf_counter()
    answer=milp(objective, integrality=integrality, bounds=Bounds(lower,upper),
                constraints=LinearConstraint(np.array(matrix),lb,ub),
                options={'time_limit':2., 'mip_rel_gap':1e-6})
    if not answer.success or answer.x is None:
        raise RuntimeError(f'storage MPC failed, status={answer.status}: {answer.message}')
    x=answer.x
    if np.max(np.minimum(x[h:2*h],x[2*h:3*h]))>1e-6:
        raise ValueError('MPC charge/discharge exclusivity failed')
    return dict(charge_kw=float(x[h]), discharge_kw=float(x[2*h]),
                target_kwh=float(x[5*h+1]), objective=float(answer.fun),
                solve_seconds=time.perf_counter()-start, status=int(answer.status),
                mip_gap=float(answer.mip_gap), steps=h, terminal_kwh=float(x[-1]))


class ResearchReference:
    def __init__(self, arm):
        if arm not in ARMS: raise ValueError('unknown reference arm')
        self.arm=arm

    def act_env(self, env, state):
        window=causal_window(env)
        demand=demand_estimate(env,window,1.)
        renewable=window['pv']+window['wind']
        effective=(window['price']+window['carbon']*CARBON_POINTS_PER_KG/BILL_POINTS_PER_SGD)
        effective=np.where(renewable >= demand, 0., effective)
        gate=1.
        if self.arm in ('task_rule','joint_rule','task_rule_storage_mpc'):
            gate=float(effective[0] <= np.median(effective))
        tasks={str(t.task_id):t for t in env.candidates()}
        order=sorted(range(len(state.ids)),key=lambda i:(tasks[state.ids[i]].latest_finish_time,
                     -tasks[state.ids[i]].priority,state.ids[i]))
        ids=tuple(state.ids[i] for i in order)
        raw=np.r_[np.full(20,gate),0.]
        detail=dict(arm=self.arm,kind='nonlearned_reference',forecast_end=window['issued_window_end'],
                    gate=gate, future_task_truth_used=False)
        if self.arm in ('battery_rule','joint_rule'):
            # Charge free surplus or only when the issued price spread exceeds loss+wear.
            if renewable[0] > demand[0]: raw[-1]=-1.
            elif effective[0]/.95**2 + .02*(1+1/.95**2) < np.max(effective): raw[-1]=-1.
            elif effective[0] >= np.median(effective): raw[-1]=1.
        elif self.arm == 'task_rule_storage_mpc':
            demand=demand_estimate(env,window,gate)
            plan=storage_plan(window['price'],window['carbon'],renewable,demand,env.bess_energy_kWh)
            _,_,bounds=dispatch_command(env,raw,ids)
            lo,hi=bounds['physical_interval_kwh']; e=env.bess_energy_kWh
            target=np.clip(plan['target_kwh'],lo,hi)
            raw[-1]=-(target-e)/(hi-e) if target>e and hi>e else (e-target)/(e-lo) if target<e and e>lo else 0.
            detail['mpc']=plan
        return raw,order,detail
