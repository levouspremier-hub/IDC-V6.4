"""Half-hour site and storage meters for the zero-wind IDC research scenes."""
import numpy as np


def cheap_slots(price):
    low = np.zeros(price.shape, dtype=bool)
    np.put_along_axis(low, np.argsort(price, axis=1, kind='stable')[:, :12], True, axis=1)
    return low


def readings(days):
    steps = [t for day in days for t in day['action_trace']]
    def array(key):
        return np.array([t[key] for t in steps])
    pv = np.array([.5*(t['bounds']['supply_kw']-18) for t in steps])
    site, charge, discharge = (array(k) for k in ('idc_kwh','charge_kwh','discharge_kwh'))
    spare = np.maximum(pv-site,0.)
    solar_charge = np.minimum(charge,spare)
    grid = .5*array('grid_kw')
    spill = np.maximum(0.,pv+discharge-site-charge)
    price = array('price_sgd_per_kwh')
    assert np.allclose(grid+pv+discharge,site+charge+spill,rtol=0,atol=1e-7)
    direct = np.minimum(pv, np.maximum(site-discharge, 0.))
    return dict(pv=pv,site=site,spare=spare,grid=grid,direct=direct,solar_charge=solar_charge,charge=charge,
                grid_charge=charge-solar_charge,spill=spill,work=array('served_deferrable_work'),
                low=cheap_slots(price.reshape(-1,48)).ravel(),price=price)


def quantities(s, grid_task_mask):
    return dict(**{k:float(s[k].sum()) for k in ('pv','site','grid','spare','charge','solar_charge','grid_charge','spill','work')},
                cheap_grid_charge_kwh=float(s['grid_charge'][s['low']].sum()),
                cheap_grid_task_slots=int(grid_task_mask.sum()),cheap_grid_task_work=float(s['work'][grid_task_mask].sum()),
                cheap_grid_slots_with_deferrable_work=int((grid_task_mask & (s['work']>1e-7)).sum()))
