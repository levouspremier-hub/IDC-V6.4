"""Load V6.3 with the registered battery headroom correction, retaining task54 for comparison."""

from scenario.research_grid_pv import CURRENT_SCENARIO, scenario_binding
from scripts.direct_service_windows import NOISE
from scripts.load_v63_task54 import load_task54


def load_v63_surplus(*, noise=NOISE, sample=False):
    policy = load_task54(noise=noise, sample=sample)
    policy.metered_pv_nameplate_kw = scenario_binding(CURRENT_SCENARIO)["assets"]["pv_kwp"]
    policy.solar_room = True
    return policy
