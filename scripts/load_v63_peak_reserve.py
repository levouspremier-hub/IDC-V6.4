"""V6.3 seed0 with causal PV confirmation and bounded reserve for earlier peak demand."""

from scripts.direct_service_windows import NOISE
from scripts.load_v63_surplus import load_v63_surplus


def load_v63_peak_reserve(*, noise=NOISE, sample=False, confirm_daylight=True, defer_grid=True):
    policy = load_v63_surplus(noise=noise, sample=sample)
    policy.protect_peak = True
    policy.confirm_daylight = confirm_daylight
    policy.defer_grid = defer_grid
    return policy
