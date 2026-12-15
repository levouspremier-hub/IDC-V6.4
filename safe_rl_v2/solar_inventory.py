"""Intraday PV estimate for the storage inventory calculation."""

import numpy as np


def metered_pv_window(env, issued, nameplate_kw):
    """Correct the issued daylight shape using the latest two hours of meter readings."""
    now = env.current_step
    dt = env.delta_t_hours
    start = max(0, now + 1 - round(2 / dt))
    recent = slice(start, now + 1)
    forecast = np.asarray(env.pv_forecast_t[recent], dtype=float)
    observed = np.asarray(env.pv_t[recent], dtype=float)
    # Regularize with one slot at 5% nameplate to avoid unstable ratios at sunrise.
    anchor = (0.05 * nameplate_kw) ** 2
    gain = (anchor + forecast @ observed) / (anchor + forecast @ forecast)
    pv = issued["pv"].copy()
    # As the evidence ages, return to the original, day-ahead cloud estimate.
    lead_hours = np.arange(1, len(pv)) * dt
    pv[1:] = np.clip(pv[1:] * (1 + (gain - 1) * np.exp2(-lead_hours / 4)), 0, nameplate_kw)
    return {**issued, "pv": pv}


def solar_headroom_window(env, issued, nameplate_kw):
    """Size storage for a bright-day alternative using only the visible daylight span."""
    now = env.current_step
    updated = metered_pv_window(env, issued, nameplate_kw)
    # Past forecasts supply only the sunrise time. The final visible slot must cover sunset.
    curve = np.r_[env.pv_forecast_t[:now], issued["pv"]].copy()
    curve[now] = env.pv_forecast_t[now]
    light = np.flatnonzero(curve > 0.05)
    if len(light) >= 4 and len(curve) == env.horizon and curve[-1] <= 0.05:
        start, end = light[0] - 0.5, light[-1] + 0.5
        phase = np.clip((np.arange(len(curve)) - start) / (end - start), 0.0, 1.0)
        # Explicit engineering scenario (half-nameplate noon), independent of evaluation dates.
        profile = 0.5 * nameplate_kw * np.sin(np.pi * phase) ** 2
        recent = slice(max(0, now + 1 - round(2 / env.delta_t_hours)), now + 1)
        seen = profile[recent]
        anchor = (0.05 * nameplate_kw) ** 2
        gain = (anchor + seen @ env.pv_t[recent]) / (anchor + seen @ seen)
        bright = np.clip(profile[now + 1 :] * gain, 0.0, nameplate_kw)
        updated["pv"][1:] = np.maximum.reduce((updated["pv"][1:], issued["pv"][1:], bright))
    return updated


def confirmed_solar_window(env, issued, nameplate_kw):
    """Give the bright scenario full weight only after measured PV covers the base load."""
    bright = solar_headroom_window(env, issued, nameplate_kw)
    now = env.current_step
    start = max(0, now + 1 - round(2 / env.delta_t_hours))
    measured_peak = np.max(env.pv_t[start : now + 1])
    base_kw = env._idc_power_kw(env.base_load, issued["temperature"][0])
    weight = min(1.0, measured_peak / base_kw) if base_kw > 0 else 1.0
    return {**issued, "pv": issued["pv"] + weight * (bright["pv"] - issued["pv"])}
