"""Current-slot voluntary solar uptake conditioned on sampled compute and current meters."""
import torch


def uptake_by_action(support, bounds):
    spare = bounds['request_surplus_ac_kwh']
    if spare <= 1e-7 or not bounds['battery_controllable']:
        return None
    lo, hi = bounds['energy_interval_kwh']
    energy = bounds['start_kwh']
    neutral = min(hi, max(lo, energy))
    end = neutral + (-support).clamp_min(0.) * (hi-neutral)
    uptake = ((end-energy)/bounds['charge_efficiency']).clamp(0., spare)
    hold = min(spare, max(0.,neutral-energy)/bounds['charge_efficiency'])
    voluntary = (uptake-hold).clamp_min(0.)
    if voluntary.max().item() <= 1e-6:
        return None
    return voluntary / min(spare, bounds['rated_ac_charge_kwh'])


def opportunity_loss(policy, batch, indices):
    """Differentiate the conditional categorical expectation over the original action support."""
    terms = []
    for i in indices:
        t = batch[i]
        if t.solar_uptake is None:
            continue
        logits = policy.parameters_for(t.state)[0][3:]
        if logits.numel() != len(policy.battery_support):
            row, = torch.where(policy.compute_support == t.raw[0])
            logits = logits.reshape(len(policy.compute_support),len(policy.battery_support))[row.item()]
        terms.append((logits.softmax(0) * t.solar_uptake.to(logits)).sum())
    return -torch.stack(terms).mean() if terms else 0.
