"""Approved P2: Gaussian mass of numerical float32 rounding cells.

Cell endpoints are exact binary64 midpoints of adjacent binary32 values. Zeros
of either sign denote one numerical action. Endpoint cells include Gaussian tails.
Narrow-cell Gaussian integrals use 16-point Gauss-Legendre quadrature of the
centred density to avoid CDF cancellation, including at subnormal storage actions.
This is a numerical integration rule, not an extra action discretization.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from contracts.policy_probability import PROBABILITY_MEASURE_VERSION as PROBABILITY_MEASURE_VERSION
from contracts.policy_probability import SAMPLING_VERSION as SAMPLING_VERSION

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


def _inverse(value, compute):
    result = torch.empty_like(value)
    result[compute] = .5 * (torch.log(value[compute]) - torch.log1p(-value[compute]))
    result[~compute] = .5 * (torch.log1p(value[~compute]) - torch.log1p(-value[~compute]))
    return result


def _cell_width(lower, upper, compute):
    """Stable inverse-transform width; subtraction of inverse endpoints loses bits."""
    delta = upper - lower
    left = torch.where(compute, lower, 1. + lower)
    return .5 * (torch.log1p(delta / left) - torch.log1p(-delta / (1. - lower)))


def _raw_tensor(raw_action, mean):
    if torch.is_tensor(raw_action):
        if raw_action.dtype == torch.bool or raw_action.is_complex():
            raise TypeError('raw_action must be real numerical float32 values')
        raw = raw_action.detach().to(device=mean.device, dtype=torch.float64)
    else:
        source = np.asarray(raw_action)
        if source.dtype.kind not in 'iuf':
            raise TypeError('raw_action must be a real numerical array')
        raw = torch.as_tensor(source, device=mean.device, dtype=torch.float64)
    if raw.shape != mean.shape or not bool(torch.isfinite(raw).all()):
        raise ValueError('raw_action shape/finite contract mismatch')
    if (bool((raw[..., :-1] < 0).any()) or bool((raw[..., :-1] > 1).any())
            or bool((raw[..., -1].abs() > 1).any())):
        raise ValueError('raw_action outside compute [0,1] / storage [-1,1]')
    if not torch.equal(raw, raw.float().double()):
        raise ValueError('raw_action is not an exact numerical float32 value')
    return raw


def quantized_log_mass_components(mean, log_std, raw_action):
    """Per-coordinate float32 cell log masses, including endpoint tails."""
    mean = mean.double()
    scale = log_std.double().exp().expand_as(mean)
    if (not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all())
            or bool((scale <= 0).any())):
        raise ValueError('Normal mean/scale must be finite with positive representable scale')
    raw = _raw_tensor(raw_action, mean)
    raw32 = raw.float()
    lower = (torch.nextafter(raw32, torch.full_like(raw32, -torch.inf)).double() + raw) / 2
    upper = (torch.nextafter(raw32, torch.full_like(raw32, torch.inf)).double() + raw) / 2
    compute = torch.arange(raw.shape[-1], device=raw.device) != raw.shape[-1] - 1
    compute = compute.expand_as(raw)
    low_endpoint = raw == torch.where(compute, 0., -1.)
    high_endpoint = raw == 1.
    interior = ~(low_endpoint | high_endpoint)
    result = torch.empty_like(mean)
    if bool(low_endpoint.any()):
        z = (_inverse(upper[low_endpoint], compute[low_endpoint]) - mean[low_endpoint]) / (
            scale[low_endpoint])
        result[low_endpoint] = torch.special.log_ndtr(z)
    if bool(high_endpoint.any()):
        z = (_inverse(lower[high_endpoint], compute[high_endpoint]) - mean[high_endpoint]) / (
            scale[high_endpoint])
        result[high_endpoint] = torch.special.log_ndtr(-z)
    if bool(interior.any()):
        a, b, c = lower[interior], upper[interior], compute[interior]
        width = _cell_width(a, b, c)
        centre = _inverse(a, c) + width / 2
        m, s = mean[interior], scale[interior]
        z, w = (centre - m) / s, width / s
        local = w * (z.abs() + w / 2) <= .125
        mass = torch.empty_like(z)
        if bool(local.any()):
            nodes = torch.as_tensor(_NODES / 2, device=z.device, dtype=torch.float64)
            log_weights = torch.as_tensor(np.log(_WEIGHTS / 2), device=z.device,
                                          dtype=torch.float64)
            displacement = w[local, None] * nodes
            correction = torch.logsumexp(log_weights - z[local, None] * displacement
                                         - .5 * displacement.square(), dim=-1)
            mass[local] = (-.5 * z[local].square() - .5 * math.log(2 * math.pi)
                           + torch.log(w[local]) + correction)
        if bool((~local).any()):
            za = (_inverse(a[~local], c[~local]) - m[~local]) / s[~local]
            zb = (_inverse(b[~local], c[~local]) - m[~local]) / s[~local]
            # Pick CDF or survival function on the side that avoids subtracting ones.
            upper_log = torch.special.log_ndtr(torch.where(za >= 0, -za, zb))
            lower_log = torch.special.log_ndtr(torch.where(za >= 0, -zb, za))
            mass[~local] = upper_log + torch.log(-torch.expm1(lower_log - upper_log))
        result[interior] = mass
    if not bool(torch.isfinite(result).all()) or bool((result > 0).any()):
        raise ValueError('quantized Normal cell mass is not numerically representable')
    return result


def quantized_log_mass(mean, log_std, raw_action):
    """Joint log mass at a fixed raw action, differentiable in mean/log_std only."""
    joint = quantized_log_mass_components(mean, log_std, raw_action).sum(-1)
    if not bool(torch.isfinite(joint).all()):
        raise ValueError('joint quantized Normal log mass is not numerically representable')
    return joint
