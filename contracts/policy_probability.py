"""Independent P2 probability/sampling identity; physical contract-v9 is unchanged."""
PROBABILITY_MEASURE_VERSION = 'float32-rne-normal-tanh-cell-mass-v1'
SAMPLING_VERSION = 'normal-float64-stable-squash-once-float32-v1'


def probability_contract():
    return {'probability_measure_version': PROBABILITY_MEASURE_VERSION,
            'sampling_version': SAMPLING_VERSION}


def require_probability_contract(value):
    if not isinstance(value, dict) or value != probability_contract():
        raise ValueError('policy probability/sampling contract missing or obsolete; '
                         'legacy density records cannot be relabeled')


def require_buffer_probability(buffer):
    require_probability_contract(getattr(buffer, 'policy_probability', None))
    for transition in buffer.transitions:
        require_probability_contract(getattr(transition, 'policy_probability', None))


def require_policy_probability(policy):
    require_probability_contract({
        'probability_measure_version': getattr(policy, 'probability_measure_version', None),
        'sampling_version': getattr(policy, 'sampling_version', None)})
