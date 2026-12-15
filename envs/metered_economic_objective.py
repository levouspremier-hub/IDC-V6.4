"""Explicit objective revision: meter actual consumption, not unused requests."""
PROTOCOL = 'metered-economics-v2'


def correct_unused_request(info):
    original=float(info['r_unused'])
    if original>0:
        raise ValueError('unused request penalty must be nonpositive')
    info['r_unused']=0.
    return dict(protocol=PROTOCOL,original_unused_points=original,refund=-original)
