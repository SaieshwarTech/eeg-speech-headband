"""Random highlight order, with the flash-rate safety limit built in."""
import numpy as np
from . import WORDS, SOA

MIN_SOA = 0.5  # two highlights per second is the design's seizure-safety limit


def highlight_order(passes, rng, soa=SOA):
    """Return (onsets in seconds, word indices). No word lights twice in a row."""
    if soa < MIN_SOA:
        raise ValueError("Highlights may not be faster than two per second.")
    order, last = [], -1
    for _ in range(passes):
        p = rng.permutation(len(WORDS))
        while p[0] == last:
            p = rng.permutation(len(WORDS))
        order.extend(p)
        last = p[-1]
    order = np.array(order)
    return np.arange(len(order)) * soa, order
