"""Ranking helpers of the study's own versions, copied from ranking/src/uplift_ranking/metrics.py at 2c8dcb0.

Rows are ranked by score, largest first. Rows with equal scores form a tie block; a curve is
evaluated at the ends of blocks and joined linearly between them (registration Section 5.1). A
ratio with a zero denominator is 0.
"""

import numpy as np

OWN = ("V2*", "V3", "V4", "V5", "V6", "V9", "V10", "V11")
LIBRARY = ("V1", "V2", "V7", "V8", "V12", "V13")


def ratio(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def finite(score):
    """The score, or ValueError if a value is NaN or infinite: such scores have no ranking."""
    if not np.all(np.isfinite(score)):
        raise ValueError("a score is NaN or infinite")
    return score


def tie_blocks(score):
    """Rows ranked by score, largest first, and the position of the last row of each tie block."""
    order = np.argsort(-finite(score), kind="stable")
    ranked = score[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(score) - 1]
    return order, ends


def permuted_order(score, perm):
    """V4's ranking: by score, largest first, ties in the order the rows take in `perm`.

    Section 5.2 permutes the test rows; a tied row's position in that sequence orders it."""
    return perm[np.argsort(-finite(score)[perm], kind="stable")]


def area(x, f):
    """Integral over [0, 1] of f(phi) - phi f(1), f linear between (0, 0) and the points (x, f), x[-1] = 1."""
    x, f = np.r_[0.0, x], np.r_[0.0, f]
    return float(np.sum(np.diff(x) * (f[1:] + f[:-1])) / 2 - f[-1] / 2)
