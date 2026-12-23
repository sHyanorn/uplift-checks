"""The critical values of every interval, from new draws of the treatments, and the value of treating a model's top share of the
rows with the standard errors of its differences (DECISIONS.md D029)."""

from functools import lru_cache

import numpy as np

from .metrics import tie_blocks

DRAWS = 5  # new draws of the treatments per half-sample replicate
BLOCK = 2048  # groups drawn at a time
# how a version weights the rows (Placed.weight) and which outcomes it takes: less their arm's mean, or as they are
FORMS = {"places": ("V2*", "V3", "V4", "V5", "V9", "V10"), "places, outcomes as they are": ("V6",), "sums of 1 / k": ("V11",)}
FORM = {version: form for form, versions in FORMS.items() for version in versions}


@lru_cache(maxsize=1)
def inverse_sums(n):
    """The sums of 1 / k over the first 0, 1, ..., n ranks."""
    return np.r_[0.0, np.cumsum(1 / np.arange(1.0, n + 1))]


class Placed:
    """The tie block of each row in a model's ranking: the number of rows before it and in it."""

    def __init__(self, score):
        order, ends = tie_blocks(score)
        first = np.r_[0, ends[:-1] + 1]
        self.rows, self.before, self.size = len(score), np.empty(len(score)), np.empty(len(score))
        self.before[order], self.size[order] = (np.repeat(x, ends + 1 - first) for x in (first, ends + 1 - first))

    def part(self, share, rows=slice(None)):
        """The part of each row in the top `share` of the rows, 0 or 1 except in a tie block at the cut."""
        return np.clip((share * self.rows - self.before[rows]) / self.size[rows], 0, 1)

    def weight(self, form, rows=slice(None)):
        """The weight of each row's outcome in a version, up to a constant: the share of the rows ranked below it, or in V11 the sum
        of 1 / k over the ranks k from its own on, averaged over a tie block."""
        before, size = self.before[rows], self.size[rows]
        if form != "sums of 1 / k":
            return -(before + size / 2) / self.rows
        first, last = (inverse_sums(self.rows)[x.astype(int)] for x in (before, before + size))
        return -last - before / size * (last - first)


def share_values(placed, top, y, mu0, mu1, w, e):
    """The value of treating each model's top shares, then of treating every row, an array (model, share): the mean over the rows of
    the part treated times the AIPW score, whose two terms are weighted by 1 / e and 1 / (1 - e) with mean 1 in each arm."""
    treated, control = w / e, (1 - w) / (1 - e)
    score = mu1 - mu0 + treated * (y - mu1) / treated.mean() - control * (y - mu0) / control.mean()
    return np.array([[(model.part(share) * score).mean() for share in (*top, 1)] for model in placed])


def draw(weights, count, y, rest, gain, w, e, groups, draws, seed):
    """For `count` differences between two ways to treat the rows: their standard errors, whether the two sides are the same, whether
    an outcome decides them, and for new draws of the treatments, the outcomes as they are, each difference over its own standard
    error, an array (draw, difference).

    `weights(rows)`: an array (difference, row), the part of each row that the first side treats less that of the second, or the
    difference of its weights in a version. A difference is the mean of weight times `rest` over the treated rows, each row counted
    1 / e times, less that over the control rows, counted 1 / (1 - e) times, plus the mean of weight times `gain` over all rows.
    `rest`: the outcomes `y` less their predictions; `gain`: the predicted effects; `e`: each row's probability of treatment. An
    outcome is a value of `y` other than its arm's median. Groups that lie in one arm are drawn as a whole, and rows otherwise."""
    order = np.argsort(groups, kind="stable")
    starts = np.r_[np.flatnonzero(np.diff(groups[order], prepend=-1)), len(w)]
    blocks = [starts[at:at + BLOCK + 1] for at in range(0, len(starts) - 1, BLOCK)]
    whole = not np.any((np.bincount(groups, w) > 0) & (np.bincount(groups, 1 - w) > 0))
    times = 1 / e, 1 / (1 - e)
    arms = w * times[0], (1 - w) * times[1]
    outcome = y != np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))
    rows_of = [order[b[0]:b[-1]] for b in blocks]
    mean = [sum(weights(rows) @ (rest * arm)[rows] for rows in rows_of) / arm.sum() for arm in arms]
    level = sum(weights(rows) @ gain[rows] for rows in rows_of) / len(w)
    rng = np.random.default_rng([20261115, 5, seed])
    same, decided, square, spread, sums = True, False, 0.0, 0.0, [np.zeros((draws, 3 * count + 2)) for _ in arms]
    for block, rows in zip(blocks, rows_of):
        first, a = block[:-1] - block[0], weights(rows)
        units = first if whole else np.arange(len(rows))
        same = same & np.all(a == 0, axis=1)
        decided = decided | np.any((a != 0) & outcome[rows], axis=1)
        x, gains = a * rest[rows], (a * gain[rows] - level[:, None]) / len(w)
        own = gains + sum(sign * (x - m[:, None]) * arm[rows] / arm.sum() for sign, m, arm in zip((1, -1), mean, arms))
        square = square + np.sum(np.add.reduceat(own, first, axis=1)**2, axis=1)
        spread = spread + np.sum(np.add.reduceat(gains, units, axis=1)**2, axis=1)
        x = np.vstack([x, np.ones(len(rows))])
        chosen = (rng.random((draws, len(units)), dtype=np.float32) < e[rows][units]).astype(np.float32)
        for total, kept, time in zip(sums, (chosen, 1 - chosen), times):
            u = np.add.reduceat(x * time[rows], units, axis=1).T
            total += kept @ np.hstack([u, u**2, u[:, :-1] * u[:, -1:]]).astype(np.float32)
    value, variance = 0.0, spread
    for sign, total in zip((1, -1), sums):
        x, n, x2, n2, xn = np.split(total, [count, count + 1, 2 * count + 1, 2 * count + 2], axis=1)
        n[n == 0] = np.nan  # a draw that leaves an arm empty has no difference and counts as 0
        value = value + sign * x / n
        variance = variance + (x2 - 2 * x / n * xn + (x / n)**2 * n2) / n**2
    live = variance > 1e-12 * np.nanmax(variance, axis=0)  # below it the rounding of the sums
    t = np.divide(value, np.sqrt(np.where(live, variance, 1)), out=np.zeros_like(value), where=live)
    return np.sqrt(square), same, decided, t


def critical(t, live):
    """The critical values of a family from its draws `t` (draw, difference): for the lower ends of its intervals the 97.5th
    percentile of the largest of its `live` differences, for the upper ends that of the largest of their negatives; and the larger
    of the two for each difference alone. A tie between the data and a draw is no verdict, whatever the rounding."""
    quantile = lambda x: np.percentile(x, 97.5, axis=0, method="weibull") * (1 + 1e-5)
    c = [float(quantile(np.max(sign * t[:, live], axis=1))) for sign in (1, -1)] if live.any() else [0.0, 0.0]
    return c, np.maximum(quantile(t), quantile(-t))
