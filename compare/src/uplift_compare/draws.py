"""The critical values of every interval, from new draws of the treatments, and the value of treating a model's top share of the
rows with the standard errors of its differences (DECISIONS.md D029)."""

from functools import lru_cache

import numpy as np

from .metrics import tie_blocks

DRAWS = 5  # new draws of the treatments per half-sample replicate
BLOCK = 2048  # the most rows, and groups, held at a time, which bounds the memory whatever the groups
HELD = 64  # the most draws of a block held at a time, which bounds it whatever the replicates
TREATED = 3  # the treated people who decide a difference from nobody or everybody, below which it gets no verdict (DECISIONS.md D046)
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
        """The part of each row in the top `share` of the rows, 0 or 1 except in a tie block at the cut. 0.07 of 1,700 rows are 119, and
        without the rounding 119.00000000000001."""
        return np.clip((round(share * self.rows, 6) - self.before[rows]) / self.size[rows], 0, 1)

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


def unit_sums(values, order, starts):
    """For BLOCK units at a time, the first row of each and the sums of `values(rows)`, an array (value, row), over the rows of each. The
    rows of unit k are order[starts[k]:starts[k + 1]], and at most BLOCK rows are evaluated at once."""
    for at in range(0, len(starts) - 1, BLOCK):
        block, total = starts[at:at + BLOCK + 1], 0.0
        for low in range(block[0], block[-1], BLOCK):
            unit = np.searchsorted(block, np.arange(low, min(low + BLOCK, block[-1])), side="right") - 1
            first = np.flatnonzero(np.diff(unit, prepend=-1))
            part = np.add.reduceat(values(order[low:low + len(unit)]), first, axis=1)
            total = total + np.zeros((len(part), len(block) - 1))
            total[:, unit[first]] += part
        yield order[block[:-1]], total


def alike(x, groups):
    """Whether the rows of each group have one value of `x`, up to rounding."""
    mean = np.bincount(groups, x) / np.bincount(groups)
    return np.bincount(groups, np.abs(x - mean[groups]) > 1e-9) == 0


def treatments(rng, e, draws):
    """New draws of the treatments of units with the probabilities `e`, HELD draws at a time: which draws, and an array (draw, unit)."""
    for at in range(0, draws, HELD):
        some = slice(at, min(at + HELD, draws))
        yield some, (rng.random((some.stop - at, len(e)), dtype=np.float32) < e).astype(float)


def treatments_by_group(rng, e, draws, parts, rows):
    """New draws of the treatments of the rows of groups of one size, HELD draws at a time: which draws, and by arm the sums of
    `parts`, an array (group, draw, value). `rows`: an array (group, row), of at most BLOCK rows or of one group."""
    for at in range(0, draws, HELD):
        some, sums = slice(at, min(at + HELD, draws)), [0.0, 0.0]
        for low in range(0, rows.shape[1], BLOCK):
            if at == 0 or rows.shape[1] > BLOCK:  # the values of a larger group are not kept for the next draws
                block = rows[:, low:low + BLOCK]
                values = [x.reshape(-1, *block.shape).transpose(1, 2, 0) for x in parts(block.ravel())]
            drawn = (rng.random((some.stop - at, *block.shape), dtype=np.float32) < e[block]).astype(float).transpose(1, 0, 2)
            sums = [total + arm @ x for total, arm, x in zip(sums, (drawn, 1 - drawn), values)]
        yield some, sums


def draw(weights, count, y, rest, gain, w, e, groups, draws, seed, least=0):
    """For `count` differences between two ways to treat the rows: their standard errors, whether the two sides are the same, whether
    an outcome decides them, and for new draws of the treatments, the outcomes as they are, each difference over its own standard
    error, an array (draw, difference).

    `weights(rows)`: an array (difference, row), the part of each row that the first side treats less that of the second, or the
    difference of its weights in a version. A difference is the mean of weight times `rest` over the treated rows, each row counted
    1 / e times, less that over the control rows, counted 1 / (1 - e) times, plus the mean of weight times `gain` over all rows.
    `rest`: the outcomes `y` less their predictions; `gain`: the predicted effects; `e`: each row's probability of treatment. An
    outcome is a value of `y` other than its arm's median, and decides no difference that every draw leaves without a standard error.
    `least`: for each difference, the groups with a treated row whose outcome decides it, below which none does.
    A group that lies in one arm and has one probability is drawn as a whole,
    and the rows of the others one by one. A standard error sums over the groups, and only that of the data has the part of `gain`,
    which a draw leaves as it is."""
    order = np.argsort(groups, kind="stable")
    size = np.bincount(groups)
    starts = np.r_[0, np.cumsum(size)]
    whole = alike(w, groups) & alike(e, groups)
    times = 1 / e, 1 / (1 - e)
    arms = w * times[0], (1 - w) * times[1]
    outcome = y != np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))
    same, decided, level, mean, square, treated = True, False, 0.0, [0.0, 0.0], 0.0, 0
    for at in range(0, len(w), BLOCK):
        rows = order[at:at + BLOCK]
        a = weights(rows)
        same, decided = same & np.all(a == 0, axis=1), decided | np.any((a != 0) & outcome[rows], axis=1)
        level = level + a @ gain[rows] / len(w)
        mean = [m + a @ (rest * arm)[rows] / arm.sum() for m, arm in zip(mean, arms)]

    def errors(rows):
        a = weights(rows)
        error = (a * gain[rows] - level[:, None]) / len(w) + sum(sign * (a * rest[rows] - m[:, None]) * arm[rows] / arm.sum()
                                                                 for sign, m, arm in zip((1, -1), mean, arms))
        return np.vstack([error, (a != 0) & (outcome & (w == 1))[rows]])

    def parts(rows):
        x = np.vstack([weights(rows) * rest[rows], np.ones(len(rows))])
        return x * times[0][rows], x * times[1][rows]

    for _, block in unit_sums(errors, order, starts):
        square, treated = square + np.sum(block[:count]**2, axis=1), treated + np.sum(block[count:] > 0, axis=1)
    rng = np.random.default_rng([20261115, 5, seed])
    # In each draw a group has, in each arm, x and n: the sums over its rows there of the weighted outcomes, for each difference, and of
    # the weights. sums: by arm, the sums over the groups of x, n, x^2, n^2 and x n. both: those of x1 x0, n1 n0, x1 n0 and x0 n1.
    sums, both = [np.zeros((draws, 3 * count + 2)) for _ in arms], np.zeros((draws, 3 * count + 1))
    stacked = lambda rows: np.vstack(parts(rows))
    for first, block in unit_sums(stacked, order[np.repeat(whole, size)], np.r_[0, np.cumsum(size[whole])]):
        values = [np.hstack([x, x**2, x[:, :-1] * x[:, -1:]]) for x in (block[:count + 1].T, block[count + 1:].T)]
        for some, drawn in treatments(rng, e[first], draws):
            for total, x in zip(sums, values):
                total[some] += drawn @ x
                np.subtract(1, drawn, out=drawn)  # the control rows after the treated ones
    products = lambda a, b: [np.einsum("gdk,gdk->dk", a, b), np.einsum("gdk,gd->dk", a[..., :-1], b[..., -1])]
    for length in np.unique(size[~whole]):  # the groups of one size together, as many as have rows and sums for a block
        first, step = starts[:-1][~whole & (size == length)], max(1, BLOCK // max(length, 2 * count + 2))
        for at in range(0, len(first), step):
            rows = order[first[at:at + step, None] + np.arange(length)]
            for some, x in treatments_by_group(rng, e, draws, parts, rows):
                for total, a in zip(sums, x):
                    total[some] += np.hstack([a.sum(axis=0), *products(a, a)])
                both[some] += np.hstack([*products(*x), products(*x[::-1])[1]])
    (x1, n1, *_), (x0, n0, *_) = of_arm = [np.split(total, [count, count + 1, 2 * count + 1, 2 * count + 2], axis=1) for total in sums]
    for n in n1, n0:
        n[n == 0] = np.nan  # a draw that leaves an arm empty has no difference and counts as 0
    variance = sum((x2 - 2 * x / n * xn + (x / n)**2 * n2) / n**2 for x, n, x2, n2, xn in of_arm)
    x1x0, n1n0, x1n0, x0n1 = np.split(both, [count, count + 1, 2 * count + 1], axis=1)
    variance -= 2 * (x1x0 - x0 / n0 * x1n0 - x1 / n1 * x0n1 + x1 / n1 * x0 / n0 * n1n0) / (n1 * n0)
    live = variance > 1e-12 * np.nanmax(variance, axis=0)  # below it the rounding of the sums
    t = np.divide(x1 / n1 - x0 / n0, np.sqrt(np.where(live, variance, 1)), out=np.zeros_like(variance), where=live)
    return np.sqrt(square), same, decided & live.any(axis=0) & (treated >= least), t


def critical(t, live):
    """The critical values of a family from its draws `t` (draw, difference): for the lower ends of its intervals the 97.5th
    percentile of the largest of its `live` differences, for the upper ends that of the largest of their negatives; and the larger
    of the two for each difference alone. A tie between the data and a draw is no verdict, whatever the rounding."""
    quantile = lambda x: np.percentile(x, 97.5, axis=0, method="weibull") * (1 + 1e-5)
    c = [float(quantile(np.max(sign * t[:, live], axis=1))) for sign in (1, -1)] if live.any() else [0.0, 0.0]
    return c, np.maximum(quantile(t), quantile(-t))
