"""The critical values of every interval, from new draws of the treatments, and the value of treating a model's top share of the
rows with the standard errors of its differences (DECISIONS.md D029)."""

from functools import lru_cache

import numpy as np

from .metrics import tie_blocks

DRAWS = 5  # new draws of the treatments per half-sample replicate
BLOCK = 2048  # the most rows, and groups, held at a time, which bounds the memory whatever the groups
HELD = 64  # the most draws of a block held at a time, which bounds it whatever the replicates
ARM = 20  # how many of the people who carry the amounts count beside those whom a difference from nobody or everybody counts (DECISIONS.md D049, D055)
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

    def cut(self, share):
        """How many rows are in the tie block at the cut of the top `share`, and how many of these are treated, which a draw by lot decides; 0 and 0
        where no block is cut."""
        part = self.part(share)
        inside = part[(part > 0) & (part < 1)]
        return len(inside), round(inside.sum())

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


def treatments_by_group(rng, e, left, draws, parts, rows):
    """New draws of the treatments of the rows of groups of one size, HELD draws at a time: which draws, and by arm the sums of
    `parts`, an array (group, draw, value). `left`: the chance of each row to be left out of a draw. `rows`: an array (group, row), of at
    most BLOCK rows or of one group."""
    for at in range(0, draws, HELD):
        some, sums = slice(at, min(at + HELD, draws)), [0.0, 0.0]
        for low in range(0, rows.shape[1], BLOCK):
            if at == 0 or rows.shape[1] > BLOCK:  # the values of a larger group are not kept for the next draws
                block = rows[:, low:low + BLOCK]
                values = [x.reshape(-1, *block.shape).transpose(1, 2, 0) for x in parts(block.ravel())]
            drawn = (rng.random((some.stop - at, *block.shape), dtype=np.float32) < e[block]).astype(float).transpose(1, 0, 2)
            stay = (rng.random((some.stop - at, *block.shape), dtype=np.float32) >= left[block]).transpose(1, 0, 2) if left.any() else None
            sums = [total + (arm if stay is None else arm * stay) @ x for total, arm, x in zip(sums, (drawn, 1 - drawn), values)]
        yield some, sums


def squares(x):
    """What more() sums over the groups of an arm, from `x`, an array (group, value): the part of a group's amount that each difference counts,
    then the amount. The values are the squares of the parts over the amount, 0 to 1, those of the parts, that of the amount, and whether it has one."""
    part, whole = x[..., :-1], x[..., -1:]
    return np.concatenate([np.divide(part, whole, out=np.zeros_like(part), where=whole > 0)**2, part**2, whole**2, whole > 0], axis=-1)


def more(own, other, n, among):
    """What an arm adds to the squared standard error of each difference from nobody or everybody, from the sums of squares() in it and in the
    other arm and its weight `n` (DECISIONS.md D049). When the few people whom a difference counts happen to hold no large amount, the difference
    and its variance are both too low. So their mean square is taken as if `among` people of the whole arm were among them, whose own is scaled by
    what the same people have in the other arm as a part of all there, and as of one person more."""
    count = own.shape[-1] // 2 - 1
    (k, square, whole, people), (k_other, square_other, whole_other, people_other) = (
        np.split(x, [count, 2 * count, 2 * count + 1], axis=-1) for x in (own, other))
    over = lambda x, y: np.divide(x, y, out=np.zeros(np.broadcast(x, y).shape), where=y > 0)
    beside = over(whole, people) * (over(square_other * people_other, whole_other) + among) / (k_other + among)
    return np.maximum((k + 1) * (square + among * beside) / (k + among) - square, 0) / n**2


def columns(block, count):
    """What a draw sums over the units of an arm, in three pieces, from an array (value, unit) of the weighted outcomes x for `count` differences, the
    weights n and what squares() takes: x, x^2 and x n; squares(); n and n^2."""
    x, n, z = np.split(block.T, [count, count + 1], axis=1)
    return [np.hstack([x, x**2, x * n]), squares(z), np.hstack([n, n**2])]


def add_groups(sums, rng, parts, e, left, order, starts, count, draws):
    """Adds to `sums`, by arm an array (draw, columns()), what new draws of the treatments give for groups that are each drawn as a whole, whose rows
    are those of unit_sums()."""
    def busy(x):
        """The rows of `x` that are not all 0, and which these are: with a rare purchase as the outcome most people have a weight alone."""
        rows = np.flatnonzero(x.any(axis=1))
        return (slice(None), x) if len(rows) > len(x) / 2 else (rows, x[rows])

    for first, block in unit_sums(lambda rows: np.vstack(parts(rows)), order, starts):
        pieces = [list(map(busy, columns(x, count))) for x in np.split(block, 2)]
        out = np.flatnonzero(left[first])
        for some, drawn in treatments(rng, e[first], draws):
            stay = rng.random((len(drawn), len(out)), dtype=np.float32) >= left[first[out]]
            for total, piece in zip(sums, pieces):
                drawn[:, out] *= stay
                total[some] += np.hstack([drawn[:, rows] @ x for rows, x in piece])
                np.subtract(1, drawn, out=drawn)  # the control rows after the treated ones


def add_rows(sums, both, rng, parts, e, left, rows, count, draws):
    """add_groups() for groups of one size whose rows are drawn one by one, an array (group, row). `both`: the sums over the groups of the products of
    the two arms, x1 x0, n1 n0, x1 n0 and x0 n1."""
    products = lambda a, b: [np.einsum("gdk,gdk->dk", a, b), np.einsum("gdk,gd->dk", a[..., :-1], b[..., -1])]
    for some, of_arm in treatments_by_group(rng, e, left, draws, parts, rows):
        x = [a[..., :count + 1] for a in of_arm]  # and the weights last
        for total, a, z in zip(sums, x, of_arm):
            once, (twice, xn) = a.sum(axis=0), products(a, a)
            total[some] += np.hstack([once[:, :-1], twice[:, :-1], xn, squares(z[..., count + 1:]).sum(axis=0), once[:, -1:], twice[:, -1:]])
        both[some] += np.hstack([*products(*x), products(*x[::-1])[1]])


def leave_out(cost, amount, w, arms, groups, whole):
    """For draws in which treating a person earns `cost` (DECISIONS.md D049): how many outcomes add_people() adds for each treated person, and the
    chance of each row to be left out of a draw, by which as many of the treated people with an outcome go. A group drawn as a whole has one chance."""
    outcome = amount != 0
    if not cost or not outcome.any():
        return 0.0, np.zeros(len(w))
    rate = cost / np.average(np.abs(amount[outcome]), weights=(arms[0] + arms[1])[outcome])
    left, most = outcome * w * min(1, rate * len(w) / max(1, (outcome * arms[0]).sum())), np.zeros(len(whole))
    np.maximum.at(most, groups, left)
    return rate, np.where(whole[groups], most[groups], left)


def add_people(sums, rng, weights, rest, amount, e, rate, left, order, count, draws):
    """Adds to the `sums` of the treated people those who earn the cost: BLOCK people taken at random, each with the amount of another one who has an
    outcome, as often as a Poisson number says. Returns the mean of each difference over the draws, 0 but for them and for the rows left out."""
    rows, bought = rng.integers(0, len(e), BLOCK), rng.choice(np.abs(amount[amount != 0]), BLOCK)
    a = weights(rows)
    each = np.hstack(columns(np.vstack([a * bought, np.ones(BLOCK), a * bought, bought]) * (1 / e)[rows], count))
    for at in range(0, draws, HELD):
        some = slice(at, min(at + HELD, draws))
        sums[0][some] += rng.poisson(rate * len(e) / BLOCK * e[rows], (some.stop - at, BLOCK)) @ each
    stays = sum(weights(of) @ (rest[of] * (1 - left[of])) for of in (order[at:at + BLOCK] for at in range(0, len(e), BLOCK)))
    n0 = (1 - left).sum()
    n1 = n0 + rate * len(e)
    return stays * (1 / n1 - 1 / n0) + a @ bought * rate * len(e) / BLOCK / n1


def studentised(sums, both, centre, count, among):
    """Each difference of the draws less its mean `centre` over its own standard error, an array (draw, difference), and where it has one."""
    (x1, *_, n1, _), (x0, *_, n0, _) = of_arm = [np.split(total, [count, 2 * count, 3 * count, total.shape[1] - 2, total.shape[1] - 1], axis=1) for total in sums]
    for n in n1, n0:
        n[n == 0] = np.nan  # a draw that leaves an arm empty has no difference and counts as 0
    variance = sum((x2 - 2 * x / n * xn + (x / n)**2 * n2) / n**2 for x, x2, xn, _, n, n2 in of_arm)
    x1x0, n1n0, x1n0, x0n1 = np.split(both, [count, count + 1, 2 * count + 1], axis=1)
    variance -= 2 * (x1x0 - x0 / n0 * x1n0 - x1 / n1 * x0n1 + x1 / n1 * x0 / n0 * n1n0) / (n1 * n0)
    if of_arm[0][3].size:
        variance += sum(more(own, other, n, among) for (*_, own, n, _), (*_, other, _, _) in zip(of_arm, of_arm[::-1]))
    live = variance > 1e-12 * np.nanmax(variance, axis=0)  # below it the rounding of the sums
    return np.divide(x1 / n1 - x0 / n0 - centre, np.sqrt(np.where(live, variance, 1)), out=np.zeros_like(variance), where=live), live


def draw(weights, count, y, rest, gain, w, e, groups, draws, seed, cost=None, beside=0):
    """For `count` differences between two ways to treat the rows: their standard errors, whether the two sides are the same, whether
    an outcome decides them, and for new draws of the treatments, the outcomes as they are, each difference over its own standard
    error, an array (draw, difference).

    `weights(rows)`: an array (difference, row), the part of each row that the first side treats less that of the second, or the
    difference of its weights in a version. A difference is the mean of weight times `rest` over the treated rows, each row counted
    1 / e times, less that over the control rows, counted 1 / (1 - e) times, plus the mean of weight times `gain` over all rows.
    `rest`: the outcomes `y` less their predictions; `gain`: the predicted effects; `e`: each row's probability of treatment. An
    outcome is a value of `y` other than its arm's median, and decides no difference that every draw leaves without a standard error.
    A group that lies in one arm and has one probability is drawn as a whole,
    and the rows of the others one by one. A standard error sums over the groups, and only that of the data has the part of `gain`,
    which a draw leaves as it is.
    `cost`: for the differences from nobody and everybody, what treating a person costs. Their standard errors have the part of more(), and in
    their draws treating a person earns as much (D049): of the treated people with an outcome so many are left out, by chance, and people taken at
    random add, if treated, the amount of another one. Without it a difference has neither.
    `beside`: the differences of other tables that set, with these, how many groups are drawn at a time, and with it which random numbers each gets."""
    against = cost is not None
    order = np.argsort(groups, kind="stable")
    size = np.bincount(groups)
    starts = np.r_[0, np.cumsum(size)]
    whole = alike(w, groups) & alike(e, groups)
    times = 1 / e, 1 / (1 - e)
    arms = w * times[0], (1 - w) * times[1]
    totals = [arm.sum() for arm in arms]  # once, as each block of rows needs them
    amount = y - np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))
    sizes = np.abs(amount[amount != 0])
    among = ARM * (sizes**2).mean() / sizes.mean()**2 if len(sizes) else ARM  # more than ARM if few of them carry the amounts (D055)
    same, decided, level, mean, square, seen = True, False, 0.0, [0.0, 0.0], 0.0, [0.0, 0.0]
    for at in range(0, len(w), BLOCK):
        rows = order[at:at + BLOCK]
        a = weights(rows)
        same, decided = same & np.all(a == 0, axis=1), decided | np.any((a != 0) & (amount[rows] != 0), axis=1)
        level = level + a @ gain[rows] / len(w)
        mean = [m + a @ (rest[rows] * arm[rows]) / total for m, arm, total in zip(mean, arms, totals)]

    def counted(a, rows):
        """The part of each row's amount that a difference counts, and the amount."""
        return [a * amount[rows], np.abs(amount[rows])] if against else []

    def errors(rows):
        a = weights(rows)
        error = (a * gain[rows] - level[:, None]) / len(w) + sum(sign * (a * rest[rows] - m[:, None]) * arm[rows] / total
                                                                 for sign, m, arm, total in zip((1, -1), mean, arms, totals))
        return np.vstack([error, *(x * arm[rows] for arm in arms for x in counted(a, rows))])

    def parts(rows):
        a = weights(rows)
        x = np.vstack([a * rest[rows], np.ones(len(rows)), *counted(a, rows)])
        return x * times[0][rows], x * times[1][rows]

    for _, block in unit_sums(errors, order, starts):
        square = square + np.sum(block[:count]**2, axis=1)
        seen = [total + squares(x.T).sum(axis=0) for total, x in zip(seen, np.split(block[count:], 2))]
    if against:  # a difference that no outcome decides keeps its standard error, 0 without predictions
        square = square + decided * sum(more(own, other, total, among) for own, other, total in zip(seen, seen[::-1], totals))

    rng = np.random.default_rng([20261115, 5, seed])
    rate, left = leave_out(cost, amount, w, arms, groups, whole)
    sums, both = [np.zeros((draws, 3 * count + against * 2 * (count + 1) + 2)) for _ in arms], np.zeros((draws, 3 * count + 1))
    add_groups(sums, rng, parts, e, left, order[np.repeat(whole, size)], np.r_[0, np.cumsum(size[whole])], count, draws)
    for length in np.unique(size[~whole]):  # the groups of one size together, as many as have rows and sums for a block
        first, step = starts[:-1][~whole & (size == length)], max(1, BLOCK // max(length, 2 * (count + beside) + 2))
        for at in range(0, len(first), step):
            add_rows(sums, both, rng, parts, e, left, order[first[at:at + step, None] + np.arange(length)], count, draws)
    centre = add_people(sums, rng, weights, rest, amount, e, rate, left, order, count, draws) if rate else 0.0
    t, live = studentised(sums, both, centre, count, among)
    return np.sqrt(square), same, decided & live.any(axis=0), t


def critical(t, live):
    """The critical values of a family from its draws `t` (draw, difference): for the lower ends of its intervals the 97.5th
    percentile of the largest of its `live` differences, for the upper ends that of the largest of their negatives; and the larger
    of the two for each difference alone. A tie between the data and a draw is no verdict, whatever the rounding."""
    quantile = lambda x: np.percentile(x, 97.5, axis=0, method="weibull") * (1 + 1e-5)
    c = [float(quantile(np.max(sign * t[:, live], axis=1))) for sign in (1, -1)] if live.any() else [0.0, 0.0]
    return c, np.maximum(quantile(t), quantile(-t))
