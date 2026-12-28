"""Intervals of the shares against nobody and everybody that allow for few treated buyers behind a difference, as the package would have them, and their check, run
after the commit that registers it (DECISIONS.md D049).

    python simulation/wider.py explore CELLS.jsonl              # before the check: customers, strata and other data that ends.py leaves out, and larger tests
    python simulation/wider.py second CELLS.jsonl               # the same tests with the second candidate of D048 beside the first
    python simulation/wider.py run CELLS.jsonl [FIRST-LAST]     # the check: a line for each cell not yet in the file, and logs to CELLS.log
    python simulation/wider.py summary CELLS.jsonl RECORD.json
    python simulation/wider.py time RECORD.json                 # 1,000,000 rows, the package and the new draws in turns

draw() is that of the package with `arm` and `cost`, and takes its place in compare() here. Most cells run on the reduced tests of ends.py, whose
standard errors are the same; those with customers, strata, returns, predictions or a noise in every row run through compare().
"""

import json
import multiprocessing
import sys
import time
from pathlib import Path

import answers
import ends
import equal
import misses
import numpy as np
import pandas as pd
import runs
import sizes
import treat

from uplift_compare import compare
from uplift_compare import draws as package
from uplift_compare.draws import BLOCK, HELD, alike, treatments, unit_sums

ARM = 20  # the people of the whole arm whose amounts count beside those of the people whom the two sides of a difference treat differently
SEED, TRIALS, REPLICATES = {"explore": 396_000_000, "second": 396_000_000, "run": 400_000_000}, {"explore": 400, "second": 400, "run": 1500}, 200
WAYS = {"explore": {"new": False}, "second": {ends.FIRST: False, ends.OTHER: True}, "run": {"new": True}}  # the intervals of a run, and whether they are `across` the arms


def squares(x):
    """What more() sums over the units of an arm, (unit, value), from `x`: the part of a unit's amount that each difference counts, and last the
    amount. The values are the squares of these parts as parts of the amount, 0 to 1, those of the parts, that of the amount, and whether it has one."""
    part, whole = x[..., :-1], x[..., -1:]
    return np.concatenate([np.divide(part, whole, out=np.zeros_like(part), where=whole > 0)**2, part**2, whole**2, whole > 0], axis=-1)


def more(total, n, other=None):
    """What a squared standard error has beside the variance of the people whom its difference counts, for an arm with the sums `total` of squares()
    and the weight `n`. The people counted are few in the last tenth, and when they happen to hold no large amount the estimate and its standard
    error are both too low. So their mean square is taken as if ARM people more with that of the whole arm were among them, unless this makes it
    smaller, and as of one person more. With the sums `other` of the other arm that mean square is times what these people have there as a part of all
    in that arm, as if ARM people with its mean square were among them."""
    count = total.shape[-1] // 2 - 1
    k, square, whole, people = np.split(total, [count, 2 * count, 2 * count + 1], axis=-1)
    beside = np.divide(whole, people, out=np.zeros_like(whole), where=people > 0)
    if other is not None:
        k_other, square_other, whole_other, people_other = np.split(other, [count, 2 * count, 2 * count + 1], axis=-1)
        beside = beside * (np.divide(square_other * people_other, whole_other, out=np.zeros_like(square_other), where=whole_other > 0) + ARM) / (k_other + ARM)
    mean = (square + ARM * beside) / (k + ARM)
    return np.maximum((k + 1) * mean - square, 0) / n**2


def drawn_by_group(rng, e, left, draws, parts, rows):
    """treatments_by_group() of the package, whose rows are left out of a draw with the chances `left`."""
    for at in range(0, draws, HELD):
        some, sums = slice(at, min(at + HELD, draws)), [0.0, 0.0]
        for low in range(0, rows.shape[1], BLOCK):
            if at == 0 or rows.shape[1] > BLOCK:  # the values of a larger group are not kept for the next draws
                block = rows[:, low:low + BLOCK]
                values = [x.reshape(-1, *block.shape).transpose(1, 2, 0) for x in parts(block.ravel())]
            new = (rng.random((some.stop - at, *block.shape), dtype=np.float32) < e[block]).astype(float).transpose(1, 0, 2)
            stay = (rng.random((some.stop - at, *block.shape), dtype=np.float32) >= left[block]).transpose(1, 0, 2) if left.any() else 1
            sums = [total + of @ x for total, of, x in zip(sums, (new * stay, (1 - new) * stay), values)]
        yield some, sums


def draw(weights, count, y, rest, gain, w, e, groups, draws, seed, arm=False, cost=0.0, across=False):
    """For `count` differences between two ways to treat the rows: their standard errors, whether the two sides are the same, whether
    an outcome decides them, and for new draws of the treatments, the outcomes as they are, each difference over its own standard
    error, an array (draw, difference).

    `weights(rows)`: an array (difference, row), the part of each row that the first side treats less that of the second, or the
    difference of its weights in a version. A difference is the mean of weight times `rest` over the treated rows, each row counted
    1 / e times, less that over the control rows, counted 1 / (1 - e) times, plus the mean of weight times `gain` over all rows.
    `rest`: the outcomes `y` less their predictions; `gain`: the predicted effects; `e`: each row's probability of treatment. An
    outcome is a value of `y` other than its arm's median, and decides no difference that every draw leaves without a standard error.
    `arm`: whether the standard errors take the amounts of the whole arm too, as those of the shares against nobody and everybody do (more()).
    `across`: whether these are scaled by the other arm.
    `cost`: what treating a person costs. In the draws a treatment earns as much, as it does where a verdict is easiest to get wrong: of the treated
    people with an outcome as many as that takes are left out, and people taken at random add, if treated, the amount of another one.
    A group that lies in one arm and has one probability is drawn as a whole,
    and the rows of the others one by one. A standard error sums over the groups, and only that of the data has the part of `gain`,
    which a draw leaves as it is."""
    order = np.argsort(groups, kind="stable")
    size = np.bincount(groups)
    starts = np.r_[0, np.cumsum(size)]
    whole = alike(w, groups) & alike(e, groups)
    times = 1 / e, 1 / (1 - e)
    arms = w * times[0], (1 - w) * times[1]
    amount = y - np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))
    has = amount != 0
    rate = cost / np.average(np.abs(amount[has]), weights=(arms[0] + arms[1])[has]) if cost and has.any() else 0.0  # the outcomes added for each treated person
    left = has * w * min(1, rate * len(w) / max(1, (has * arms[0]).sum()))
    most = np.zeros(len(size))
    np.maximum.at(most, groups, left)
    left = np.where(whole[groups], most[groups], left)  # a group drawn as a whole is left out as a whole
    same, decided, level, mean, square, seen, stays = True, False, 0.0, [0.0, 0.0], 0.0, [0.0, 0.0], 0.0
    for at in range(0, len(w), BLOCK):
        rows = order[at:at + BLOCK]
        a = weights(rows)
        same, decided = same & np.all(a == 0, axis=1), decided | np.any((a != 0) & has[rows], axis=1)
        level, stays = level + a @ gain[rows] / len(w), stays + a @ (rest * (1 - left))[rows]
        mean = [m + a @ (rest * of)[rows] / of.sum() for m, of in zip(mean, arms)]

    def errors(rows):
        a = weights(rows)
        error = (a * gain[rows] - level[:, None]) / len(w) + sum(sign * (a * rest[rows] - m[:, None]) * of[rows] / of.sum()
                                                                 for sign, m, of in zip((1, -1), mean, arms))
        return np.vstack([error, *(amounts(a, rows) * of[rows] for of in arms if arm)])

    def amounts(a, rows):
        """The amounts of the rows, the part of them that each difference counts first."""
        return np.vstack([a * amount[rows], np.abs(amount[rows])])

    def parts(rows):
        a = weights(rows)
        x = np.vstack([a * rest[rows], np.ones(len(rows)), *([amounts(a, rows)] if arm else [])])
        return x * times[0][rows], x * times[1][rows]

    for _, block in unit_sums(errors, order, starts):
        square = square + np.sum(block[:count]**2, axis=1)
        seen = [total + squares(x).sum(axis=0) for total, x in zip(seen, np.split(block[count:].T, 2, axis=1)) if arm]
    square = square + sum(more(total, of.sum(), other if across else None) for total, other, of in zip(seen, seen[::-1], arms) if arm)
    rng = np.random.default_rng([20261115, 5, seed])
    # In each draw a group has, in each arm, x and n: the sums over its rows there of the weighted outcomes, for each difference, and of
    # the weights. sums: by arm, the sums over the groups of x, n, x^2, n^2 and x n, and then of squares(). both: those of x1 x0, n1 n0, x1 n0
    # and x0 n1.
    cuts = [count, count + 1, 2 * count + 1, 2 * count + 2, 3 * count + 2]
    sums, both = [np.zeros((draws, cuts[-1] + arm * 2 * (count + 1))) for _ in arms], np.zeros((draws, 3 * count + 1))
    stacked = lambda rows: np.vstack(parts(rows))
    for first, block in unit_sums(stacked, order[np.repeat(whole, size)], np.r_[0, np.cumsum(size[whole])]):
        values = [np.hstack([x, x**2, x[:, :-1] * x[:, -1:], *map(squares, z)]) for x, *z in (np.split(x, [count + 1][:arm], axis=1) for x in np.split(block.T, 2, axis=1))]
        out = np.flatnonzero(left[first])
        for some, drawn in treatments(rng, e[first], draws):
            stay = rng.random((len(drawn), len(out)), dtype=np.float32) >= left[first[out]]
            for total, x, of in zip(sums, values, (drawn, 1 - drawn)):  # the control rows after the treated ones
                of[:, out] *= stay
                total[some] += of @ x
    products = lambda a, b: [np.einsum("gdk,gdk->dk", a, b), np.einsum("gdk,gd->dk", a[..., :-1], b[..., -1])]
    for length in np.unique(size[~whole]):  # the groups of one size together, as many as have rows and sums for a block
        first, step = starts[:-1][~whole & (size == length)], max(1, BLOCK // max(length, 2 * count + 2))
        for at in range(0, len(first), step):
            rows = order[first[at:at + step, None] + np.arange(length)]
            for some, x in drawn_by_group(rng, e, left, draws, parts, rows):
                x, z = zip(*((a[..., :count + 1], a[..., count + 1:]) for a in x))
                for total, a, b in zip(sums, x, z):
                    total[some] += np.hstack([a.sum(axis=0), *products(a, a), *([squares(b).sum(axis=0)] if arm else [])])
                both[some] += np.hstack([*products(*x), products(*x[::-1])[1]])
    centre = 0.0
    if rate:
        rows, size = rng.integers(0, len(w), BLOCK), rng.choice(np.abs(amount[has]), BLOCK)
        a = weights(rows)
        x, b = np.vstack([a * size, np.ones(BLOCK)]) * times[0][rows], np.vstack([a * size, size]) * times[0][rows]
        added = np.hstack([x.T, x.T**2, (x[:-1] * x[-1:]).T, *([squares(b.T)] if arm else [])])
        for at in range(0, draws, HELD):
            some = slice(at, min(at + HELD, draws))
            sums[0][some] += rng.poisson(rate * len(w) / BLOCK * e[rows], (some.stop - at, BLOCK)) @ added
        n0 = (1 - left).sum()
        centre = stays * (1 / (n0 + rate * len(w)) - 1 / n0) + a @ size * rate * len(w) / BLOCK / (n0 + rate * len(w))
    (x1, n1, *_), (x0, n0, *_) = of_arm = [np.split(total, cuts, axis=1) for total in sums]
    for n in n1, n0:
        n[n == 0] = np.nan  # a draw that leaves an arm empty has no difference and counts as 0
    variance = sum((x2 - 2 * x / n * xn + (x / n)**2 * n2) / n**2 for x, n, x2, n2, xn, _ in of_arm)
    x1x0, n1n0, x1n0, x0n1 = np.split(both, [count, count + 1, 2 * count + 1], axis=1)
    variance -= 2 * (x1x0 - x0 / n0 * x1n0 - x1 / n1 * x0n1 + x1 / n1 * x0 / n0 * n1n0) / (n1 * n0)
    variance += sum(more(x[-1], x[1], other[-1] if across else None) for x, other in zip(of_arm, of_arm[::-1]) if arm)
    live = variance > 1e-12 * np.nanmax(variance, axis=0)  # below it the rounding of the sums
    t = np.divide(x1 / n1 - x0 / n0 - centre, np.sqrt(np.where(live, variance, 1)), out=np.zeros_like(variance), where=live)
    return np.sqrt(square), same, decided & live.any(axis=0), t


SPECIAL = ("chances of 0.3 and 0.8", "strata", "customers", "visits", "returns", "predictions", "a noise in every row")


def special(kind, people, rate, times, seed):
    """Amounts with a mean of 20 and a log-SD of 1, a rate of purchases that rises with the first score, and a treatment that adds as many purchases
    for everybody, which earn what it costs. The people have a chance of treatment of 0.3 or 0.8; or come from two weeks with these chances, of which
    the second sells twice as much, and the week is the stratum; or have 1 to 9 visits each, treated as one or visit by visit; or return 15% of the purchases at a loss of 5; or predictions of their outcomes with an error; or a gain or loss beside any purchase,
    normal with SD 0.5."""
    rng = np.random.default_rng(seed)
    x, visits = rng.normal(size=people), 1 + rng.binomial(8, 0.25, people) if kind in ("customers", "visits") else np.ones(people, int)
    who = np.repeat(np.arange(people), visits)
    n, x = len(who), x[who]
    week = rng.random(n) < 0.5
    e = np.where(week, 0.3, 0.8) if kind in SPECIAL[:2] else np.full(n, 0.5)
    w = rng.random(n) < e
    if kind == "customers":
        w = (rng.random(people) < 0.5)[who]
    likely = rate * np.exp(0.8 * x - 0.32) * (rng.gamma(2, 0.5, people)[who] if n > people else np.where(week, 2 / 3, 4 / 3) if kind == "strata" else 1)
    y = (rng.random(n) < likely + rate * (times - 1) * w) * 20 * np.exp(rng.normal(size=n) - 0.5)
    mean = 20.0
    if kind == "returns":
        y, mean = np.where((y > 0) & (rng.random(n) < 0.15), -5, y), 0.85 * 20 - 0.15 * 5
    if kind == "a noise in every row":
        y = y + 0.5 * rng.normal(size=n)
    data = pd.DataFrame({"w": w.astype(int), "y": y, "m0": x, "m1": rng.normal(size=people)[who], "m2": 0.5 * x + rng.normal(size=people)[who], "who": who, "e": e, "week": week.astype(int)})
    options = {"cost": mean * rate * (times - 1)} | ({"group": "who"} if n > people else {}) | {SPECIAL[0]: {"propensity": "e"}, "strata": {"strata": "week"}}.get(kind, {})
    if kind == "predictions":
        data["mu0"] = mean * likely * np.exp(0.3 * rng.normal(size=n))
        data["mu1"] = data["mu0"] + mean * rate * (times - 1) * np.exp(0.3 * rng.normal(size=n) - 0.045)
        options |= {"mu0": "mu0", "mu1": "mu1"}
    return data, options


# kind, whether the cell is judged for its wrong or its right verdicts, and the test: for "rise" that of equal.test(), the people, the part treated, the part of
# the control people who buy, times as many treated ones, and the SD of the logarithm of the amounts; for "visit" the people and the part treated;
# for "flat" and "spend" those of ends.of_flat() and ends.of_spend(); for "special" the kind, the people, the part who buy and times as many; for "effect" that of answers.test()
RISE = [(4000, 0.5, 0.05, 2, 1.0), (4000, 0.3, 0.05, 1.75, 1.3), (8000, 0.5, 0.1, 1.5, 1.0), (10_000, 0.5, 0.01, 2.5, 1.0), (10_000, 0.7, 0.02, 2, 1.3), (10_000, 0.3, 0.02, 2, 0.7),
        (10_000, 0.2, 0.04, 1.4, 1.0), (15_000, 0.5, 0.015, 2, 1.4), (15_000, 0.15, 0.03, 3, 1.0), (40_000, 0.5, 0.004, 2, 1.1), (40_000, 0.5, 0.01, 1.35, 1.3), (40_000, 0.1, 0.01, 2, 1.0),
        (40_000, 0.8, 0.004, 3, 1.3), (100_000, 0.5, 0.002, 2, 1.0)]
EXPLORED = [*(("special", "", (kind, 6000, 0.02, 2.5)) for kind in SPECIAL),
            *(("effect", "", (name, treated, 30_000)) for name in ("revenue, effect", "revenue, no effect", "revenue, harm") for treated in (0.2, 0.5, 0.8))]
AMOUNTS = [(4000, 0.5, 0.05, 1, 1.2, 1.2, 1.2), (10_000, 0.5, 0.03, 1, 1.3, 1.0, 1.0), (10_000, 0.3, 0.03, 1, 1.5, 1.0, 1.0), (10_000, 0.7, 0.03, 1, 1.6, 1.0, 1.0), (30_000, 0.5, 0.01, 1, 1.4, 1.2, 1.2),
           (30_000, 0.2, 0.03, 1, 1.3, 0.8, 0.8), (10_000, 0.5, 0.03, 1.4, 1.2, 1.0, 1.0), (30_000, 0.3, 0.01, 1.5, 1.25, 1.2, 1.2)]
NOTHING = [(4000, 0.5, 0.02, 1, 1, 1.0, 1.0), (8000, 0.9, 0.03, 1, 1, 1.3, 1.3), (8000, 0.1, 0.03, 1, 1, 1.3, 1.3), (15_000, 0.8, 0.01, 1, 1, 1.0, 1.0), (30_000, 0.05, 0.02, 1, 1, 1.0, 1.0), (30_000, 0.95, 0.02, 1, 1, 1.0, 1.0)]
CELLS = [*(("rise", "wrong", cell) for cell in RISE), *(("visit", "wrong", cell) for cell in ((2000, 0.5), (5000, 0.2), (15_000, 0.8))), *(("flat", "wrong", cell) for cell in AMOUNTS + NOTHING),
         *(("special", "wrong" * (kind != SPECIAL[-1]), (kind, people, 0.03, 2)) for kind in SPECIAL for people in (3000, 8000)),
         *(("spend", "wrong", (rows, e, 0.03, 1.6, 1)) for rows, e in ((10_000, 0.5), (15_000, 0.3))), *(("spend", "", (rows, e, 0.03, 1.6, 2)) for rows, e in ((10_000, 0.5), (15_000, 0.3))),
         *(("flat", "", cell) for cell in ((10_000, 0.5, 0.03, 1, 2.2, 1.0, 1.0), (10_000, 0.2, 0.03, 1, 2.2, 1.0, 1.0), (10_000, 0.5, 0.03, 2, 1, 1.3, 0.9), (10_000, 0.5, 0.03, 1, 1, 1.4, 0.7))),
         *(("effect", "right", (name, treated, rows)) for name in ("revenue, effect", "revenue, no effect", "revenue, harm", "visit, effect", "visit, no effect", "visit, harm")
           for rows in (4500, 12_000, 40_000) for treated in (0.2, 0.5, 0.8)),
         *(("effect", "", (name, 0.9, rows)) for name in ("revenue, effect", "revenue, no effect", "revenue, harm") for rows in (12_000, 40_000))]

# the most of the tests with a wrong verdict, and the least part of today's right verdicts with visits, where the shares are seldom wrong
TODAY, BOUND, KEPT = package.draw, misses.bound(TRIALS["run"]), 0.95
COUNTS = f"{ends.COUNTS}, any right, everybody against nobody right"


def reduced(kind, cell, seed):
    """The reduced test of a cell that has one; a true difference other than 0 is in "effect" and in "spend" that earns more than its cost."""
    if kind == "rise":
        return ends.of_equal(cell, seed)
    if kind == "visit":
        return ends.of_equal((cell[0], "visit", cell[1]), seed)
    if kind == "flat":
        return ends.of_flat(cell, seed)
    if kind == "spend":
        return ends.of_spend(cell, seed)
    if kind == "special" and cell[0] == SPECIAL[0]:
        data, options = special(*cell, seed)
        return ends.reduced(data, {m: m for m in treat.MODELS}, treat.SHARES, options["cost"], lambda *_: 0, "e")
    if kind == "effect":
        name, treated, rows = cell
        value = lambda m, s: sizes.value(name, m, 1 if m == "everybody" else s)
        return ends.reduced(answers.test(name, treated, seed, rows), {m: m for m in treat.MODELS}, treat.SHARES, treat.WORLDS[name][2], lambda table, a, b, s: value(a, s) - value(b, s))
    return None


def judged(test, seed, ways):
    """The record of trial() for a reduced test."""
    d, *data = ends.observed(test)
    treated, against, record = ((test.a != 0) & test.w).sum(axis=1), np.arange(len(test.a)) < test.against, {}
    for label, draws, error in (("today", ends.permuted, ends.own),
                                *((label, ends.earning_the_cost, (ends.as_in_the_other_arm if across else ends.of_the_arm)(ARM)) for label, across in ways.items())):
        made, *new = draws(test, np.random.default_rng(seed))
        live = against & (data[0][0] > 0) & np.any(error(*new) > 0, axis=0)
        given = [ends.statistic(x, error(*data), live)[0] for x in (d, d - test.value)]
        side, out = ends.beyond(*given, ends.statistic(made, error(*new), live), None, live)
        for least in (0, *ends.LEAST[:None if label == "today" else 1]):
            given = np.where(treated < least, 0, side)
            sure = (given != 0) & (given == test.sign)
            record[f"{label}, {least} buyers" if least else label] = np.r_[ends.counted(test, given, out & (treated >= least)), sure.any(), sure[test.against - 1]]
    return record


def in_place(cost, across=False):
    """draw() for the differences from nobody and everybody, which come last in a call of compare() and have there, with a TREATED of -1, a last
    argument below 0; and the package's for the pairs of models before them and for the versions, whose intervals stay."""
    def use(weights, count, *args):
        *args, least = args
        cut = count - np.count_nonzero(np.broadcast_to(least, count) < 0)
        made = TODAY(lambda rows: weights(rows)[:cut], cut, *args)
        if cut == count:
            return made
        return [np.concatenate(x, axis=-1) for x in zip(made, draw(lambda rows: weights(rows)[cut:], count - cut, *args, True, cost, across))]
    return use


def trial(job):
    """For today's intervals of the shares against nobody and everybody, those with a rule on the treated buyers and the new ones, the numbers of
    COUNTS. A test that the command stops counts as none."""
    which, i, t = job
    kind, _, cell = CELLS[i] if which == "run" else EXPLORED[i]
    seed = SEED[which] + 10_000 * i + t
    test = reduced(kind, cell, seed)
    if test is not None:
        return judged(test, seed, WAYS[which])
    data, options = special(*cell, seed)
    record, package.TREATED = {}, -1
    for label, use in (("today", TODAY), *((label, in_place(options["cost"], across)) for label, across in WAYS[which].items())):
        package.draw = use
        try:
            top = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=REPLICATES, seed=seed, primary="V3", top=treat.SHARES, **options)["top"]
        except ValueError as error:
            if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
                raise
            return {"stopped": 1}
        finally:
            package.draw = TODAY
        turned = [p["separated"] * (-1 if p["b"] == "everybody" else 1) for p in top["against"]["pairs"]]
        record[label] = np.array([any(turned), 0, any(turned), -1 in turned, 1 in turned, 0, 0])
    return record


def run(path, which, cells):
    """A line for each of the cells not yet in `path`: the sums of its trials' records."""
    made, (before, done) = runs.made(), ends.read(path)
    if before not in (None, made):
        sys.exit(f"{path} was begun with {before}; this is {made}")
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in (made, *done.values())))
    left, trials, worlds = [i for i in cells if i not in done], TRIALS[which], CELLS if which == "run" else EXPLORED
    runs.log(path, f"{'resume' if done else 'start'}, {len(done)} cells done, {len(left)} left")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for i in left:
            total = {}
            for record in pool.imap_unordered(trial, [(which, i, t) for t in range(trials)], chunksize=5):
                total |= {key: total.get(key, 0) + x for key, x in record.items()}
            line = {"cell": i, **dict(zip(("kind", "judged", "world"), worlds[i])), "trials": trials, "stopped": total.pop("stopped", 0)}
            with Path(path).open("a") as f:
                f.write(json.dumps(line | {COUNTS: {k: x.tolist() for k, x in total.items()}}) + "\n")
    runs.log(path, "end")


def summary(path, out):
    """Each cell's shares of tests with a wrong verdict, and by world with an effect the right verdicts beside today's; for the check, what misses a line."""
    made, lines = ends.read(path)
    cells, worlds = [], {}
    for line in lines.values():
        counts, n = line.pop(next(key for key in line if key.startswith("wrong"))), line["trials"]
        cells.append(line | {"wrong": {label: x[0] / n for label, x in counts.items()}, "too low, too high": {label: [x[3] / n, x[4] / n] for label, x in counts.items()},
                             "right": {label: x[1] for label, x in counts.items() if x[1]},
                             "tests with any right one, with everybody against nobody": {label: [y / n for y in x[5:]] for label, x in counts.items() if any(x[5:])}})
        if line["kind"] == "effect" and line["world"][1] < 0.9:  # the cells with 90% treated are reported alone
            of = worlds.setdefault(line["world"][0], {})
            of |= {label: of.get(label, 0) + x[1] for label, x in counts.items()}
    kept = {name: {label: x / of["today"] for label, x in of.items()} for name, of in worlds.items()}
    beyond = [[c["cell"], c["wrong"]["new"]] for c in cells if c["judged"] == "wrong" and c["wrong"]["new"] > BOUND]
    fewer = [[name, x["new"], x["today, 20 buyers"]] for name, x in kept.items() if x["new"] < max(x["today, 20 buyers"], KEPT * name.startswith("visit"))]
    against_three = [[name, x["new"], x["today, 3 buyers"]] for name, x in kept.items() if name.startswith("revenue") and x["new"] < 0.9 * x["today, 3 buyers"]]
    result = {"cells": len(cells), "of": len(CELLS), "bound": BOUND, "wrong beyond it": beyond, "right verdicts below their line": fewer, "below 90% of those with a rule of 3 buyers": against_three}
    runs.write(out, {"made": made, "result": result, "right verdicts as a part of today's": kept, "cells": cells})
    print(json.dumps(result), json.dumps(kept), sep="\n")
    for c in cells:
        print(c["cell"], c["kind"], c["world"], c["judged"], {label: round(100 * x, 1) for label, x in c["wrong"].items()}, c["right"] or "", {label: [round(100 * y, 1) for y in x] for label, x in c["tests with any right one, with everybody against nobody"].items()} or "")


class Reached(Exception):
    """Carries the arguments of the draws for the table of the shares out of compare()."""


def timed(out, rounds=5):
    """The draws for the table of the shares of two models at 1,000,000 rows, 10,000 of them, the package's and the new ones in turns, each in a process
    of its own: the seconds, and the most memory of the process, which holds the data."""
    import resource  # which Windows does not have

    data, cost = equal.test(1_000_000, "revenue", 0.5, SEED["explore"] - 1, 0.03, 2, 1.1)

    def stop(*args):
        if np.ndim(args[-1]):
            raise Reached(args)
        return TODAY(*args)

    package.draw, package.TREATED = stop, -1
    try:
        compare(data, "w", "y", {m: m for m in treat.MODELS[:2]}, replicates=REPLICATES, seed=0, primary="V3", top=treat.SHARES, cost=cost)
    except Reached as reached:
        *args, _, seed, least = reached.args[0]
    package.draw = TODAY
    ways = {"today": lambda: TODAY(*args, 10_000, seed, least), "new": lambda: in_place(cost, True)(*args, 10_000, seed, least)}

    def one(way, pipe):
        begin = time.perf_counter()
        ways[way]()
        pipe.send([time.perf_counter() - begin, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024])

    fork, record = multiprocessing.get_context("fork"), {way: [] for way in ways}
    for r in range(rounds):
        for way in list(ways)[::1 if r % 2 else -1]:
            here, there = fork.Pipe()
            process = fork.Process(target=one, args=(way, there))
            process.start()
            record[way].append(here.recv())
            process.join()
            print(way, record[way][-1], flush=True)
    ratios = [new[0] / today[0] for today, new in zip(*record.values())]
    runs.write(out, {"made": runs.made(), "rows": len(data), "draws": 10_000, "seconds and MiB": record, "ratio of the seconds": [float(np.median(ratios)), min(ratios), max(ratios)]})


def main():
    if sys.argv[1] in WAYS:
        first, _, last = (sys.argv[3] if len(sys.argv) > 3 else f"0-{len(CELLS if sys.argv[1] == 'run' else EXPLORED) - 1}").partition("-")
        run(sys.argv[2], sys.argv[1], range(int(first), int(last or first) + 1))
    else:
        {"summary": summary, "time": timed}[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    main()
