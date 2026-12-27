"""What makes the table of the shares wrong where the treatment makes many more people buy, and what could mend it (DECISIONS.md D048). It judges
nothing.

    python simulation/ends.py cause RECORD.json            # the reader's first two cells, and the second with arms alike
    python simulation/ends.py run CELLS.jsonl [CELL ...]   # a line for each cell not yet in the file, of a set or one, and logs to CELLS.log
    python simulation/ends.py summary CELLS.jsonl RECORD.json
    python simulation/ends.py second CELLS.jsonl           # one more candidate, "as in the other arm", beside today's and the one chosen before it
    python simulation/ends.py choice CELLS.jsonl WIDER.jsonl RECORD.json   # which of the two, by the rule of D048 (wider.py second made WIDER.jsonl)
    python simulation/ends.py again CELLS.jsonl            # the cell of which `run` and `second` lost a part of the tests, with all candidates
    python simulation/ends.py draws RECORD.json            # four cells with 1,000 draws and with 10,000, the default of the command

A difference of the table is a sum over the people with an outcome other than 0. So a test is kept as these rows, the part of each that a
difference counts, and the size of each arm, and the draws need no other row. The estimates and the standard errors are those of compare(), to
rounding. Every candidate sees the same tests, with 1,000 draws of its own.
"""

import json
import multiprocessing
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import answers
import draws as check
import equal
import numpy as np
import pandas as pd
import right
import rise
import runs
import sizes
import treat

from uplift_compare import draws

SEED = 300_000_000  # each set of cells has ten million from it on, or one, and each cell ten thousand
DRAWS, TRIALS, CAUSE = 1000, 400, 4000
LEAST = (3, 20, 30)  # the treated people with an outcome who decide a difference, below which it gets no verdict: the rule of D046, and higher
PEOPLE = 1000  # people taken as they come, whose places the purchases have that earning_the_cost() adds
# Worlds of this study. In "flat" no score knows anything, so a share earns its part of the gain, which is what it costs: people, the part
# treated, the part of the control people who buy, times as many treated ones, times the amount, the SD of the logarithm of the treated amounts and
# of the control ones. In "spend" the amounts rise with the first score, and the treatment adds more purchases where they are small, so that it
# earns the same everywhere: people, the part treated, the part who buy, times as many treated ones on average, and what it earns over its cost.
SIZES = ((6000, 0.5), (20_000, 0.5), (20_000, 0.1), (20_000, 0.9))
FLAT = [(*size, 0.02, *world) for world in ((1, 1.25, 1, 1), (1, 1.5, 1, 1), (1, 2, 1, 1), (0.5, 4, 1, 1), (3, 1, 1, 1), (2, 1, 1.25, 1), (2, 1, 1.5, 1), (1, 1, 1.5, 0.5))
        for size in SIZES]
MORE = [(6000, 0.5, 0.03, 1.5, 1.6), (6000, 0.2, 0.03, 2, 1.1), (20_000, 0.1, 0.0057, 1.25 / 0.57, 0.9), (20_000, 0.2, 0.03, 1.5, 1.1)]  # the reader's later cells, as in rise.py
SPEND = [(*size, 0.02, times, earns) for times, earns in ((1, 1), (2, 1), (2, 2)) for size in SIZES]


def reduced(data, models, shares, cost, true, e=None):
    """A test as its rows with an outcome: `a`, an array (difference, row), of the shares against nobody and everybody, then of the pairs of
    models at each share; `value`, the true differences or their signs; `cost`, what each difference costs; `turn`, -1 where the difference is
    what the people left out earn with its sign turned."""
    y, w = data["y"].to_numpy(float), data["w"].to_numpy(bool)
    e = np.full(len(y), w.mean()) if e is None else data[e].to_numpy(float)
    at, some = np.flatnonzero(y), np.arange(min(len(y), PEOPLE))
    placed = {m: draws.Placed(data[c].to_numpy(float)) for m, c in models.items()}
    part = {(m, s): placed[m].part(s, np.r_[at, some]) for m in models for s in shares} | {("everybody", 1): 1.0}
    lines = [("against", m, b, s) for m in models for b in ("nobody", "everybody") for s in shares] + [("against", "everybody", "nobody", 1)]
    against, names = len(lines), list(models)
    lines += [("models", m, other, s) for s in shares for i, m in enumerate(names) for other in names[i + 1:]]
    a = np.array([part[m, s] - (part[b, s] if b in models else b == "everybody") + np.zeros(len(at) + len(some)) for _, m, b, s in lines])
    rest = np.ones(len(y), bool)
    rest[at] = False
    kinds, count = np.unique(e[rest], return_counts=True)  # the rows without an outcome, by their probability of treatment
    value = np.array([float(true(*line)) for line in lines])
    return SimpleNamespace(a=a[:, :len(at)], y=y[at], w=w[at], e=e[at], some=a[:, len(at):], some_e=e[some], n=len(y), against=against, names=lines,
                           turn=np.array([-1 if b == "everybody" else 1 for _, m, b, s in lines]), median=np.median(y), everybody=cost, value=value, sign=np.sign(np.round(value, 12)), kinds=kinds, count=count,
                           cost=np.array([cost * (b == "nobody") * s - cost * (b == "everybody") * (1 - s) for _, m, b, s in lines]),
                           treated=np.array([np.count_nonzero(w[rest & (e == k)]) for k in kinds]))


def of_equal(cell, seed):
    data, cost = equal.test(cell[0], "revenue", cell[1], seed, *cell[2:]) if len(cell) == 5 else equal.test(*cell, seed)
    return reduced(data, {m: m for m in treat.MODELS}, treat.SHARES, cost, lambda *_: 0)


def of_draws(i, t):
    check.WRONG = SEED + 20_000_000
    data, options, true = check.setting(i, t)
    cell = check.CELLS[i][2]
    sign = lambda table, a, b, s: 0 if len(cell) == 3 or cell[1] in (False, "halved") else 1 if a == "everybody" else true(table, a, b, s)
    return reduced(data, options["models"], options["top"], options.get("cost", 0), sign, "e")


def of_right(i, t):
    rows, name, treated = right.CELLS[i]
    value = lambda m, s: sizes.value(name, m, 1 if m == "everybody" else s)
    return reduced(answers.test(name, treated, SEED + 40_000_000 + 10_000 * i + t, rows), {m: m for m in treat.MODELS}, treat.SHARES, treat.WORLDS[name][2],
                   lambda table, a, b, s: value(a, s) - value(b, s))


def of_flat(cell, seed):
    rows, e, rate, times, scale, *sd = cell
    rng = np.random.default_rng(seed)
    w = rng.random(rows) < e
    sd = np.where(w, *sd)
    y = (rng.random(rows) < rate * np.where(w, times, 1)) * 20 * np.where(w, scale, 1) * np.exp(sd * rng.normal(size=rows) - sd**2 / 2)
    data = pd.DataFrame({"w": w.astype(int), "y": y} | {m: rng.normal(size=rows) for m in treat.MODELS})
    return reduced(data, {m: m for m in treat.MODELS}, treat.SHARES, 20 * rate * (times * scale - 1), lambda *_: 0)


def of_spend(cell, seed):
    rows, e, rate, times, earns = cell
    rng = np.random.default_rng(seed)
    w, x = rng.random(rows) < e, rng.normal(size=rows)
    gain, mean = 20 * rate * (times - 1), 20 * np.exp(x - 0.5)
    y = (rng.random(rows) < rate + w * gain / mean) * mean * np.exp(0.8 * rng.normal(size=rows) - 0.32)
    data = pd.DataFrame({"w": w.astype(int), "y": y} | dict(zip(treat.MODELS, (x, -x, rng.normal(size=rows)))))
    net = lambda m, s: 0 if m == "nobody" else gain * (1 - 1 / earns) * (1 if m == "everybody" else s)
    return reduced(data, {m: m for m in treat.MODELS}, treat.SHARES, gain / earns, lambda table, a, b, s: net(a, s) - net(b, s))


def shares_only(cell):
    """Whether a cell of draws.py has a table of shares, no group and no predictions."""
    table = cell[1] if len(cell) == 3 else cell[3]
    return table != "file" and "by person" not in cell and not any(word in cell[0] for word in ("visits", "stores", "known", "estimated"))


SETS = {"D047": (rise.CELLS, lambda i, t: of_equal(rise.CELLS[i], SEED + 10_000 * i + t)),
        "D044": (equal.CELLS, lambda i, t: of_equal(equal.CELLS[i], SEED + 10_000_000 + 10_000 * i + t)),
        "D029": ([cell for _, _, cell in check.CELLS], of_draws),
        "D046": (right.CELLS, of_right),
        "flat": (FLAT, lambda i, t: of_flat(FLAT[i], SEED + 50_000_000 + 10_000 * i + t)),
        "spend": (SPEND, lambda i, t: of_spend(SPEND[i], SEED + 51_000_000 + 10_000 * i + t)),
        "reader": (MORE, lambda i, t: of_equal(MORE[i], SEED + 52_000_000 + 10_000 * i + t))}
# without the cell of 120,000 rows with an amount in each, which takes as long as all the others
CELLS = [(name, i) for name, (cells, _) in SETS.items() for i, cell in enumerate(cells)
         if name != "D029" or check.CELLS[i][0] != "coverage" and shares_only(cell) and cell[-1] != 120_000]


def sums(a, e, y, median, in1, in0, rest1, rest0):
    """What the statistics take, for `in1` and `in0`, arrays (draw, row), how often a row is among the treated and the control people, and `rest1`
    and `rest0`, the sums of 1 / e and of 1 / e^2 over the people without an outcome in each: the differences less nothing, their squared
    standard errors, their third moments, and by arm the sums of the squared parts and of the squared amounts that a difference counts, the mean
    square of the amounts of the arm, and its size."""
    size, has = np.abs(y - median), y != median
    mean, square, third, arms = [], 0.0, 0.0, []
    for inside, chance, (n, n2), sign in ((in1, e, rest1, 1), (in0, 1 - e, rest0, -1)):
        x, k = a * (y / chance), len(a)
        part = a * (size / chance)
        total = inside @ np.vstack([x, x**2, x / chance, a**2 * has, part**2, part**3, 1 / chance, 1 / chance**2, has, (size / chance)**2]).T
        x, x2, xn, counted, q, cube, ones = np.split(total, range(k, 7 * k, k), axis=1)
        n, n2 = np.where(n + ones[:, 0] > 0, n + ones[:, 0], np.nan)[:, None], (n2 + ones[:, 1])[:, None]
        m = x / n
        mean.append(m)
        square = square + np.maximum(x2 - 2 * m * xn + m**2 * n2, 0) / n**2
        third = third + sign * cube / n**3
        arms.append((counted, q, np.divide(ones[:, 3], ones[:, 2], out=np.zeros(len(n)), where=ones[:, 2] > 0)[:, None], n))
    return mean[0] - mean[1], square, third, arms


def rests(test, treated):
    """The sums of 1 / e and 1 / e^2 over the people without an outcome in each arm, of whom `treated`, an array (draw, kind), are treated."""
    control, e = test.count - treated, test.kinds
    return (treated @ (1 / e), treated @ (1 / e**2)), (control @ (1 / (1 - e)), control @ (1 / (1 - e)**2))


def observed(test):
    d, *others = sums(test.a, test.e, test.y, test.median, test.w[None].astype(float), 1.0 - test.w[None], *rests(test, test.treated[None]))
    return d - test.cost, *others


def again(test, rng):
    return rests(test, rng.binomial(test.count, test.kinds, (DRAWS, len(test.kinds))))


def permuted(test, rng):
    """New draws of the treatments with the outcomes as they are, as in the package."""
    in1 = (rng.random((DRAWS, len(test.y)), dtype=np.float32) < test.e).astype(float)
    return sums(test.a, test.e, test.y, test.median, in1, 1 - in1, *again(test, rng))


def within(test, rng):
    """New tests from each arm by itself, as in the bootstrap-t: a row comes back as often as a Poisson number of mean 1 says."""
    copies = rng.poisson(1.0, (DRAWS, len(test.y)))
    d, *others = sums(test.a, test.e, test.y, test.median, (copies * test.w).astype(float), (copies * ~test.w).astype(float), *rests(test, test.treated[None]))
    return d - (observed(test)[0] + test.cost), *others


def ratio(test):
    """How many times as many treated people have an outcome as control people."""
    rate = lambda inside, e, others, kinds: (inside / e).sum() / ((inside / e).sum() + (others / kinds).sum())
    return rate(test.w, test.e, test.treated, test.kinds) / rate(~test.w, 1 - test.e, test.count - test.treated, 1 - test.kinds)


def by_odds(test, rng):
    """New draws of who among those with an outcome was treated, by the odds that the rates of the two arms give."""
    odds = ratio(test) * test.e / (1 - test.e)
    chance = odds / (1 + odds)
    in1 = (rng.random((DRAWS, len(test.y)), dtype=np.float32) < chance).astype(float)
    d, *others = sums(test.a, test.e, test.y, test.median, in1, 1 - in1, *again(test, rng))
    n1, n0 = (chance / test.e).sum() + test.count.sum(), ((1 - chance) / (1 - test.e)).sum() + test.count.sum()
    return d - test.a @ (test.y * (chance / test.e / n1 - (1 - chance) / (1 - test.e) / n0)), *others


def two_populations(test, rng):
    """New tests from two populations with the amounts of both arms. Of those with an outcome in the arm with more of them, the part beyond the
    rate of the other arm comes back in its own arm, as often as a Poisson number of mean 1 says; all others are treated or not by a new draw."""
    r, shape = ratio(test), (DRAWS, len(test.y))
    added = np.where(test.w, max(0, 1 - 1 / r), max(0, 1 - r))
    more, drawn, copies = rng.random(shape, dtype=np.float32) < added, rng.random(shape, dtype=np.float32) < test.e, rng.poisson(1.0, shape)
    in1, in0 = (np.where(more, copies * own, new).astype(float) for own, new in ((test.w, drawn), (~test.w, ~drawn)))
    d, *others = sums(test.a, test.e, test.y, test.median, in1, in0, *again(test, rng))
    centre = 0.0
    for own, chance, sign in ((test.w, test.e, 1), (~test.w, 1 - test.e, -1)):
        weight = 1 - added + added * own / chance
        centre = centre + sign * test.a @ (test.y * weight) / (weight.sum() + test.count.sum())
    return d - centre, *others


def earning_the_cost(test, rng):
    """New tests in which treating a person earns what it costs. Of the treated people with an outcome as many as the cost asks for are left out, and
    all others are treated or not by a new draw; then people taken at random add, if treated, the outcome of another one, as often as makes up the
    cost. Without a cost these are the draws of the package."""
    if not test.everybody:
        return permuted(test, rng)
    apart, k = test.y != test.median, test.some.shape[1]
    size = np.abs(test.y - test.median)[apart]
    rate = test.everybody / np.average(size, weights=np.where(test.w, 1 / test.e, 1 / (1 - test.e))[apart])  # added for each treated person
    treated = apart & test.w
    left = treated * min(1, rate * test.n / (treated / test.e).sum()) if treated.any() else 0.0 * test.w
    stay, drawn = (rng.random((DRAWS, len(test.y)), dtype=np.float32) for _ in range(2))
    stay, drawn, y = stay >= left, drawn < test.e, rng.choice(size, k)
    extra = rng.poisson(rate * test.n / k * test.some_e, (DRAWS, k))
    in1, in0 = (np.hstack(x).astype(float) for x in ((stay & drawn, extra), (stay & ~drawn, 0 * extra)))
    d, *others = sums(np.hstack([test.a, test.some]), np.r_[test.e, test.some_e], np.r_[test.y, y], test.median, in1, in0, *again(test, rng))
    n0 = (1 - left).sum() + test.count.sum()
    n1 = n0 + rate * test.n
    return d - test.a @ (test.y * (1 - left)) * (1 / n1 - 1 / n0) - test.some @ y * rate * test.n / k / n1, *others


def own(square, third, arms):
    return square


def one_more(square, third, arms):
    """With one person more in each arm, whose amount has the mean square of the arm."""
    return square + sum(m / n**2 for _, _, m, n in arms)


def of_the_arm(people):
    """With one person more, and with the amounts of the arm as those of so many people beside the ones whom a difference counts, where that makes
    their mean square larger; with None the arm's mean square in place of theirs."""
    def error(square, third, arms):
        mean = lambda k, q, m: m if people is None else (q + people * m) / (k + people)
        return square + sum(np.maximum((k + 1) * mean(k, q, m) - q, 0) / n**2 for k, q, m, n in arms)
    return error


def as_in_the_other_arm(people):
    """As of_the_arm(), with the mean square of the arm times what the people whom a difference counts have in the other arm as a part of all there,
    as if so many people with the mean square of that arm were among them. The luck of the few in one arm does not move it, and where a score
    finds people who buy for little or for much, the other arm knows."""
    def error(square, third, arms):
        for (k, q, m, n), (k_other, q_other, m_other, _) in zip(arms, arms[::-1]):
            part = (np.divide(q_other, m_other, out=np.zeros_like(q_other), where=m_other > 0) + people) / (k_other + people)
            square = square + np.maximum((k + 1) * (q + people * part * m) / (k + people) - q, 0) / n**2
        return square
    return error


def statistic(d, square, live):
    return np.divide(d, np.sqrt(square), out=np.zeros(np.broadcast(d, square).shape), where=live & (square > 0))


def skewness(x, live):
    return np.divide(x[1], x[0]**1.5, out=np.zeros(x[0].shape), where=live & (x[0] > 0))


def hall(t, skew):
    """Hall's transformation (1992) of a studentised difference with this skewness over the square root of its number."""
    return t + skew * t**2 / 3 + skew**2 * t**3 / 27 + skew / 6


# name: the draws, more draws whose critical values count where they are larger, and the standard error
CANDIDATES = {"today": (permuted, None, own), "within the arms": (within, None, own), "the wider of today and within": (permuted, within, own),
              "by odds": (by_odds, None, own), "two populations": (two_populations, None, own), "earning the cost": (earning_the_cost, None, own),
              "one more": (permuted, None, one_more), "ten of the arm": (permuted, None, of_the_arm(10)), "twenty of the arm": (permuted, None, of_the_arm(20)),
              "the whole arm": (permuted, None, of_the_arm(None)), "twenty, earning the cost": (earning_the_cost, None, of_the_arm(20))}


FIRST, OTHER = "twenty, earning the cost", "as in the other arm, earning the cost"
SECOND = {label: CANDIDATES[label] for label in ("today", FIRST)} | {OTHER: (earning_the_cost, None, as_in_the_other_arm(20))}


def beyond(t, true, made, wider, live):
    """Of the `live` differences of a table: 1 or -1 where the interval lies above or below 0, and whether it leaves out the true difference."""
    at = lambda x: [np.percentile(np.max(sign * x[:, live], axis=1), 97.5, method="weibull") for sign in (1, -1)]
    c = at(made) if wider is None else np.maximum(at(made), at(wider))
    side = lambda x: np.where(live, (x > c[0]).astype(int) - (x < -c[1]), 0)
    return side(t), side(true) != 0


COUNTS = "wrong, right, missed, too low, too high"


def counted(test, side, out):
    """Whether a verdict of a table is wrong, the number of right ones, whether an interval leaves out a true difference, and whether a wrong verdict
    takes the gain of the people whom its two sides treat differently as too low, and as too high."""
    wrong = (side != 0) & (side != test.sign)
    return np.array([wrong.any(), np.sum((side != 0) & ~wrong), out.any(), np.any(wrong & (side * test.turn < 0)), np.any(wrong & (side * test.turn > 0))])


def trial(job):
    """The numbers of counted() for each candidate and table; the rules of LEAST on today's intervals are candidates too."""
    name, i, t = job
    test = SETS[name][1](i, t)
    if not test.w.any() or test.w.all():
        return {}
    d, *data = observed(test)
    decided, against = data[0][0] > 0, np.arange(len(test.a)) < test.against
    draw = lru_cache(lambda which: which(test, np.random.default_rng([t, *which.__name__.encode()])))
    treated = ((test.a != 0) & test.w & (test.y != test.median)).sum(axis=1)
    record = {}
    for label, (first, second, error) in CANDIDATES.items():
        live = decided & np.any(error(*draw(first)[1:]) > 0, axis=0)
        given = [statistic(x, error(*data), live)[0] for x in (d, d - test.value)]
        new = [None if which is None else statistic(draw(which)[0], error(*draw(which)[1:]), live) for which in (first, second)]
        forms = {label: (given, new)}
        if label == "today":
            forms["Hall"] = [hall(x, skewness(data, live)[0]) for x in given], [hall(new[0], skewness(draw(first)[1:], live)), None]
        for form, (given, new) in forms.items():
            for of, table in ((form, against), (f"{form}, models", ~against)):
                side, out = beyond(*given, *new, live & table)
                record[of] = counted(test, side, out)
                for least in LEAST if of == "today" else ():
                    record[f"today, {least} buyers"] = counted(test, np.where(treated < least, 0, side), out & (treated >= least))
    return record


def run(path, only):
    """A line for each cell not yet in `path`: the sums of its trials' records."""
    made, (before, done) = runs.made(), read(path)
    if before not in (None, made):
        sys.exit(f"{path} was begun with {before}; this is {made}")
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in (made, *done.values())))
    left = [(name, i) for name, i in CELLS if f"{name} {i}" not in done and (not only or name in only or f"{name} {i}" in only)]
    runs.log(path, f"{'resume' if done else 'start'}, {len(done)} cells done, {len(left)} left")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for name, i in left:
            total = {}
            for record in pool.imap_unordered(trial, [(name, i, t) for t in range(TRIALS)], chunksize=5):
                total |= {key: total.get(key, 0) + x for key, x in record.items()}  # a test without a treated buyer has no record
            with Path(path).open("a") as f:
                f.write(json.dumps({"cell": f"{name} {i}", "world": SETS[name][0][i], "trials": TRIALS, COUNTS: {k: x.tolist() for k, x in total.items()}}) + "\n")
    runs.log(path, "end")


def read(path):
    """What made the run, and its lines by cell, without a last line that a stopped run left incomplete."""
    lines = [json.loads(line) for line in Path(path).read_text().splitlines(keepends=True) if line.endswith("\n")] if Path(path).exists() else []
    return (lines[0], {line["cell"]: line for line in lines[1:]}) if lines else (None, {})


def whole(path):
    """read(), with the lines of ends-again.jsonl in the place of those of their cells. Before it each test without a treated buyer set the sums of its
    cell back to nothing; one cell has such tests."""
    made, lines = read(path)
    again = read(Path(__file__).with_name("ends-again.jsonl"))[1]
    return made, {cell: line | {COUNTS: {label: again.get(cell, line)[COUNTS][label] for label in line[COUNTS]}} for cell, line in lines.items()}


def more_draws(out):
    """Whether the number of draws moves the rates: the same tests with 1,000 draws and with 10,000, for the intervals of today and one candidate."""
    global DRAWS, CANDIDATES
    CANDIDATES = {label: CANDIDATES[label] for label in ("today", "twenty of the arm")}
    cells = []
    for name, i in (("D047", 1), ("D044", 3), ("D029", 17), ("D046", 28)):
        cells.append({"cell": f"{name} {i}", "world": SETS[name][0][i], "trials": TRIALS})
        for DRAWS in (1000, 10_000):  # the workers are forked with the number
            with multiprocessing.get_context("fork").Pool(4) as pool:
                records = pool.map(trial, [(name, i, t) for t in range(TRIALS)], chunksize=5)
            cells[-1][DRAWS] = {label: sum(r[label] for r in records).tolist() for label in CANDIDATES}
        print(json.dumps(cells[-1]))
    runs.write(out, {"made": runs.made(), "counts": COUNTS, "cells": cells})


GROUPS = {"purchases rise, the reader's later cells": lambda name, i: name == "reader", "purchases rise, D047": lambda name, i: name == "D047", "purchases rise a little, D044": lambda name, i: name == "D044",
          "no effect, D029": lambda name, i: name == "D029" and check.CELLS[i][0] == "wrong", "amounts of another shape, D029": lambda name, i: name == "D029" and check.CELLS[i][0] == "weakness",
          "amounts rise by 1.25 or 1.5": lambda name, i: name == "flat" and i < 8, "amounts rise by 2 or 4": lambda name, i: name == "flat" and 8 <= i < 16,
          "purchases rise by 3": lambda name, i: name == "flat" and 16 <= i < 20, "purchases rise by 2, amounts spread": lambda name, i: name == "flat" and 20 <= i < 28,
          "amounts spread by 1.5 against 0.5": lambda name, i: name == "flat" and i >= 28, "amounts follow a score": lambda name, i: name == "spend" and i < 8,
          "effect, D029": lambda name, i: name == "D029" and check.CELLS[i][0] == "right",
          **{f"{world}, D046": lambda name, i, world=world: name == "D046" and right.CELLS[i][1] == world for world in dict.fromkeys(name for _, name, _ in right.CELLS)},
          "effect, amounts follow a score": lambda name, i: name == "spend" and i >= 8}


def summary(path, out):
    """For each group of cells and candidate: the largest share of tests with a wrong verdict and its cell, the right verdicts as a part of today's, and
    the largest share of tests in which an interval leaves out a true difference, where the size of these is known."""
    made, lines = whole(path)
    sets = {cell.split()[0] for cell in lines}  # each of them whole
    if missing := [f"{name} {i}" for name, i in CELLS if name in sets and f"{name} {i}" not in lines]:
        sys.exit(f"{path} lacks {len(missing)} cells, the first {missing[0]}")
    groups = {}
    for group, holds in GROUPS.items():
        cells = {f"{name} {i}": lines[f"{name} {i}"][COUNTS] for name, i in CELLS if name in sets and holds(name, i)}
        if not cells:
            continue
        groups[group] = {"cells": len(cells)}
        for label in next(iter(cells.values())):
            wrong, cell = max((of[label][0] / TRIALS, cell) for cell, of in cells.items())
            rights = [sum(of[x][1] for of in cells.values()) for x in (label, "today, models" if label.endswith("models") else "today")]
            groups[group][label] = {"wrong": wrong, "in": cell, "too low, too high there": [x / TRIALS for x in cells[cell][label][3:]], "above 8.3%": sum(of[label][0] / TRIALS > 0.083 for of in cells.values()), "right": rights[0], "of today's": rights[0] / rights[1] if rights[1] else None}
            if not group.startswith("effect, D029"):
                groups[group][label]["missed"] = max(of[label][2] / TRIALS for of in cells.values())
    Path(out).write_text(json.dumps({"made": made, "trials": TRIALS, "draws": DRAWS, "groups": groups}).replace('}, "', '},\n "') + "\n")
    for group, of in groups.items():
        print(f"{group}, {of['cells']} cells")
        for label, x in of.items():
            if label != "cells" and not label.endswith("models"):
                kept = "" if x["of today's"] is None else "  right {right:7d}, {part:4.0%} of today's".format(right=x["right"], part=x["of today's"])
                print(f"    {label:32s} wrong {100 * x['wrong']:5.1f}% (low {100 * x['too low, too high there'][0]:5.1f}, high {100 * x['too low, too high there'][1]:4.1f}) {x['in']:9s} above {x['above 8.3%']:2d}  missed {100 * x.get('missed', np.nan):5.1f}%{kept}")


def choice(path, special, out):
    """The three conditions of D048 under which OTHER takes the place of FIRST, on the records of `second` here and in wider.py."""
    (made, lines), (made_special, others) = whole(path), read(special)
    of = lambda holds: {f"{name} {i}": lines[f"{name} {i}"][COUNTS] for name, i in CELLS if name != "D029" and holds(name, i)}
    kept = lambda cells, label: sum(x[label][1] for x in cells.values()) / sum(x["today"][1] for x in cells.values())
    rise = of(lambda name, i: name in ("D047", "D044", "reader") or name == "flat" and 16 <= i < 20)
    wrong = {label: [[cell, x[label][0] / TRIALS] for cell, x in rise.items()] + [[line["world"][0], line[COUNTS][label][0] / line["trials"]] for line in others.values()
                     if line["kind"] == "special" and not line["world"][0].startswith("a noise")] for label in (FIRST, OTHER)}
    score = {label: kept(of(GROUPS["effect, amounts follow a score"]), label) for label in (FIRST, OTHER)}
    worlds = {world: {label: kept(of(GROUPS[f"{world}, D046"]), label) for label in (FIRST, OTHER)} for world in ("revenue, effect", "revenue, no effect", "revenue, harm")}
    larger = {name: {label: sum(x[label][1] for x in cells) / sum(x["today"][1] for x in cells) for label in (FIRST, OTHER)} for name in worlds
              for cells in [[line[COUNTS] for line in others.values() if line["world"][0] == name]]}
    met = [all(x <= 0.075 for _, x in wrong[OTHER]), score[OTHER] >= 0.65, all(x[OTHER] >= x[FIRST] - 0.02 for x in worlds.values())]
    result = {"cells with rising purchases": len(rise), "the most wrong": {label: max(x, key=lambda x: x[1]) for label, x in wrong.items()}, "beyond 7.5%": [x for x in wrong[OTHER] if x[1] > 0.075],
              "kept where the amounts follow a score": score, "kept with revenue": worlds, "with 30,000 people": larger, "conditions met": met, "takes": OTHER if all(met) else FIRST}
    Path(out).write_text(json.dumps({"made": [made, made_special], **result}) + "\n")
    print(json.dumps(result, indent=1))


def looked_at(job):
    """A test of a cell: its differences less the cost and their standard errors, the critical values of the table and of each difference alone, the
    treated and the control people with an outcome whom each counts, and its verdicts."""
    i, t = job
    test = of_equal(CAUSES[i][1], SEED + 60_000_000 + 10_000 * i + t)
    d, *data = observed(test)
    made, *new = permuted(test, np.random.default_rng([t]))
    m = slice(test.against)
    live = data[0][0] > 0
    x = statistic(made, new[0], live)[:, m]
    c = [np.percentile(np.max(sign * x, axis=1), 97.5, method="weibull") for sign in (1, -1)]
    inside = test.a[m] != 0
    return np.array([d[0, m], np.sqrt(data[0][0][m]), *np.percentile(x, (2.5, 97.5), axis=0), (inside & test.w).sum(axis=1), (inside & ~test.w).sum(axis=1)]), c


READER = rise.CELLS[:2]
CAUSES = [("the reader's first cell", READER[0]), ("the reader's second cell", READER[1]),
          ("the second cell with as many buyers and no effect", (*READER[1][:2], READER[1][2] * (1 + READER[1][3]) / 2, 1 + 1e-9, READER[1][4]))]


def cause(out):
    """The studentised differences of the test beside those of the draws, difference by difference and for the table, and beside the differences over
    the mean standard error in place of the test's own."""
    cells, names = [], [line[1:] for line in of_equal(READER[1], SEED).names]
    for i, (label, cell) in enumerate(CAUSES):
        with multiprocessing.get_context("fork").Pool(4) as pool:
            x, c = map(np.array, zip(*pool.map(looked_at, [(i, t) for t in range(CAUSE)], chunksize=20)))
        d, se, low, high, treated, control = x.transpose(1, 0, 2)
        t = np.divide(d, se, out=np.full_like(d, -np.inf), where=se > 0)  # without a purchase the difference from nobody is the cost alone
        t = np.where((se == 0) & (d > 0), np.inf, t)
        side = (se > 0) * ((t > c[:, :1]).astype(int) - (t < -c[:, 1:]))
        lines = [{"a": a, "b": b, "share": s, "treated and control people who bought": [float(x[:, j].mean()) for x in (treated, control)],
                  "2.5% and 97.5% points of the test": np.percentile(t[:, j], (2.5, 97.5)).tolist(), "of the draws": [float(x[:, j].mean()) for x in (low, high)],
                  "of the test with the mean standard error": np.percentile(d[:, j] / se[:, j].mean(), (2.5, 97.5)).tolist(),
                  "beyond the draws of this difference alone": [float(np.mean(t[:, j] < low[:, j])), float(np.mean(t[:, j] > high[:, j]))],
                  "beyond those of the table": [float(np.mean(side[:, j] * sign > 0)) for sign in (-1, 1)],
                  "correlation of the difference and its standard error": float(np.corrcoef(d[:, j], se[:, j])[0, 1])} for j, (a, b, s) in enumerate(names[:d.shape[1]])]
        turn = np.array([-1 if b == "everybody" else 1 for _, b, _ in names[:d.shape[1]]])
        low_side, kinds = side * turn < 0, {f"a share and {b}": [j for j, (a, of, _) in enumerate(names[:d.shape[1]]) if of == b and a != "everybody"] for b in ("everybody", "nobody")}
        few = [j for j, (_, b, s) in enumerate(names[:d.shape[1]]) if b == "everybody" and s >= 0.7]
        wrong = np.any(side != 0, axis=1)
        cells.append({"cell": label, "world": cell, "tests": CAUSE, "wrong": float(np.mean(wrong)), "takes a gain as too low": float(np.mean(np.any(low_side, axis=1))), "as too high": float(np.mean(np.any(side * turn > 0, axis=1))),
                      "takes it as too low between": {kind: float(np.mean(np.any(low_side[:, of], axis=1))) for kind, of in kinds.items()},
                      "wrong on the top 70% or 90% against everybody": float(np.mean(np.any(side[:, few] != 0, axis=1))),
                      "wrong on another row alone": float(np.mean(wrong & ~np.any(side[:, few] != 0, axis=1))),
                      "critical values of the draws": c.mean(axis=0).tolist(), "97.5% points of the table's largest": [float(np.percentile(np.max(sign * t, axis=1), 97.5)) for sign in (1, -1)], "rows": lines})
    Path(out).write_text(json.dumps({"made": runs.made(), "cells": cells}).replace('{"cell"', '\n{"cell"').replace('{"a"', '\n  {"a"') + "\n")
    for of in cells:
        print({key: x for key, x in of.items() if key != "rows"})
        for line in of["rows"]:
            if line["b"] == "everybody" and line["share"] >= 0.7 or line["share"] == 1:
                print("   ", {key: np.round(x, 3).tolist() if isinstance(x, (list, float)) else x for key, x in line.items()})


if __name__ == "__main__":
    if sys.argv[1] in ("cause", "draws"):
        {"cause": cause, "draws": more_draws}[sys.argv[1]](sys.argv[2])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "second":
        CANDIDATES = SECOND
        run(sys.argv[2], [name for name in SETS if name != "D029"])
    elif sys.argv[1] == "again":
        CANDIDATES |= SECOND
        run(sys.argv[2], ["D046 15"])
    elif sys.argv[1] == "choice":
        choice(*sys.argv[2:])
    else:
        summary(*sys.argv[2:])
