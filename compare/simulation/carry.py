"""Intervals of the shares against nobody and everybody that count the 20 people beside those of a difference as people who carry the amounts, and their
check, run after the commit that registers it (DECISIONS.md D053).

    python simulation/carry.py run CELLS.jsonl [FIRST-LAST]     # a line for each third of a cell not yet in the file, and logs to CELLS.log
    python simulation/carry.py summary CELLS.jsonl RECORD.json
    python simulation/carry.py same RECORD.json                 # outcomes of 0 and 1: the table with "carriers" is that of today to the last bit
    python simulation/carry.py confirm CELLS.jsonl RECORD.json  # some cells with the package that has "carriers" (D055)

The first three need the package before D055, at 61f4a1a.
Three forms see the same tests: "today", the intervals of D049; "carriers", in which the 20 people are 20 times carriers(); and "by amounts", the second
candidate, which weights the people whom a difference counts, and the mean square of the arm, by the squares of the amounts. A test that has a reduced form
in ends.py runs in it, and each other one through compare().
"""

import json
import multiprocessing
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import again
import draws as check
import each
import ends
import equal
import large
import misses
import numpy as np
import own
import pandas as pd
import reader
import reader_rise
import rise
import runs
import strata
import treat
import twice
import wider

from uplift_compare import compare
from uplift_compare import draws as package

SEED, TRIALS, PARTS, SAME, REPLICATES, DRAWS = 440_000_000, 1500, 3, 20, 20, 50  # 1,000 draws in each test
FORMS, ARM = ("today", "carriers", "by amounts"), package.ARM
LITTLE = [(10_000, 0.5, 0.001, 2, 0.6), (10_000, 0.5, 0.005, 2, 0.6), (10_000, 0.2, 0.0025, 2, 0.6)]  # as in large.py, but 60% of the people buy for little
SPREAD = {("wider", 51), ("wider", 52), ("draws", 151), ("draws", 152)}  # the treatment changes how much the amounts spread: reported
# Every design of zero.py whose outcome is not 0 or 1, then those of large.py and each.py and two more kinds, all without a true difference but "rare"
WRONG = [*(("wider", i) for i, (kind, judged, cell) in enumerate(wider.CELLS) if kind in ("rise", "flat", "special") or kind == "spend" and judged),
         *(("rise", i) for i in range(len(rise.CELLS))), *(("equal", i) for i, cell in enumerate(equal.CELLS) if cell[1] == "revenue"),
         *(("reader", i) for i, cell in reader.CELLS.items() if cell[4]), *(("reader-rise", i) for i in range(len(reader_rise.CELLS))),
         *(("strata", i) for i in (1, 3, 5)), *(("draws", i) for i, (kind, _, cell) in enumerate(check.CELLS) if kind in ("wrong", "weakness")
                                                and "file" not in cell and cell[1] is not True and "purchase" not in cell[0] and "visits" not in cell[0]),
         *(("large", i) for i in range(len(large.CELLS))), *(("little", i) for i in range(len(LITTLE))), *(("each", i) for i in range(len(each.CELLS))),
         *(("rare", i) for i, cell in enumerate(own.CELLS) if cell[0] == "rare")]
RIGHT = [*(("wider", i) for i, (kind, _, cell) in enumerate(wider.CELLS) if kind == "effect" and "revenue" in cell[0]), *(("twice", i) for i in range(len(twice.CELLS)))]
CELLS = [*(("wrong", *cell) for cell in WRONG), *(("right", *cell) for cell in RIGHT)]
# Reported: shops whose amounts spread widely and a treatment that earns three times its cost, for everybody or for the half whom the first model finds: the
# people, half of them treated, who gains, and the SD of the logarithm of the amounts. 5% buy, and 5 in a hundred more of those who gain.
BROAD = [(10_000, "all", 1.5), (20_000, "half", 1.5), (20_000, "all", 2.0)]
CELLS += [("reported", "broad", i) for i in range(len(BROAD))]
CONFIRM = (30, 32, 38, 40, 87, 111, 120, 134, 145)  # strata, customers, predictions, a gain or loss in every row, weeks, 95% treated, stores, 60% buy for little, costs taken off
# the designs of zero.py with an outcome of 0 or 1
BINARY = [*(("wider", i) for i, (kind, *_) in enumerate(wider.CELLS) if kind == "visit"), *(("stay", i) for i in range(len(again.STAY))),
          *(("equal", i) for i, cell in enumerate(equal.CELLS) if cell[1] == "visit"), *(("reader", i) for i, cell in reader.CELLS.items() if not cell[4]),
          *(("strata", i) for i in (0, 2, 4, 6)), *(("draws", i) for i, (kind, _, cell) in enumerate(check.CELLS) if kind == "wrong"
                                                    and "file" not in cell and ("purchase" in cell[0] or "visits" in cell[0]))]


def carriers(size):
    """How many people carry the amounts as well as one person would if all were alike: 1 for amounts that are alike, and more the fewer people have most
    of them. `size`: the amounts of the file without a sign, those that are 0 left out."""
    return len(size) * (size**2).sum() / size.sum() ** 2 if len(size) else 1.0


def broad(people, who, spread, seed):
    """The data, the cost and the signs of the true differences."""
    rng = np.random.default_rng(seed)
    x, w = rng.normal(size=(people, 3)), rng.random(people) < 0.5
    scores, gains = x[:, :2] + 0.5 * rng.normal(size=(people, 2)), (x[:, 0] > 0) | (who == "all")
    y = (rng.random(people) < np.clip(0.05 * np.exp(0.5 * x[:, 2] - 0.125), 0, 1) + 0.05 * (gains & w)) * 30 * np.exp(rng.normal(0, spread, people) - spread**2 / 2)
    more = [1] * 5  # than nobody; of the shares that the first model finds only the smallest earns less than everybody where half of the people gain
    return pd.DataFrame({"w": w.astype(int), "y": y, "A": scores[:, 0], "B": scores[:, 1]}), 0.5, np.array([*more, -1, *([1 if who == "half" else -1] * 4), *more, *[-1] * 5, 1])


def test(name, i, seed):
    """A reduced test of ends.py, or the data of a test, the options of compare() and the signs of the true differences, 0 if None."""
    three = {"models": {m: m for m in treat.MODELS}, "top": treat.SHARES}
    if name == "wider":
        kind, _, cell = wider.CELLS[i]
        if kind == "visit":
            data, cost = equal.test(cell[0], "visit", cell[1], seed)
            return data, three | {"cost": cost}, None
        if kind != "special" or cell[0] == wider.SPECIAL[0]:
            return wider.reduced(kind, cell, seed)
        data, options = wider.special(*cell, seed)
        return data, three | options, None
    if name in ("rise", "equal") and (name == "rise" or equal.CELLS[i][1] == "revenue"):
        return ends.of_equal((rise if name == "rise" else equal).CELLS[i], seed)
    if name in ("equal", "stay"):
        data, options = again.stay(*again.STAY[i], seed) if name == "stay" else equal.test(*equal.CELLS[i], seed)
        return data, three | (options if name == "stay" else {"cost": options}), None
    if name == "twice":
        return ends.of_spend(twice.CELLS[i], seed)
    if name == "strata":
        _, effect, parts, outcome = strata.CELLS[i]
        return strata.data(effect, parts, outcome, seed)[0], {"models": {"x": "x", "z": "z"}, "top": (0.2, 0.8), "strata": "part"} | ({"group": "customer"} if "customers" in parts else {}), None
    if name == "draws":
        check.WRONG = seed - 10_000 * i
        data, options, _ = check.setting(i, 0)
        del options["seed"], options["primary"]
        return data, options, None
    if name == "rare":
        data, models, shares = own.test(own.CELLS[i], seed)
        return data.assign(y=data["y"] - data["cost"].fillna(0)), {"models": {m: m for m in models}, "top": shares}, own.signs(own.CELLS[i])["against"]
    if name in ("reader", "reader-rise"):
        *people, spread = reader_rise.CELLS[i] if name == "reader-rise" else (0,)
        data, cost, options = reader.test((*people, float(np.sqrt(spread**2 - 0.16)), "") if people else reader.CELLS[i], seed)
        return data, {"models": {m: m for m in reader.MODELS}, "top": reader.SHARES, "cost": cost} | options, None
    if name == "broad":
        data, cost, signs = broad(*BROAD[i], seed)
        return data, {"models": {"A": "A", "B": "B"}, "top": large.SHARES, "cost": cost}, signs
    data, cost = each.test(*each.CELLS[i], seed) if name == "each" else large.test(*large.CELLS[i], seed) if name == "large" else large.test(*LITTLE[i], seed, 0.6)
    return data, {"models": {"A": "A", "B": "B"}, "top": large.SHARES, "cost": cost}, None


def over(x, y):
    return np.divide(x, y, out=np.zeros(np.broadcast(x, y).shape), where=y > 0)


def fourth(sums):
    """The sums of ends.py, with the fourth powers of the parts that a difference counts and of the amounts, and the squares of these, by arm."""
    def use(a, e, y, median, in1, in0, *rests):
        *others, arms = sums(a, e, y, median, in1, in0, *rests)
        part = [[inside @ np.vstack([(a * z) ** 4, z**4, z**2]).T, *arm] for inside, z, arm in ((in1, np.abs(y - median) / e, arms[0]), (in0, np.abs(y - median) / (1 - e), arms[1]))]
        return *others, [(*arm, x[:, :len(a)], over(x[:, -2:-1], x[:, -1:])) for x, *arm in part]
    return use


ends.sums = fourth(ends.sums)


def widened(people, by_amounts=False):
    """The squared standard error of ends.as_in_the_other_arm() with so many people beside those of a difference, or that of "by amounts"."""
    def error(square, third, arms):
        for (k, q, m, n, q4, m4), (k_other, q_other, m_other, _, q4_other, m4_other) in zip(arms, arms[::-1]):
            if by_amounts:
                k, k_other, m, m_other = over(q**2, q4), over(q_other**2, q4_other), m4, m4_other
            part = (over(q_other, m_other) + people) / (k_other + people)
            square = square + np.maximum((k + 1) * (q + people * part * m) / (k + people) - q, 0) / n**2
        return square
    return error


def of_reduced(test, seed):
    """For each form the sides of the verdicts of a reduced test."""
    d, *data = ends.observed(test)
    made, *new = ends.earning_the_cost(test, np.random.default_rng(seed))
    against, sides = (np.arange(len(test.a)) < test.against) & (data[0][0] > 0), {}
    size = np.abs(test.y - test.median)
    for form, error in zip(FORMS, (widened(ARM), widened(ARM * carriers(size[size > 0])), widened(ARM, True)), strict=True):
        live = against & np.any(error(*new) > 0, axis=0)
        given = ends.statistic(d, error(*data), live)[0]
        sides[form] = ends.beyond(given, given, ends.statistic(made, error(*new), live), None, live)[0][:test.against]
    return sides


SQUARES, MORE, DRAW = package.squares, package.more, package.draw


def squares(x):
    """What more_by_amounts() sums, in as many values as squares() of the package."""
    part, whole = x[..., :-1], x[..., -1:]
    return np.concatenate([part**4, part**2, whole**2, whole**4], axis=-1)


def more_by_amounts(own, other, n):
    count = own.shape[-1] // 2 - 1
    (q4, square, whole, whole4), (q4_other, square_other, whole_other, whole4_other) = (np.split(x, [count, 2 * count, 2 * count + 1], axis=-1) for x in (own, other))
    k, k_other = over(square**2, q4), over(square_other**2, q4_other)
    beside = over(whole4, whole) * (over(square_other * whole_other, whole4_other) + ARM) / (k_other + ARM)
    return np.maximum((k + 1) * (square + ARM * beside) / (k + ARM) - square, 0) / n**2


def draw(form, weights, count, y, rest, gain, w, e, groups, draws, seed, cost=None, beside=0):
    """draw() of the package with the standard errors of a form. With "carriers" the amounts, the outcomes less the median of their arm, set how many people
    stand for ARM. The families without a cost, which have no part in the table, get few draws."""
    size = np.abs(y - np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0])))
    package.ARM = ARM * carriers(size[size > 0]) if form == "carriers" else ARM
    package.squares, package.more = (squares, more_by_amounts) if form == "by amounts" else (SQUARES, MORE)
    return DRAW(weights, count, y, rest, gain, w, e, groups, 40 if cost is None else draws, seed, cost=cost, beside=beside)


def table(data, options, seed, form):
    """The table of the shares from compare() with the intervals of a form."""
    package.DRAWS, package.draw = DRAWS, partial(draw, form)
    return compare(data, "w", "y", replicates=REPLICATES, seed=seed, primary="V3", **options)["top"]["against"]


def of_data(data, options, seed):
    """of_reduced() for data. They have a reduced form if they have no groups, strata or predictions and few probabilities, and most outcomes of each arm are 0."""
    options = {key: x for key, x in options.items() if x is not None}
    if not set(options) - {"models", "top", "cost", "propensity"} and not data.groupby("w")["y"].median().any() and ("propensity" not in options or data["e"].nunique() < 10):
        return of_reduced(ends.reduced(data, options["models"], options["top"], options.get("cost", 0), lambda *_: 0, options.get("propensity")), seed)
    try:
        return {form: np.array([p["separated"] for p in table(data, options, seed, form)["pairs"]]) for form in FORMS}
    except ValueError as error:
        if not any(text in str(error) for text in ("the treated share differs", "have rows of one group only", "lacks treated rows, control rows or outcomes")):
            raise
        return None


def trial(job):
    """For each form whether a verdict is wrong, whether one is right, and how many are; in the cells of large.py also for the tests alone in which no treated
    person buys for much."""
    k, t = job
    seed, (_, name, i) = SEED + 10_000 * k + t, CELLS[k]
    of = test(name, i, seed)
    sides, sign = (of_reduced(of, seed), of.sign[:of.against]) if isinstance(of, SimpleNamespace) else (of_data(*of[:2], seed), of[2])
    if sides is None:
        return {"stopped": 1}
    record = {}
    for form, side in sides.items():
        right = (side != 0) & (side == (0 if sign is None else sign))
        record[form] = np.array([np.any((side != 0) & ~right), right.any(), right.sum()], int)
    if name == "large":
        *_, rate, _, part = large.CELLS[i]
        much = of[0]["y"] > part / (1 - part) * 0.4 * 5 / rate / 10
        if not (much & (of[0]["w"] == 1)).any():
            record |= {f"{form}, no treated person buys for much": np.r_[x, 1] for form, x in record.items()}
    return record


def run(path, cells):
    made, (before, done) = runs.made(), ends.read(path)
    if before not in (None, made):
        sys.exit(f"{path} was begun with {before}; this is {made}")
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in (made, *done.values())))
    left = [(k, part) for k in cells for part in range(PARTS) if f"{k} {part}" not in done]
    runs.log(path, f"{'resume' if done else 'start'}, {len(done)} parts of cells done, {len(left)} left")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for k, part in left:
            total = {}
            for record in pool.imap_unordered(trial, [(k, t) for t in range(part, TRIALS, PARTS)], chunksize=5):
                total |= {key: total.get(key, 0) + x for key, x in record.items()}
            line = {"cell": f"{k} {part}", **dict(zip(("of", "record", "its cell"), CELLS[k])), "trials": TRIALS // PARTS, "stopped": total.pop("stopped", 0)}
            with Path(path).open("a") as f:
                f.write(json.dumps(line | {"wrong, any right, right": {form: x.tolist() for form, x in total.items()}}) + "\n")
    runs.log(path, "end")


def summary(path, out):
    """The lines of D053 for each form."""
    made, lines = ends.read(path)
    key, cells = "wrong, any right, right", []
    for k, cell in enumerate(CELLS):
        parts = [lines[f"{k} {part}"] for part in range(PARTS)]
        added = {form: np.sum([x[key][form] for x in parts if form in x[key]], axis=0).tolist() for form in {form: None for x in parts for form in x[key]}}
        cells.append({"cell": k, **dict(zip(("of", "record", "its cell"), cell)), "trials": TRIALS, "stopped": sum(x["stopped"] for x in parts), key: added})
    counts, bound = [c[key] for c in cells], float(misses.bound(TRIALS))
    part = lambda k, form, of=0: counts[k][form][of] / TRIALS
    worlds, more = {}, {}
    for k, (of, name, i) in enumerate(CELLS):
        if of == "right" and name == "wider":
            worlds.setdefault(wider.CELLS[i][2][0], []).append(k)
        elif name == "twice" and i in (1, 4):  # twice as many people as in the cells of wider.py
            more[k] = twice.CELLS[i][:2]
    result = {}
    for form in FORMS:
        wrong = {k: part(k, form) for k, (of, *cell) in enumerate(CELLS) if of == "wrong" and tuple(cell) not in SPREAD}
        kept = {world: sum(part(k, form, 1) for k in ks) / sum(part(k, "today", 1) for k in ks) for world, ks in worlds.items()}
        single = min((part(k, form, 1) / part(k, "today", 1), k) for ks in worlds.values() for k in ks if part(k, "today", 1) >= 0.05)
        result[form] = {"cells judged": len(wrong), "most wrong": max(wrong.values()), "beyond the line": [k for k, x in wrong.items() if x > bound],
                        "amounts that spread": {str(cell): part(k, form) for k, (of, *cell) in enumerate(CELLS) if tuple(cell) in SPREAD and of == "wrong"},
                        "tests with a right verdict, of today's": kept, "the least in one cell, and which": single,
                        "amounts that spread widely, tests with a right verdict and right verdicts a test": {str(BROAD[i]): [part(k, form, 1), part(k, form, 2)] for k, (_, name, i) in enumerate(CELLS) if name == "broad"},
                        "with twice as many people": {str(cell): part(k, form, 1) for k, cell in more.items()},
                        "holds": max(wrong.values()) <= bound and min(kept.values()) >= 0.8 and min(part(k, form, 1) for k in more) >= 2 / 3}
    runs.write(out, {"made": made, "bound": bound, "result": result, "cells": cells})
    print(json.dumps(result, indent=1))


def alike(job):
    """Whether the table of a test is the same with today's intervals and with "carriers"; None for a test that the command stops."""
    k, t = job
    seed = SEED + 10_000 * (len(CELLS) + k) + t
    data, options, _ = test(*BINARY[k], seed)
    try:
        return table(data, options, seed, "today") == table(data, options, seed, "carriers")
    except ValueError:
        return None


def same(out):
    made = runs.made()
    with multiprocessing.get_context("fork").Pool(4) as pool:
        found = pool.map(alike, [(k, t) for k in range(len(BINARY)) for t in range(SAME)], chunksize=5)
    result = {"made": made, "designs": len(BINARY), "tests": len(found), "stopped": found.count(None), "the same": found.count(True), "another": found.count(False)}
    runs.write(out, result)
    print(result)


def mistaken(job):
    """Whether the package gives a wrong verdict in the table of the shares; None for a test that the command stops."""
    k, t = job
    seed = SEED + 10_000 * k + t
    data, options, sign = test(*CELLS[k][1:], seed)
    package.DRAWS = DRAWS
    try:
        out = compare(data, "w", "y", replicates=REPLICATES, seed=seed, primary="V3", **{key: x for key, x in options.items() if x is not None})
    except ValueError:
        return None
    side = np.array([p["separated"] for p in out["top"]["against"]["pairs"]])
    return bool(np.any((side != 0) & (side != (0 if sign is None else sign))))


def confirm(path, out):
    """The first third of some cells that ran through compare(), beside the counts of "carriers"."""
    made, (_, lines), jobs = runs.made(), ends.read(path), range(0, TRIALS, PARTS)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        found = {k: pool.map(mistaken, [(k, t) for t in jobs], chunksize=5) for k in CONFIRM}
    cells = [{"cell": k, **dict(zip(("of", "record", "its cell"), CELLS[k])), "trials": len(jobs), "stopped": x.count(None), "wrong": x.count(True),
              "wrong with carriers": lines[f"{k} 0"]["wrong, any right, right"]["carriers"][0]} for k, x in found.items()]
    runs.write(out, {"made": made, "another count": [c["cell"] for c in cells if c["wrong"] != c["wrong with carriers"]], "cells": cells})
    print(*cells, sep="\n")


if __name__ == "__main__":
    command, path, *rest = sys.argv[1:]
    if command == "run":
        first, last = map(int, rest[0].split("-")) if rest else (0, len(CELLS) - 1)
        run(path, range(first, last + 1))
    else:
        {"summary": summary, "same": same, "confirm": confirm}[command](path, *rest)
