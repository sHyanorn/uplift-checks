"""The check of DECISIONS.md D028 on when the data can carry a verdict, run after the commit that holds it.

    python simulation/misses.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/misses.py summary TRIALS.jsonl RECORD.json

Both need the package at 53d10c1, as D029 replaced the rule; draws.py takes the worlds and the cells from here.

How often a verdict is wrong when a verdict needs a `misses` of at most 2, beside the rule of D025, at least 20 outcomes in the
arm with fewer, and no rule. A row has a feature x, standard normal, and a purchase with probability 0.05 exp(0.8 x - 0.32),
0.05 on average, times 1.5 if it is treated and the treatment has an effect. The outcome is

- the purchase, 0 or 1, or its amount, 20 exp(Z), Z standard normal,
- "capped": the amount, or 100 if it is larger, as one in 19 is,
- "heavy": the amount with 1.5 Z in place of Z,
- "orders": the number of orders of a purchase, geometric with mean 2.5,
- "profit": the amount plus a normal value with SD 0.5 rounded to cents, in every row.

A share `treated` of the rows is treated. "unequal": half of the rows with probability 0.5 and half with 0.95. "by person": 90%
of the persons, each with four rows, one x and one rate of buying, gamma with mean 1 and variance 2 times the probability
above, resampled together. The models are x, which ranks by the propensity to buy, a random score, and in "wide" tables 0.5 x
plus noise. With an effect a treated row costs half of what treating it earns on average, and without one it costs nothing, so
that every true difference is 0. With the effect "halved" the treatment halves the purchases and doubles their amounts, and
every true difference is 0 too. In "cut" tables, the worlds of few.py, a purchase has probability 0.012 exp(x - 0.5), plus 0.006
if treated, and the models are x and a constant.
"""

import json
import multiprocessing
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from uplift_compare import compare
from uplift_compare.metrics import OWN

REPLICATES, SEED, NORMAL = 200, 30_000_000, NormalDist()
RATE, CAP, PERSON = 0.05, 100, 4
CAPPED = 20 * np.exp(0.5) * NORMAL.cdf(np.log(CAP / 20) - 1) + CAP * (1 - NORMAL.cdf(np.log(CAP / 20)))
MEAN = {"purchase": 1.0, "amount": 20 * np.exp(0.5), "profit": 20 * np.exp(0.5), "capped": CAPPED}  # what a purchase is worth on average
PULL = {"x": 0.8, "random": 0.0, "blend": 0.8 * 0.5 / np.sqrt(1.25), "constant": 0.0}  # the mean score of a purchase less that of a row
TABLES = {"shares": (("x", "random"), (0.2, 0.8)), "wide": (("x", "random", "blend"), (0.1, 0.3, 0.5, 0.7, 0.9)),
          "file": (("x", "random"), ()), "cut": (("x", "constant"), (0.9,))}
RULES = {"none": lambda misses, count: True, "count of 20": lambda misses, count: count >= 20,
         "misses of 2": lambda misses, count: misses is not None and misses <= 2}


def rows(treated, table, outcomes):
    """The rows in which so many outcomes of the smaller group are expected in the file, or in a fifth of it."""
    return round(outcomes / (RATE * min(treated, 1 - treated) * (0.2 if table == "shares" else 1)))


def grid(outcomes, effect, shares, sizes, tables=("shares", "file")):
    return [(outcome, effect, treated, table, rows(treated, table, size)) for outcome in outcomes for table in tables
            for treated in shares for size in sizes]


def cells(effect):
    """The cells with a small control group, equal groups or unequal probabilities, without or with an effect."""
    unequal = [("purchase", "shares", 8000), ("purchase", "shares", 24000), ("purchase", "wide", 24000), ("purchase", "file", 4000),
               ("amount", "shares", 24000)]
    return [*grid(("purchase", "amount"), effect, (0.5, 0.8, 0.9), (10, 30)),
            *grid(("purchase", "amount"), effect, (0.95,), (10, 20)),
            *grid(("purchase",), effect, (0.8, 0.9, 0.95), (5,), ("shares",)),
            *(("purchase", effect, treated, "wide", n) for treated, n in ((0.8, 5000), (0.8, 15000), (0.9, 10000), (0.9, 20000), (0.95, 20000))),
            *((outcome, effect, "unequal", table, n) for outcome, table, n in unequal),
            *(("profit", effect, treated, "shares", n) for treated, n in ((0.5, 8000), (0.9, 8000), (0.9, 40000)))]


JUDGED = [
    *cells(False),
    *(("amount", True, 0.5, "cut", n) for n in (2300, 6900, 11500)),
    *grid(("purchase", "amount"), False, (0.05, 0.1, 0.2), (10,), ("shares",)),  # a small treated group
    *grid(("purchase", "amount"), False, (0.05, 0.1, 0.2), (10, 30), ("file",)),
    *((outcome, False, 0.2, "shares", rows(0.2, "shares", 30)) for outcome in ("purchase", "amount")),
    ("purchase", False, "by person", "shares", 10000), ("purchase", False, "by person", "shares", 20000),
    ("amount", False, "by person", "shares", 20000), ("purchase", False, "by person", "file", 6000),
    ("orders", False, 0.9, "shares", 10000), ("orders", False, 0.9, "shares", 20000), ("orders", False, 0.9, "file", 6000),
    ("heavy", False, 0.9, "shares", 20000), ("heavy", False, 0.9, "file", 6000)]
REPORTED = [("amount", "halved", 0.5, "shares", 8000), *grid(("capped",), False, (0.8, 0.9, 0.95), (10, 20)),
            *cells(True), ("profit", True, 0.9, "shares", 120000), *grid(("capped",), True, (0.8, 0.9, 0.95), (10, 20))]
CELLS = JUDGED + REPORTED
TRIALS = [1500] * (len(JUDGED) + 1) + [200 if cell[1] else 500 for cell in REPORTED[1:]]


def data(cell, seed):
    outcome, effect, treated, table, n = cell
    rng = np.random.default_rng(seed)
    persons = np.repeat(np.arange(n // PERSON), PERSON) if treated == "by person" else np.arange(n)
    x = rng.normal(size=persons[-1] + 1)[persons]
    e = np.where(rng.random(n) < 0.5, 0.5, 0.95) if treated == "unequal" else np.full(n, 0.9 if treated == "by person" else treated)
    w = (rng.random(persons[-1] + 1)[persons] < e).astype(int)
    p = 0.012 * np.exp(x - 0.5) + 0.006 * w if table == "cut" else RATE * np.exp(0.8 * x - 0.32)
    if treated == "by person":
        p = p * rng.gamma(0.5, 2, persons[-1] + 1)[persons]
    if effect and table != "cut":
        p = p * np.where(w == 1, 0.5 if effect == "halved" else 1.5, 1)
    y = (rng.random(n) < p).astype(float)
    if outcome == "orders":
        y *= rng.geometric(0.4, n)
    elif outcome != "purchase":
        y *= 20 * np.exp((1.5 if outcome == "heavy" else 1) * rng.normal(size=n))
    if outcome == "capped":
        y = np.minimum(y, CAP)
    if outcome == "profit":
        y += np.round(0.5 * rng.normal(size=n), 2)
    if effect == "halved":
        y = np.where(w == 1, 2 * y, y)
    return pd.DataFrame({"w": w, "y": y, "x": x, "random": rng.normal(size=n), "blend": 0.5 * x + rng.normal(size=n), "constant": 0.0,
                         "e": e if treated == "unequal" else w.mean(), "person": persons})


def sign(cell, a, b, share):
    """The sign of a true difference. A share earns its part of the effect, that of the purchases in it, less its part of the
    cost, which is half of the effect of all rows."""
    if cell[1] in (False, "halved"):
        return 0
    if share is None:
        return 1  # a version of x less that of the random score
    if cell[3] == "cut":
        return 1 if b == "nobody" else -1  # the effect is the same in every row and twice the cost

    def value(side):
        if side in ("nobody", "everybody"):
            return 0.5 * (side == "everybody")
        return 1 - NORMAL.cdf(NORMAL.inv_cdf(1 - share) - PULL[side]) - share / 2

    return int(np.sign(value(a) - value(b)))


def fewer(d, a, b, share):
    """D025's count: the rows with another outcome than their arm's most common one that decide the difference, in the arm with
    fewer."""
    def part(side):
        return float(side == "everybody") if side in ("nobody", "everybody") else np.clip(
            (share * len(d) - d[side].rank(ascending=False, method="min") + 1) / d.groupby(side)[side].transform("size"), 0, 1)

    decides = np.ones(len(d), bool) if share is None else np.asarray(part(a) != part(b))
    counts = []
    for arm in (0, 1):
        y = d["y"][d["w"] == arm]
        values, number = np.unique(y, return_counts=True)
        counts.append(int(np.count_nonzero((y != values[np.argmax(number)]) & decides[d["w"] == arm])))
    return min(counts)


def trial(job):
    """Of each table, its differences whose interval excludes 0, before any verdict is withheld: [table, a, b, share, side of 0,
    whether that is the wrong side, misses, D025's count]; and how many differences are `few`."""
    i, t = job
    cell = CELLS[i]
    outcome, effect, treated, table, _ = cell
    seed, (models, shares) = SEED + 10_000 * i + t, TABLES[table]
    d = data(cell, seed)
    cost = (0.003 if table == "cut" else 0.25 * RATE) * MEAN[outcome] if effect is True else 0
    options = {"primary": "V3", "top": shares, "cost": cost} if shares else {}
    if treated == "by person":
        options["group"] = "person"
    try:
        out = compare(d, "w", "y", {m: m for m in models}, replicates=REPLICATES, seed=seed, propensity="e", **options)
    except ValueError as error:  # the command stops: a half-sample without an outcome or without an arm
        if "lacks" not in str(error) and "has only the value" not in str(error):
            raise
        return {"cell": i, "trial": t, "stopped": True}
    tables = {"against": out["top"]["against"], "models": out["top"]} if shares else {v: out["families"][v] for v in OWN if v in out["families"]}
    if table == "cut":
        del tables["models"]  # one difference, which a tie block of all rows decides
    given = []
    for name, family in tables.items():
        for p in family["pairs"]:
            side = int(p["low"] > 0) - int(p["high"] < 0)
            if side and p["se"] > 0:
                a, b, share = p["a"], p["b"], p.get("share")
                given.append([name, a, b, share, side, side != sign(cell, a, b, share), p["misses"] and round(p["misses"], 3), fewer(d, a, b, share)])
    return {"cell": i, "trial": t, "given": given, "few": sum(p["few"] for f in tables.values() for p in f["pairs"])}


def jobs():
    return [(i, t) for i, trials in enumerate(TRIALS) for t in range(trials)]


def log(path, text):
    with Path(path).with_suffix(".log").open("a") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def run(path):
    """Appends the trials not yet in `path`, in order; a last line left incomplete by a stopped run is run again."""
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    whole = [line for line in lines if line.endswith("\n")]
    if len(whole) < len(lines):
        path.write_text("".join(whole))
    done = {(r["cell"], r["trial"]) for r in map(json.loads, whole)}
    log(path, f"{'resume' if done else 'start'}, {len(done)} trials done, {len(lines) - len(whole)} incomplete")
    with multiprocessing.get_context("fork").Pool(4) as pool, path.open("a") as f:
        for record in pool.imap(trial, [job for job in jobs() if job not in done], chunksize=4):
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
            done.add((record["cell"], record["trial"]))
    log(path, f"end, {len(done)} trials done")


def bound(trials):
    """7%, what a coverage of at least 93% leaves (D005 to D025), plus two standard errors of a share of 7% over the trials."""
    return 0.07 + 2 * np.sqrt(0.07 * 0.93 / trials)


def rates(trials):
    """By table, the share of trials with a wrong verdict in it and the mean number of right ones, under each rule; for shares
    against nobody and everybody, the wrong ones of each side of the table too."""
    out = {}
    for r in trials:
        for name, a, b, share, side, wrong, misses, count in r.get("given", ()):
            for kind in (name, *([b] if name == "against" else ())):
                for rule, passes in RULES.items():
                    if passes(misses, count):
                        cell = out.setdefault(kind, {q: {"wrong": set(), "right": 0} for q in RULES})[rule]
                        cell["wrong"].add(r["trial"]) if wrong else cell.update(right=cell["right"] + 1)
    return {kind: {rule: {"wrong": len(c["wrong"]) / len(trials), "right": c["right"] / len(trials)} for rule, c in by.items()}
            for kind, by in out.items()}


def summary(path, out):
    records = {(r["cell"], r["trial"]): r for r in map(json.loads, Path(path).read_text().splitlines())}
    missing = [job for job in jobs() if job not in records]
    if missing:
        sys.exit(f"{path} lacks {len(missing)} trials, the first {missing[0]}; the summary needs all {len(jobs())}")
    result = []
    for i, (cell, trials) in enumerate(zip(CELLS, TRIALS)):
        of = [records[i, t] for t in range(trials)]
        result.append({**dict(zip(("outcome", "effect", "treated", "table", "rows"), cell)), "judged": i < len(JUDGED), "trials": trials,
                       "stopped": sum("stopped" in r for r in of), "tables": rates(of)})
    over = [(r["outcome"], r["treated"], r["table"], r["rows"], kind) for r in result if r["judged"] for kind in ("against", "models", "V3")
            if kind in r["tables"] and r["tables"][kind]["misses of 2"]["wrong"] > bound(r["trials"])]
    software = {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]}
    Path(out).write_text(json.dumps({"software": software, "replicates": REPLICATES, "bound": bound(TRIALS[0]), "over the bound": over, "cells": result},
                                    separators=(",", ":")).replace('{"outcome"', '\n{"outcome"') + "\n")
    print(f"over the bound of {bound(TRIALS[0]):.3f}: {over or 'none'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
