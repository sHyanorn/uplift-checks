"""The check of DECISIONS.md D057 on the line that names the columns of two values between which the treated share differs, run after the commit
that registers it.

    python simulation/flags.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/flags.py summary TRIALS.jsonl RECORD.json

"even" and "sets the share", judged: files with a column of two values for each rate in RATES, the part of the rows that has a 1, one that is yes
in 30% of the rows and empty in the others, and a week, a day and a country. In the first the treated share is one and the same, and no column
may be named. In the second it is 20 points higher where the column `flag` has a 1 or, in the cells BLANK, a yes and no empty cell, and that column
alone must be. "few rows": the same where a 1 is so rare that the arithmetic cannot always see it.

"mail", not judged: how often the line comes in files that hold what the mail changed. A tenth of the people visit without it and `times` as many
with it, and 6% of the visitors buy.

"verdicts", not judged: how often a verdict is wrong in tests like the one that led to the line. x is standard normal, earlier spending grows with
it, and `vip` marks the 30% with the highest. Of these 65% are treated, of the others 45%. The mail does nothing: a purchase has the probability
5% x exp(0.4 x - 0.08), and an amount is 20 exp(Z) for each. One model is random. The other "follows" x, as x plus noise of three times its
spread, or is random too ("apart"). Counted are the tests with a wrong verdict in the table of the shares against nobody and everybody, and in that,
in the one of the two models or in V3.
- Without the line a reader takes the first output or, where the command stops, that with a probability of 0.5 in every row.
- With it the reader names `vip` as the strata if the line or the message names it, and else does the same as without.
"""

import json
import re
import sys

import numpy as np
import pandas as pd
import runs

from uplift_compare import checks, compare

SEED, REPLICATES, RIGHT = 460_000_000, 200, 0.99  # RIGHT: the part of the files of each kind in which `flag` alone must be named
RATES, SMALL, LARGE = (0.005, 0.05, 0.3, 0.5), (3000, 20_000), (20_000, 100_000)  # the rates of a 1, and the least and the most rows
BLANK = "30% yes, others empty"
CELLS = [*(("even", "each row", rows, treated) for rows, shares in ((SMALL, (0.1, 0.5, 0.9)), (LARGE, (0.1, 0.5))) for treated in shares),
         ("even", "customers", SMALL, 0.5),
         *(("sets the share", rate, rows, treated) for rate, rows in ((0.05, LARGE), (0.3, SMALL), (0.5, SMALL), (BLANK, SMALL)) for treated in (0.3, 0.5)),
         ("few rows", 0.05, SMALL, 0.5), ("few rows", 0.005, LARGE, 0.5),
         *(("mail", times, rows, treated) for treated in (0.1, 0.5) for rows in (5000, 20_000, 60_000) for times in (1, 1.25, 1.5, 1.75)),
         *(("verdicts", scores, outcome, 20_000) for scores in ("follows", "apart") for outcome in ("purchase", "amount"))]
OF = [{"mail": 500, "verdicts": 200}.get(cell[0], 2000) for cell in CELLS]


def named(d, w, groups):
    """The columns that the command would name, those of two values first."""
    given = ({"w", "y"}, w, np.full(len(w), w.mean()), groups)
    return [*checks.uneven(d, *given, checks.TWO), *checks.uneven(d, *given, checks.VALUES)]


def flags(cell, rng):
    """The columns that the names of a cell say, the treatments and the customer of each row."""
    kind, what, rows, treated = cell
    n = int(rng.integers(*rows))
    customer = np.repeat(np.arange(n), np.minimum(rng.geometric(0.4, n), 9))[:n] if what == "customers" else np.arange(n)
    d = {f"rate {rate}": (rng.random(n) < rate).astype(int) for rate in RATES}
    d["yes or empty"] = np.where(rng.random(n) < 0.3, "yes", None)
    d |= {"week": rng.integers(0, 4, n), "day": rng.integers(0, 90, n), "country": rng.choice(list("abcdefghij"), n, p=np.r_[0.4, 0.2, np.full(8, 0.05)])}
    e = np.full(n, treated)
    if kind != "even":
        rate = 0.3 if what == BLANK else what
        one = rng.random(n) < rate
        d["flag"] = np.where(one, "yes", None) if what == BLANK else one.astype(int)
        e = treated + 0.2 * (one - rate)
    return pd.DataFrame({name: x[customer] for name, x in d.items()}), (rng.random(n)[customer] < e[customer]).astype(int), customer


def mail(cell, rng):
    _, times, n, treated = cell
    w = (rng.random(n) < treated).astype(int)
    visit = rng.random(n) < 0.1 * np.where(w, times, 1)
    return pd.DataFrame({"visit": visit.astype(int), "conversion": (visit & (rng.random(n) < 0.06)).astype(int)}), w


def shop(cell, rng):
    """The test of a cell of "verdicts", in which the treatment has no effect."""
    _, scores, outcome, n = cell
    x, random, other = rng.normal(size=(3, n))
    vip = (x > np.quantile(x, 0.7)).astype(int)
    y = (rng.random(n) < 0.05 * np.exp(0.4 * x - 0.08)) * (20 * np.exp(rng.normal(size=n)) if outcome == "amount" else 1.0)
    return pd.DataFrame({"w": (rng.random(n) < np.where(vip, 0.65, 0.45)).astype(int), "y": y, "a": x + 3 * other if scores == "follows" else other, "b": random, "vip": vip})


def attempt(d, seed, **options):
    """The tables with a wrong verdict, or None where the command stops, and the columns that the line or the message names."""
    try:
        out = compare(d, "w", "y", {"a": "a", "b": "b"}, replicates=REPLICATES, seed=seed, primary="V3", top=(0.2, 0.8), **options)
    except ValueError as error:
        return None, re.findall(r"values of column '(\w+)'", str(error))
    tables = {"against": out["top"]["against"], "models": out["top"], "V3": out["families"]["V3"]}
    return [name for name, f in tables.items() if any(p["separated"] for p in f["pairs"])], [*out.get("columns of two values", {})]


def trial(job):
    i, t = job
    cell, seed = CELLS[i], SEED + 10_000 * i + t
    rng = np.random.default_rng(seed)
    if cell[0] == "mail":
        d, w = mail(cell, rng)
        return {"named": named(d, w, np.arange(len(w)))}
    if cell[0] != "verdicts":
        d, w, customer = flags(cell, rng)
        return {"named": named(d, w, customer)}
    d = shop(cell, rng)
    first, seen = attempt(d, seed)
    without = attempt(d.assign(e=0.5), seed, propensity="e")[0] if first is None else first
    return {"stopped": first is None, "named": seen, "without": without, "with": attempt(d, seed, strata="vip")[0] if "vip" in seen else without}


def failed(cell):
    """Whether a judged cell misses the rule."""
    if cell["kind"] == "sets the share":
        return cell["named alone"] < RIGHT * cell["trials"]
    return cell["kind"] == "even" and cell["any named"] > 0


def jobs():
    return [(i, t) for i, trials in enumerate(OF) for t in range(trials)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, (kind, what, rows, treated) in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == i]
        count = lambda which, of=of: sum(map(which, of))
        cell = {"cell": i, "kind": kind, "what": what, "rows": rows, "treated": treated, "trials": len(of), "any named": count(lambda r: bool(r["named"]))}
        if kind == "mail":
            cell |= {column: count(lambda r, column=column: column in r["named"]) for column in ("visit", "conversion")}
        elif kind == "verdicts":
            cell = {k: v for k, v in cell.items() if k not in ("rows", "treated")} | {"outcome": rows, "stopped": count(lambda r: r["stopped"])}
            for way in ("without", "with"):
                cell[f"{way} the line"] = {"no answer": count(lambda r, way=way: r[way] is None), "wrong against nobody or everybody": count(
                    lambda r, way=way: "against" in (r[way] or [])), "wrong in some table": count(lambda r, way=way: bool(r[way]))}
        elif kind != "even":
            cell["named alone"] = count(lambda r: r["named"] == ["flag"])
        cells.append(cell)
    result = {"made": made, "failed": [c["cell"] for c in cells if failed(c)], "cells": cells}
    runs.write(out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
