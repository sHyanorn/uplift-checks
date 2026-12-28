"""The check of DECISIONS.md D033 and D034 on what the command says of a file's rows, run after the commit that registers it.

    python simulation/rows.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/rows.py summary TRIALS.jsonl RECORD.json

"one by one": every row is treated on its own, and nothing may be said of customers or copies. "as a whole": every customer is, and the
call must stop. "a part of the rows": 2% of the rows are second rows of a customer, which is a note. "even": the treated share is the same
in every part, and no column may be named. "drift": it differs, and its column must be. "harm": how often a table has a wrong verdict when
customers are not named, as with version 0.4.0 and a propensity, and when they are. The cells "even" and "drift" need the package at
236f657, as their note did not meet its rule and was taken out.
"""

import json
import sys

import misses
import numpy as np
import pandas as pd
import runs

from uplift_compare import checks, compare

SEED, REPLICATES = 150_000_000, 200
CELLS = [*(("one by one", world, treated) for world in ("scores without ties", "scores of few values", "several rows a customer") for treated in (0.05, 0.5, 0.95)),
         ("one by one", "pairs with one treated", 0.5), ("one by one", "weeks from 20% to 80%", 0.5),
         *(("as a whole", world, treated) for world in ("1 to 9 rows", "a third with several", "some scores change") for treated in (0.1, 0.5, 0.9)),
         ("a part of the rows", "2%", 0.5), ("even", "parts", 0.5), ("even", "parts", 0.1), ("even", "parts, customers", 0.5),
         *(("drift", world, treated) for world in ("4 weeks, 20 points", "30 countries, 40 points") for treated in (0.3, 0.5)),
         *(("harm", world, 0.5) for world in ("not named", "named"))]
TRIALS = {"harm": 1000}
OF = [TRIALS.get(cell[0], 2000) for cell in CELLS]


def data(world, treated, rng):
    """w, the scores a and b, and the other columns, among them the customer."""
    n = int(rng.integers(3000, 20_000))
    customer = np.arange(n)
    if world in ("several rows a customer", "1 to 9 rows", "some scores change", "parts, customers"):
        customer = np.repeat(customer, np.minimum(rng.geometric(0.4, n), 9))[:n]
    elif world == "a third with several":
        customer = np.repeat(customer, np.where(rng.random(n) < 1 / 3, 2, 1))[:n]
    elif world == "pairs with one treated":
        customer = customer // 2
    elif world == "2%":
        customer = np.r_[customer, rng.choice(n, n // 100, replace=False)]
    n = len(customer)
    a, b = rng.normal(size=(2, n))[:, customer]
    week = rng.integers(0, 4, n)
    e = np.full(n, treated)
    if world == "scores of few values":
        a, b = (np.searchsorted(np.sort(rng.normal(size=rng.integers(2, 60))), x).astype(float) for x in (a, b))
    if world == "some scores change":
        a = np.where(rng.random(n) < 0.3, rng.normal(size=n), a)
    if world == "weeks from 20% to 80%":
        a, b, e = np.round(a, 1), np.sign(b), 0.2 * (week + 1)
    columns = {"week": week, "day": rng.integers(0, 90, n), "country": rng.choice(list("abcdefghij"), n, p=np.r_[0.4, 0.2, np.full(8, 0.05)])}
    if "points" in world:
        parts, points = (4, 0.2) if "weeks" in world else (30, 0.4)
        shift = rng.permutation(np.linspace(-points / 2, points / 2, parts))
        columns["part"] = rng.integers(0, parts, n)
        e = treated + shift[columns["part"]]
    by_customer = world in ("1 to 9 rows", "a third with several", "some scores change", "2%", "parts, customers")
    w = (rng.random(n)[customer] if by_customer else rng.random(n)) < e
    if world == "pairs with one treated":
        w = (np.arange(n) % 2 == 0) ^ (rng.random(n) < 0.5)[customer]
    if world == "parts, customers":
        columns["week"], columns["country"] = columns["week"][customer], columns["country"][customer]
    return w.astype(int), a, b, pd.DataFrame({"w": w.astype(int), "y": (rng.random(n) < 0.1).astype(int), "a": a, "b": b, **columns}), customer


def trial(job):
    i, t = job
    kind, world, treated = CELLS[i]
    seed = SEED + 10_000 * i + t
    if kind == "harm":  # the persons of misses.py, each with four rows, 90% treated and no effect; `named` or with a label for each row
        d = misses.data(("purchase", False, "by person", "shares", 10_000), SEED + t)
        try:
            out = compare(d.assign(row=np.arange(len(d))), "w", "y", {"x": "x", "random": "random"}, replicates=REPLICATES, seed=t, primary="V3",
                          top=(0.2, 0.8), propensity="e", group="person" if world == "named" else "row")
        except ValueError as error:
            if "further apart than chance" not in str(error):  # D040, which came after D033
                raise
            return {"said": 0, "stop": 1, "against": 0}
        wrong = [any(p["separated"] for p in f["pairs"]) for f in (out["top"]["against"], out["top"], out["families"]["V3"])]
        return {"said": int(any(wrong)), "stop": 0, "against": int(wrong[0])}
    w, a, b, d, customer = data(world, treated, np.random.default_rng(seed))
    e = np.full(len(w), w.mean())
    if kind in ("even", "drift"):
        groups = pd.factorize(customer)[0] if world == "parts, customers" else np.arange(len(w))
        said = checks.drifts(d, {"w", "y", "a", "b"}, w, e, groups)
        return {"said": len(said), "right": int([text.split("'")[1] for text in said] == ["part"])}
    text, stop = checks.repeated(d, [a, b], w, e)
    return {"said": int(text is not None), "stop": int(stop)}


def jobs():
    return [(i, t) for i, trials in enumerate(OF) for t in range(trials)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, cell in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == i]
        cells.append({"cell": i, "kind": cell[0], "world": cell[1], "treated": cell[2], "trials": len(of),
                      **{key: float(np.mean([r[key] > 0 for r in of])) for key in ("said", "stop", "right", "against") if key in of[0]}})
    # judged: nothing said in any trial where there is nothing, and the right thing in 99% where there is
    failed = [c["cell"] for c in cells if (c["kind"] in ("one by one", "even") and c["said"] > 0) or (c["kind"] == "as a whole" and c["stop"] < 0.99)
              or (c["kind"] == "a part of the rows" and (c["stop"] > 0 or c["said"] < 0.99)) or (c["kind"] == "drift" and c["right"] < 0.99)]
    runs.write(out, {"made": made, "failed": failed, "cells": cells})
    print(f"failed: {failed}")
    for c in cells:
        print(json.dumps(c))


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
