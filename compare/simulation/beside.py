"""Where the cells of own.py that lie beyond their line come from (DECISIONS.md D043). It judges nothing.

    python simulation/beside.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/beside.py summary TRIALS.jsonl RECORD.json

The tests of those cells again, with the column of costs and with no cost at all: how often an interval of a table leaves out the true
difference. With the column every true difference is 0, so there this is a wrong verdict.
"""

import json
import sys

import answers
import numpy as np
import own
import runs
import treat

from uplift_compare import compare

CELLS = [0, 9, 10, 20]
X = np.random.default_rng(210_000_000).normal(size=4_000_000)
EARNED = np.sort(np.minimum(1, 0.1 * np.exp(X - 0.5)))[::-1] / 3  # by a coupon, before its cost, from the highest x on


def before(cell, plan, share):
    """What treating a plan's people earns per person, before the cost."""
    if plan == "nobody":
        return 0.0
    if cell[0] == "scored":
        world = f"{cell[1]}, effect"
        return answers.value(world, plan, share) + treat.WORLDS[world][2] * share
    return float(EARNED[:round(share * len(EARNED))].sum() / len(EARNED) if plan == "x" else share * EARNED.mean())


def missed(pairs, value):
    """The rows whose interval leaves out the true difference, with the side of the interval on which this lies."""
    true = [value(p["a"], p["share"]) - value(p["b"], 1 if p["b"] == "everybody" else p["share"]) for p in pairs]
    return [[p["a"], p["b"], p["share"], 1 if p["low"] > x else -1] for p, x in zip(pairs, true) if not p["few"] and not p["low"] <= x <= p["high"]]


def trial(job):
    i, t = job
    cell, seed, found = own.CELLS[i], own.SEED + 10_000 * i + t, {}
    data, models, shares = own.test(cell, seed)
    for way, cost, value in (("costs", "cost", lambda plan, share: 0.0), ("no cost", 0, lambda plan, share: before(cell, plan, share))):
        try:
            top = compare(data, "w", "y", {m: m for m in models}, replicates=own.REPLICATES, seed=seed, primary="V3", top=shares, cost=cost)["top"]
        except ValueError as error:
            if "the treated share differs" not in str(error):
                raise
            return {"stopped": 1}
        found[way] = {"against": missed(top["against"]["pairs"], value), "models": missed(top["pairs"], value)}
    return found


def jobs():
    return [(i, t) for i in CELLS for t in range(own.TRIALS)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i in CELLS:
        ran = [r for r in records if r["job"][0] == i and "stopped" not in r]
        cells.append({"cell": i, **dict(zip(("test", "outcome", "kind", "rows", "treated"), own.CELLS[i])), "trials": own.TRIALS, "stopped": own.TRIALS - len(ran),
                      **{way: {table: sum(bool(r[way][table]) for r in ran) / own.TRIALS for table in ("against", "models")} for way in ("costs", "no cost")}})
    runs.write(out, {"made": made, "cells": cells})
    print(json.dumps(cells, indent=1))


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
