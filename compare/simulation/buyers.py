"""The wrong verdicts of equal.py by the treated people who bought (DECISIONS.md D044), and a rule on them on new tests (D045), and in the
command (D046).

    python simulation/buyers.py count simulation/equal.jsonl RECORD.json    # draws the tests of equal.py again from their seeds
    python simulation/buyers.py run simulation/buyers.jsonl                 # equal.py on new seeds, with the package of version 0.5.0
    python simulation/buyers.py count simulation/buyers.jsonl RECORD.json
    python simulation/buyers.py run simulation/rule.jsonl                   # again on new seeds, with the rule in the package
    python simulation/buyers.py count simulation/rule.jsonl RECORD.json

A verdict of the table of the shares rests on the people whom its two sides treat differently: the share itself against nobody, the people left
out against everybody. Counted are the treated ones among them who visited or bought, and the wrong verdicts with at least so many of them.
"""

import json
import multiprocessing
import sys
from pathlib import Path

import equal
import misses
import numpy as np
import runs

from uplift_compare import draws

SEEDS = {"equal": equal.SEED, "buyers": 230_000_000, "rule": 240_000_000}
LEAST = (0, 1, 2, 3, 5, 10)
RULE = 3  # D045
FROM = (0, 10, 20, 30, 50, 75, 100, 200, 500)  # the treated people who bought, in the whole test, from which on a class begins


def bought(data, a, b, share):
    """The treated people who bought among those whom the two sides of a row treat differently, wholly or in part."""
    part = np.ones(len(data)) if a == "everybody" else draws.Placed(data[a].to_numpy()).part(share)
    apart = 1 - part if b == "everybody" else part
    return int(((data["w"] == 1) & (data["y"] > 0) & (apart > 0)).sum())


def look(record):
    """The treated people who bought in a trial's test, and in it the largest number behind a wrong verdict, or None without one."""
    i, t = record["job"]
    data, _ = equal.test(*equal.CELLS[i], equal.SEED + 10_000 * i + t)
    return i, int(((data["w"] == 1) & (data["y"] > 0)).sum()), max((bought(data, *row[:3]) for row in record["wrong"]["against"]), default=None)


def wrong(found, trials, least=0):
    """The share of the trials with a wrong verdict behind which at least so many treated people bought."""
    return sum(most is not None and most >= least for _, _, most in found) / trials


def count(path, out):
    equal.SEED = SEEDS[Path(path).stem]
    made, records = runs.summarised(path, equal.jobs())
    with multiprocessing.get_context("fork").Pool(4) as pool:
        found = pool.map(look, [r for r in records if "stopped" not in r], chunksize=50)
    cells, classes = [], []
    for i, names in enumerate(equal.CELLS):
        of = [x for x in found if x[0] == i]
        cells.append({"cell": i, **dict(zip(("rows", "outcome", "treated"), names)), "treated who bought": float(np.median([n for _, n, _ in of])),
                      "wrong with at least": {least: wrong(of, equal.TRIALS, least) for least in LEAST}})
    for low, high in zip(FROM, (*FROM[1:], np.inf)):
        of = [x for x in found if low <= x[1] < high]
        classes.append({"treated who bought from": low, "trials": len(of), "wrong": wrong(of, len(of))})
    bound = misses.bound(equal.TRIALS)
    runs.write(out, {"made": made, "bound": bound, "beyond it with the rule": [c["cell"] for c in cells if c["wrong with at least"][RULE] > bound],
                     "classes": classes, "cells": cells})
    for c in cells + classes:
        print(json.dumps(c))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        equal.SEED = SEEDS[Path(sys.argv[2]).stem]  # equal.trial() draws its tests from it
        runs.run(sys.argv[2], equal.trial, equal.jobs())
    else:
        count(*sys.argv[2:])
