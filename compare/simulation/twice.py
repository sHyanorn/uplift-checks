"""How many people it takes where the amounts follow a score and the treatment earns twice its cost (DECISIONS.md D051), the kind of test in which the
intervals of D049 give half as many right verdicts as those before. It judges nothing, and runs after the commit that adds it.

    python simulation/twice.py 0.6.0/twice.json

The tests are those of the two cells of wider.py, with as many people and with two and four times as many, on new seeds. As there they run in the
reduced form of ends.py, whose "today" are the intervals of 0.4.0 and 0.5.0 without the rule of three treated people.
"""

import json
import multiprocessing
import sys

import ends
import runs
import wider

SEED, TRIALS = 411_000_000, 500
CELLS = [(rows * times, *cell) for rows, *cell in (cell for kind, judged, cell in wider.CELLS if kind == "spend" and not judged) for times in (1, 2, 4)]


def trial(job):
    i, t = job
    seed = SEED + 10_000 * i + t
    return i, wider.judged(ends.of_spend(CELLS[i], seed), seed, {"new": True})


def main(out):
    made, sums = runs.made(), [{} for _ in CELLS]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for i, record in pool.imap_unordered(trial, [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)], chunksize=5):
            sums[i] = {label: sums[i].get(label, 0) + x for label, x in record.items()}
    part = lambda of: {"right verdicts a test": of[1] / TRIALS, "wrong": of[0] / TRIALS, "any right": of[5] / TRIALS, "everybody against nobody right": of[6] / TRIALS}
    cells = [{"cell": i, "world": cell, "trials": TRIALS} | {label: part(sums[i][label]) for label in ("today", "new")} for i, cell in enumerate(CELLS)]
    runs.write(out, {"made": made, "cells": cells})
    for c in cells:
        print(json.dumps(c))


if __name__ == "__main__":
    main(sys.argv[1])
