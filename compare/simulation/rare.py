"""The two cells of own.py with rare purchases, for the ways to give a cost of each person that the command has (DECISIONS.md D051): their mean as
--cost, and each cost taken off the outcome before. The column of costs, which own.py runs beside, is out of the package since D043.

    python simulation/rare.py run 0.6.0/rare.jsonl   # appends the trials not yet in the file, and logs to rare.log
    python simulation/rare.py summary 0.6.0/rare.jsonl 0.6.0/rare.json
"""

import json
import sys

import misses
import own
import runs

from uplift_compare import compare

CELLS = [i for i, cell in enumerate(own.CELLS) if cell[0] == "rare"]
own.compare = lambda *args, cost, **options: compare(*args, cost=0.003 if cost == "cost" else cost, **options)  # the mean in place of the column


def jobs():
    return [(i, t) for i in CELLS for t in range(own.TRIALS)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = [own.cell(i, [r for r in records if r["job"][0] == i]) for i in CELLS]
    for c in cells:
        del c["wrong"]  # that of the column, here once more that of the number
    bound = misses.bound(own.TRIALS)
    result = {"made": made, "bound": bound, "beyond it": [c["cell"] for c in cells if c["wrong with a number"]["against"] > bound], "cells": cells}
    runs.write(out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    runs.run(sys.argv[2], own.trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
