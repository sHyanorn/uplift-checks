"""The wrong verdicts of an earlier version on the first tests of equal.py (DECISIONS.md D046) or of rise.py (D047), run in an environment that has
it from PyPI.

    pip install uplift-compare==0.4.0 numpy==2.5.5 pandas==3.1.2
    python simulation/older.py simulation/older.json        # adds the version of this environment to the record
    python simulation/older.py simulation/older-rise.json   # the same on the tests of rise.py

Counted is the table of the shares against nobody and everybody, in which every true difference is 0.
"""

import json
import multiprocessing
import sys
import types
from importlib.metadata import version
from pathlib import Path

sys.modules.setdefault("uplift_compare.answer", types.SimpleNamespace(decide=None))  # which equal.py imports and version 0.4.0 lacks

import equal
import treat

from uplift_compare import compare

TRIALS = 200
# of each record its cells: the people, how they buy, the seed and the replicates; that of rise.py is written out, as version 0.3.0 cannot import it
CELLS = {"older": {i: (equal.CELLS[i], (), equal.SEED, equal.REPLICATES) for i in (0, 3, 4, 9)},
         "older-rise": {8: ((6000, "revenue", 0.5), (0.03, 3, 1.5), 250_000_000, 2000)}}


def trial(job):
    """The wrong verdicts of a test, or None where the test of D014 stops the call."""
    name, i, t = job
    people, world, seed, replicates = CELLS[name][i]
    seed += 10_000 * i + t
    data, cost = equal.test(*people, seed, *world)
    try:
        out = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=replicates, seed=seed, primary="V3", top=list(treat.SHARES), cost=cost)
    except ValueError as error:
        if "the treated share differs" not in str(error):
            raise
        return None
    return sum(p["separated"] != 0 for p in out["top"]["against"]["pairs"])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with multiprocessing.get_context("fork").Pool(4) as pool:
        found = {i: pool.map(trial, [(path.stem, i, t) for t in range(TRIALS)]) for i in CELLS[path.stem]}
    cells = [{"cell": i, **dict(zip(("rows", "outcome", "treated"), CELLS[path.stem][i][0])), "trials": TRIALS, "stopped": of.count(None), "wrong": sum(map(bool, of)) / TRIALS}
             for i, of in found.items()]
    record = json.loads(path.read_text()) if path.exists() else {}
    record[version("uplift-compare")] = {"software": {name: version(name) for name in ("numpy", "pandas")} | {"python": sys.version.split()[0]}, "cells": cells}
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))
