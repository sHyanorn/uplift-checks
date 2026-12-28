"""The check of DECISIONS.md D032 on --detect, run after the commit that registers it.

    python simulation/detect.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/detect.py summary TRIALS.jsonl RECORD.json

A trial draws a first test of 20,000 people from a world of treat.py and asks how many people the next test needs to find a row's true
difference. It then draws a test of that many people and looks whether the row has the right verdict. The option did not meet its rule and
was taken out, so the size is computed here from MDD_sim, as the option did.
"""

import json
import math
import sys

import answers
import numpy as np
import runs
import treat

from uplift_compare import compare

REPLICATES, SEED, BAND = 200, 140_000_000, (0.75, 0.85)
# world, treated share, a, b and share; V3 if there is no share
CELLS = [("visit, effect", 0.5, "m0", "m1", None), ("visit, effect", 0.5, "m0", "m2", None), ("visit, effect", 0.5, "m0", "nobody", 0.5),
         ("visit, effect", 0.5, "m0", "everybody", 0.5), ("visit, effect", 0.5, "everybody", "nobody", 1.0),
         ("visit, effect", 0.9, "m0", "m1", None), ("visit, effect", 0.9, "m0", "nobody", 0.3), ("visit, effect", 0.9, "everybody", "nobody", 1.0),
         ("visit, effect", 0.1, "m0", "m2", None), ("visit, effect", 0.1, "m0", "nobody", 0.3),
         ("revenue, effect", 0.5, "m0", "nobody", 0.3), ("revenue, effect", 0.9, "m0", "nobody", 0.3)]
TRIALS = [300] * (len(CELLS) - 1) + [100]  # the last needs tests of about 600,000 people


def true(cell):
    """The true difference of a row: of V3 the treated share times that of the areas."""
    name, treated, a, b, share = cell
    if share is not None:
        return answers.value(name, a, share) - answers.value(name, b, share)
    return treated * (answers.areas(name)[a] - answers.areas(name)[b])


def row(cell, seed, rows):
    """The row of a cell in the output of a test of so many people. Each has the treated share as its propensity, which gives the values of
    a test without one and skips the test of D014, as in treat.py."""
    name, treated, a, b, share = cell
    data = answers.test(name, treated, seed, rows)
    shares = {} if share is None else {"top": treat.SHARES, "cost": treat.WORLDS[name][2]}
    out = compare(data.assign(e=data["w"].mean()), "w", "y", {m: m for m in treat.MODELS}, replicates=REPLICATES, seed=seed, primary="V3",
                  propensity="e", **shares)
    pairs = out["families"]["V3"]["pairs"] if share is None else out["top"]["against"]["pairs"]
    return next(p for p in pairs if (p["a"], p["b"], p.get("share")) == (a, b, share))


def trial(job):
    i, t = job
    seed = SEED + 10_000 * i + 2 * t
    size = math.ceil(treat.ROWS * (row(CELLS[i], seed, treat.ROWS)["MDD_sim"] / true(CELLS[i])) ** 2)
    return {"size": size, "verdict": row(CELLS[i], seed + 1, size)["separated"]}


def jobs():
    return [(i, t) for i, trials in enumerate(TRIALS) for t in range(trials)]


def within(found, trials):
    """Whether the share of the tests that find the difference lies in the band, give or take two standard errors of a share of 80%."""
    room = 2 * np.sqrt(0.8 * 0.2 / trials)
    return bool(BAND[0] - room <= found <= BAND[1] + room)


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, cell in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == i]
        found = float(np.mean([r["verdict"] == np.sign(true(cell)) for r in of]))
        cells.append({"cell": i, "row": cell, "true difference": true(cell), "trials": len(of), "found": found, "within": within(found, len(of)),
                       "wrong": float(np.mean([r["verdict"] == -np.sign(true(cell)) for r in of])),
                      "size": {f"{q}th percentile": float(np.percentile([r["size"] for r in of], q)) for q in (10, 50, 90)}})
    result = {"made": made, "band": BAND, "outside it": [c["cell"] for c in cells if not c["within"]],
              "mean found": float(np.mean([c["found"] for c in cells])), "cells": cells}
    runs.write(out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    for cell in CELLS:
        true(cell)  # once, before the processes start
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
