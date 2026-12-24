"""The check of DECISIONS.md D035 on the note that names a column in which the treated share differs, run after the commit that registers it.

    python simulation/columns.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/columns.py summary TRIALS.jsonl RECORD.json

"even" and "drift" are the files of rows.py, with other seeds: one treated share, where no column may be named, and a column that sets the
share, which alone must be. "small parts": one treated share and a column of 200 parts of about 20 rows, where none may be named either.
"parts of 100": the same with 90 parts of about 100 rows, reported and not judged. The note did not meet its rule and was taken out after
08d9901; D036 checked it once more (drift.py) and took it back in, unchanged.
"""

import json
import sys

import numpy as np
import pandas as pd
import rows
import runs

from uplift_compare import checks

SEED, TRIALS = 170_000_000, 2000
PARTS = {"small parts": (200, 20), "parts of 100": (90, 100)}  # their number and their mean number of rows
CELLS = [*(cell for cell in rows.CELLS if cell[0] in ("even", "drift")), *((kind, "one share", treated) for kind in PARTS for treated in (0.1, 0.9))]


def trial(job):
    i, t = job
    kind, world, treated = CELLS[i]
    rng = np.random.default_rng(SEED + 10_000 * i + t)
    if kind in PARTS:
        parts, size = PARTS[kind]
        d = pd.DataFrame({"w": (rng.random(parts * size) < treated).astype(int), "part": rng.integers(0, parts, parts * size)})
        customer = np.arange(len(d))
    else:
        *_, d, customer = rows.data(world, treated, rng)
    w = d["w"].to_numpy()
    groups = pd.factorize(customer)[0] if world == "parts, customers" else np.arange(len(w))
    said = checks.drifts(d, {"w", "y", "a", "b"}, w, np.full(len(w), w.mean()), groups)
    return {"said": len(said), "right": int([text.split("'")[1] for text in said] == ["part"])}


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, (kind, world, treated) in enumerate(CELLS):
        of = records[TRIALS * i:TRIALS * (i + 1)]
        cells.append({"cell": i, "kind": kind, "world": world, "treated": treated, "trials": len(of), "named": sum(r["said"] > 0 for r in of),
                      "the right column alone": sum(r["right"] for r in of)})
    failed = [c["cell"] for c in cells if (c["kind"] in ("even", "small parts") and c["named"]) or (c["kind"] == "drift" and c["the right column alone"] < c["trials"])]
    runs.write(out, {"made": made, "failed": failed, "cells": cells})
    print(f"failed: {failed}")
    for c in cells:
        print(json.dumps(c))


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
