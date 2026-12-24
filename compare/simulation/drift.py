"""The check of DECISIONS.md D036, the third on the note that names a column in which the treated share differs, run after the commit that
registers it: the files of columns.py with new seeds, and the threshold of D034.

    python simulation/drift.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/drift.py summary TRIALS.jsonl RECORD.json
"""

import json
import sys

import columns
import runs

SEED = columns.SEED = 180_000_000  # columns.trial() draws its files from it
RIGHT = 0.99  # the part of the files of each kind in which a column sets the share where it alone must be named


def failed(cell):
    """Whether a judged cell misses the rule. That of 90 parts of about 100 rows is reported and not judged."""
    if cell["kind"] == "drift":
        return cell["the right column alone"] < RIGHT * cell["trials"]
    return cell["kind"] in ("even", "small parts") and cell["named"] > 0


def summary(path, out):
    made, records = runs.summarised(path, columns.jobs())
    cells = []
    for i, (kind, world, treated) in enumerate(columns.CELLS):
        of = [r for r in records if r["job"][0] == i]
        cells.append({"cell": i, "kind": kind, "world": world, "treated": treated, "trials": len(of), "named": sum(r["said"] > 0 for r in of),
                      "the right column alone": sum(r["right"] for r in of)})
    result = {"made": made, "failed": [c["cell"] for c in cells if failed(c)], "cells": cells}
    runs.write(out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    runs.run(sys.argv[2], columns.trial, columns.jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
