"""How far the estimate of the share that the answer names lies above its true gain, over the trials of DECISIONS.md D031 (D037).

    python simulation/named.py ANSWERS.jsonl RECORD.json

ANSWERS.jsonl is the record of answers.py, which holds the plan that each trial named and the critical values of its table, and not the
estimate. That needs no half-samples, so each trial's data are drawn again from its seed and the estimate and its standard error computed, the
latter by the package, as that of the intervals of D050 is more than the variance of the two means.
Two simple corrections stand beside it: the estimate times 1 - (standard error / estimate)^2, and the middle between it and the lower end.
"""

import json
import multiprocessing
import sys

import answers
import numpy as np
import runs
import treat

from uplift_compare import draws


def named(record):
    """The cell of a trial that says to treat a share, the share's estimate against nobody per person, its true gain, and whether the
    interval holds this, and the two corrected estimates."""
    (i, t), (m, share), (low, high) = record["job"], record["plan"], record["c"]
    name, treated = answers.CELLS[i]
    data = answers.test(name, treated, answers.SEED + 10_000 * i + t)
    part, w, y, none, cost = draws.Placed(data[m].to_numpy()).part(share), data["w"].to_numpy(), data["y"].to_numpy(float), np.zeros(len(data)), treat.WORLDS[name][2]
    estimate = np.subtract(*((part * y)[w == arm].mean() for arm in (1, 0))) - cost * share
    (se,), *_ = draws.draw(lambda rows: part[None, rows], 1, y, y, none, w, np.full(len(w), w.mean()), np.arange(len(w)), 1, 0, cost)
    true = answers.value(name, m, share)
    return i, estimate, true, estimate - low * se <= true <= estimate + high * se, estimate * (1 - (se / estimate)**2), estimate - low * se / 2


def main(path, out):
    made, records = runs.summarised(path, answers.jobs())
    with multiprocessing.get_context("fork").Pool(4) as pool:
        found = pool.map(named, [r for r in records if r.get("says") == "share"], chunksize=50)
    cells = []
    for i, (name, treated) in enumerate(answers.CELLS):
        of = np.array([x[1:] for x in found if x[0] == i], dtype=float)
        if len(of) >= answers.OPEN:
            estimate, true, held, shrunk, middle = of.mean(axis=0).tolist()
            cells.append({"cell": i, "world": name, "treated": treated, "tests that name a share": len(of), "mean estimate": estimate,
                          "mean true gain": true, "estimate over true gain": estimate / true, "intervals that hold the true gain": held,
                          "shrunk over true gain": shrunk / true, "middle over true gain": middle / true})
    runs.write(out, {"made": made, "cells": cells})
    print(json.dumps(cells, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
