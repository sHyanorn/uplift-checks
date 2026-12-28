"""The tests of earlier checks that the rule of three treated people reaches (DECISIONS.md D046): those with a row of the table of the shares that
some outcome decides, and that of fewer than 3 treated people, or customers where they are named. In every other test it changes nothing.

    python simulation/reach.py RECORD.json

The tests are drawn again from their seeds: those of draws.py and strata.py, the ones of rows.py on customers, and the second ones of detect.py.
"""

import json
import multiprocessing
import sys

import answers
import detect
import draws
import misses
import numpy as np
import rows
import runs
import strata

from uplift_compare.draws import Placed

TREATED = 3  # the rule
HARM = [i for i, cell in enumerate(rows.CELLS) if cell[0] == "harm"]
SIZES = {job: r["size"] for job, r in runs.read(runs.HERE / "detect.jsonl")[1].items()}


def fewest(data, models, shares, group=None):
    """The fewest treated groups that decide a row of the table, of the rows that some outcome decides."""
    y, w = data["y"].to_numpy(), data["w"].to_numpy() == 1
    outcome, groups = y != np.where(w, np.median(y[w]), np.median(y[~w])), data[group].to_numpy() if group else np.arange(len(y))
    parts = [Placed(data[m].to_numpy()).part(share) for m in models for share in shares]
    apart = [np.full(len(y), True), *(part > 0 for part in parts), *(part < 1 for part in parts)]
    return min(len(np.unique(groups[a & outcome & w])) for a in apart if (a & outcome).any())


def look(job):
    """Whether the rule reaches trial t of cell i of a check."""
    check, i, t = job
    if check == "draws":
        data, options, _ = draws.setting(i, t)
        return job, "top" in options and fewest(data, options["models"].values(), options["top"], options.get("group")) < TREATED
    if check == "strata":
        cell = strata.CELLS[i][1:]
        data, *_ = strata.data(*cell, strata.SEED + 10_000 * [c[1:] for c in strata.CELLS].index(cell) + t)
        return job, fewest(data, ("x", "z"), (0.2, 0.8), "customer" if cell[1] == "weeks, customers" else None) < TREATED
    if check == "rows":
        data = misses.data(("purchase", False, "by person", "shares", 10_000), rows.SEED + t)
        return job, fewest(data, ("x", "random"), (0.2, 0.8), "person" if rows.CELLS[i][1] == "named" else None) < TREATED
    name, treated, *_, share = detect.CELLS[i]
    return job, share is not None and fewest(answers.test(name, treated, detect.SEED + 10_000 * i + 2 * t + 1, SIZES[i, t]), ("m0",), (share,)) < TREATED


def jobs():
    return [*(("draws", i, t) for i, cell in enumerate(draws.CELLS) for t in range(cell[1])), *(("strata", *job) for job in strata.jobs()),
            *(("rows", i, t) for i in HARM for t in range(rows.TRIALS["harm"])), *(("detect", *job) for job in detect.jobs())]


def main(out):
    reached = {}
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for (check, i, _), few in pool.imap(look, jobs(), chunksize=20):
            cells = reached.setdefault(check, {})
            cells[i] = cells.get(i, 0) + few
    result = {check: {"cells": len(cells), "reached": {i: n for i, n in cells.items() if n}} for check, cells in reached.items()}
    runs.write(out, {"made": runs.made()} | result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
