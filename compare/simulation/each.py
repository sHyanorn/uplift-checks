"""How often the table of the shares is wrong where the treatment makes people spend more each and nobody buy more often, and earns just what it costs, so
that every true difference is 0 (DECISIONS.md D054). It judges nothing, and runs with the package of its checkout.

    python simulation/each.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/each.py summary TRIALS.jsonl RECORD.json

3% of the people buy, treated or not. A treated person's purchase is `times` as large.
"""

import sys

import large
import numpy as np
import pandas as pd
import runs

from uplift_compare import compare

TRIALS, SEED, RATE, SPREAD = 1000, 432_000_000, 0.03, 0.9
CELLS = [(people, treated, times) for people in (6000, 20_000) for treated in (0.5, 0.2) for times in (1.5, 2)]


def test(people, treated, times, seed):
    """The data, and the cost of a treated person."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(people, 2))
    w = (rng.random(people) < treated).astype(int)
    scores = x + 0.5 * rng.normal(size=(people, 2))
    buys = rng.random(people) < RATE
    y = buys * 40 * np.exp(rng.normal(0, SPREAD, people) - SPREAD**2 / 2) * np.where(w == 1, times, 1)
    return pd.DataFrame({"w": w, "y": y, "A": scores[:, 0], "B": scores[:, 1]}), RATE * 40 * (times - 1)


def trial(job):
    """The verdicts of the table with their sides, and what a user can see: how many of the largest outcomes bring half of the total, and how many
    times as often the treated people buy as the others and as much a buyer among them spends."""
    i, t = job
    seed = SEED + 10_000 * i + t
    data, cost = test(*CELLS[i], seed)
    try:
        top = compare(data, "w", "y", {"A": "A", "B": "B"}, replicates=large.REPLICATES, seed=seed, primary="V3", top=large.SHARES, cost=cost)["top"]
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    y = np.sort(data["y"])[::-1]
    often, much = ((of := data[data["w"] == 1])["y"].gt(0).mean() / (other := data[data["w"] == 0])["y"].gt(0).mean(),
                   of.loc[of["y"] > 0, "y"].mean() / other.loc[other["y"] > 0, "y"].mean())
    return {"half": int((np.cumsum(y) - y < y.sum() / 2).sum()), "often": round(often, 3), "much": round(much, 3),
            "wrong": [[p["a"], p["b"], p["share"], p["separated"]] for p in top["against"]["pairs"] if p["separated"]]}


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, world in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == i and "stopped" not in r]
        part = lambda fits: sum(any(map(fits, r["wrong"])) for r in of) / TRIALS  # noqa: B023
        cells.append({"cell": i, **dict(zip(("people", "treated", "times"), world)), "trials": TRIALS, "stopped": TRIALS - len(of), "wrong": part(bool),
                      "wrong, by verdict": {kind: part(lambda v: v[0] != "everybody" and (v[1], v[3]) == of_kind) for kind, of_kind in large.KINDS.items()},  # noqa: B023
                      "the answer names a share or everybody": part(lambda v: (v[1], v[3]) == ("nobody", 1)),  # as decide() in answer.py does
                      "medians: people who bring half, times as often, times as much": np.median([[r["half"], r["often"], r["much"]] for r in of], axis=0).tolist()})
    runs.write(out, {"made": made, "cells": cells})
    print(*cells, sep="\n")


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
