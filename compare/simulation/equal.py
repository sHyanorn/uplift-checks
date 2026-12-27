"""How often version 0.5.0 gives a wrong verdict where treating a person earns exactly what it costs (DECISIONS.md D044). It judges nothing.

    python simulation/equal.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/equal.py summary TRIALS.jsonl RECORD.json

The people, the outcomes, the models, the shares and the costs are those of treat.py. The treatment raises each person's rate of visits or
purchases by the cost over what a visit or purchase of theirs is worth on average, so every true difference is 0 and every verdict is wrong.
"""

import collections
import json
import sys

import numpy as np
import pandas as pd
import runs
import treat

from uplift_compare import compare
from uplift_compare.answer import decide

TRIALS, REPLICATES, SEED = 1000, 200, 220_000_000
CELLS = [(rows, outcome, treated) for rows in (3000, 6000, 20_000) for outcome in ("visit", "revenue") for treated in (0.1, 0.5, 0.9)]
TABLES = ("against", "models", "V3")
FROM = (0, 10, 20, 30, 50, 100, 200, 500)  # the visits or purchases in the smaller arm from which on a class of tests begins


def test(rows, outcome, treated, seed):
    _, _, cost, noise = treat.WORLDS[f"{outcome}, effect"]
    x, _, p0, rise, value, mean, u = treat.world(rows, seed, outcome)
    w = (np.random.default_rng([seed, 9]).random(rows) < treated).astype(int)
    return pd.DataFrame({"w": w, "y": value * (u < p0 + cost / mean * w)} | dict(zip(treat.MODELS, treat.scores(seed, x, rise * mean, noise)))), cost


def trial(job):
    """The verdicts of each table with their sides, the people who bought in the smaller arm, and what the words say."""
    i, t = job
    seed = SEED + 10_000 * i + t
    data, cost = test(*CELLS[i], seed)
    try:
        out = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=REPLICATES, seed=seed, primary="V3", top=treat.SHARES, cost=cost)
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    found = dict(zip(TABLES, (out["top"]["against"]["pairs"], out["top"]["pairs"], out["families"]["V3"]["pairs"])))
    smaller = data["w"] == int(data["w"].mean() < 0.5)
    return {"wrong": {name: [[p["a"], p["b"], p.get("share"), p["separated"]] for p in pairs if p["separated"]] for name, pairs in found.items()},
            "bought": int((data["y"][smaller] > 0).sum()), "says": decide(out)[0]}


def rates(records):
    """The trials with a wrong verdict in each table and in any, as parts of `records`, and those whose words name a plan or treat nobody."""
    ran = [r for r in records if "stopped" not in r]
    part = lambda n: n / len(records)
    return {"wrong": {name: part(sum(bool(r["wrong"][name]) for r in ran)) for name in TABLES} | {"any": part(sum(any(r["wrong"].values()) for r in ran))},
            "says": {kind: part(sum(r["says"] == kind for r in ran)) for kind in ("share", "everybody", "nobody", "open")}}


def cell(i, records):
    ran = [r for r in records if "stopped" not in r]
    sides = collections.Counter(("everybody - nobody" if a == "everybody" else f"share - {b}", s, side) for r in ran for a, b, s, side in r["wrong"]["against"])
    return {"cell": i, **dict(zip(("rows", "outcome", "treated"), CELLS[i])), "trials": len(records), "stopped": len(records) - len(ran), **rates(records),
            "bought in the smaller arm": np.percentile([r["bought"] for r in ran], (5, 50, 95)).tolist(),
            "verdicts against nobody and everybody": [[*row, n] for row, n in sides.most_common()]}


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = [cell(i, records[TRIALS * i:TRIALS * (i + 1)]) for i in range(len(CELLS))]
    classes = []
    for outcome in ("visit", "revenue"):
        for low, high in zip(FROM, (*FROM[1:], np.inf)):
            of = [r for r in records if CELLS[r["job"][0]][1] == outcome and low <= r.get("bought", -1) < high]
            classes += [{"outcome": outcome, "bought from": low, "trials": len(of), **rates(of)}] if of else []
    runs.write(out, {"made": made, "classes": classes, "cells": cells})
    for c in cells + classes:
        print(json.dumps({k: v for k, v in c.items() if not k.startswith("verdicts")}))


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
