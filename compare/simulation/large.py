"""How often the table of the shares is wrong where many people buy for little and few for much, and the treatment earns just what it costs, so that every
true difference is 0 (DECISIONS.md D052). It judges nothing, and runs with the package of its checkout.

    python simulation/large.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/large.py summary TRIALS.jsonl RECORD.json

40% of the people buy for 5 on average, treated or not. Beside this some buy for much: a control person with a probability of `rate` on average, which rises
with the feature behind the first score, and a treated one with `rate` (`times` - 1) more, the same for everybody. These purchases are on average so large
that they make up `part` of what the control people spend.
"""

import sys

import numpy as np
import pandas as pd
import runs

from uplift_compare import compare

TRIALS, REPLICATES, SEED, SHARES = 1000, 200, 412_000_000, (0.1, 0.3, 0.5, 0.7, 0.9)
# people, part treated, rate, times, part
CELLS = [*((10_000, 0.5, rate, 2, 0.6) for rate in (0.0005, 0.001, 0.002, 0.005, 0.01)), *((10_000, 0.5, 0.005, times, 0.6) for times in (1.5, 3)),
         *((10_000, 0.5, 0.005, 2, part) for part in (0.3, 0.9)), *((10_000, 0.2, rate, 2, 0.6) for rate in (0.0025, 0.005, 0.0125))]
KINDS = {"a share more than everybody": ("everybody", 1), "a share less than nobody": ("nobody", -1),
         "a share more than nobody": ("nobody", 1), "a share less than everybody": ("everybody", -1)}
FROM = (0, 10, 20, 30, 50, 100)  # the people with the largest outcomes who bring half of the total, or the treated ones among them, from which on a class of tests begins


def test(people, treated, rate, times, part, seed, often=0.4):
    """The data, and the cost of a treated person. `often`: the part of the people who buy for little."""
    rng = np.random.default_rng(seed)
    amounts = lambda mean, spread: mean * np.exp(rng.normal(0, spread, people) - spread**2 / 2)
    x, much = rng.normal(size=(people, 2)), part / (1 - part) * often * 5 / rate
    w = (rng.random(people) < treated).astype(int)
    scores = x + 0.5 * rng.normal(size=(people, 2))
    little = rng.random(people) < often
    large = rng.random(people) < np.minimum(rate * np.exp(0.7 * x[:, 0] - 0.245), 0.9) + rate * (times - 1) * w
    y = little * amounts(5, 0.8) + large * amounts(much, 0.5)
    return pd.DataFrame({"w": w, "y": y, "A": scores[:, 0], "B": scores[:, 1]}), rate * (times - 1) * much


def trial(job):
    """The verdicts of the table with their sides, and of the people with the largest outcomes who together bring half of the total how many there are and how
    many are treated."""
    i, t = job
    seed = SEED + 10_000 * i + t
    data, cost = test(*CELLS[i], seed)
    try:
        top = compare(data, "w", "y", {"A": "A", "B": "B"}, replicates=REPLICATES, seed=seed, primary="V3", top=SHARES, cost=cost)["top"]
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    data = data.sort_values("y", ascending=False)
    half = data["w"][data["y"].cumsum() - data["y"] < data["y"].sum() / 2]
    return {"half": [len(half), int(half.sum())],
            "wrong": [[p["a"], p["b"], p["share"], p["separated"]] for p in top["against"]["pairs"] if p["separated"]]}


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    ran, cells, classes = [r for r in records if "stopped" not in r], [], {}
    for i, world in enumerate(CELLS):
        of = [r for r in ran if r["job"][0] == i]
        part = lambda fits: sum(any(map(fits, r["wrong"])) for r in of) / TRIALS  # noqa: B023
        cells.append({"cell": i, **dict(zip(("people", "treated", "rate", "times", "part"), world)), "trials": TRIALS, "stopped": TRIALS - len(of),
                      "treated people who buy for much": round(float(np.prod(world[:4])), 1), "people who bring half, and treated ones": np.median([r["half"] for r in of], axis=0).tolist(),
                      "wrong": part(bool), "wrong, by verdict": {kind: part(lambda v: v[0] != "everybody" and (v[1], v[3]) == of_kind) for kind, of_kind in KINDS.items()},  # noqa: B023
                      "wrong, everybody and nobody": part(lambda v: v[0] == "everybody"),
                      "the answer names a share or everybody": part(lambda v: (v[1], v[3]) == ("nobody", 1))})  # as decide() in answer.py does
    for k, who in enumerate(("people who bring half, from", "treated ones, from")):
        classes[who] = {low: [len(of := [bool(r["wrong"]) for r in ran if low <= r["half"][k] < high]), sum(of) / max(1, len(of))]
                        for low, high in zip(FROM, (*FROM[1:], np.inf))}
    runs.write(out, {"made": made, "tests, and the part of them that is wrong, by": classes, "cells": cells})
    for c in (classes, *cells):
        print(c)


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
