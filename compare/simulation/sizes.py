"""What the largest estimate earns and loses in tests of 3,000 to 10,000 people that do not say which share to treat (DECISIONS.md D042),
run after the commit that registers it.

    python simulation/sizes.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/sizes.py summary TRIALS.jsonl RECORD.json

The worlds, models, shares and costs are those of treat.py, as in answers.py, and two worlds more, in which the treatment lowers the rate of
visits or purchases by as much as it raises it in the worlds with an effect.
"""

import json
import sys

import answers
import numpy as np
import runs
import treat

from uplift_compare import compare
from uplift_compare.answer import decide

TRIALS, REPLICATES, SEED, OPEN, ROWS = 1000, 200, 190_000_000, 100, (3000, 6000, 10_000)
HARM = {f"{outcome}, harm": (outcome, -1, *treat.WORLDS[f"{outcome}, effect"][2:]) for outcome in ("visit", "revenue")}
treat.WORLDS |= HARM
CELLS = [(rows, name, treated) for rows in ROWS for name in treat.WORLDS for treated in (0.1, 0.5, 0.9)]


def value(name, plan, share):
    """The true gain per person, after the cost, of a plan. Harm turns the sign of the effect and leaves the scores and the cost."""
    if name in HARM:
        return 0.0 if plan == "nobody" else -answers.value(name.replace("harm", "effect"), plan, share) - 2 * share * treat.WORLDS[name][2]
    return answers.value(name, plan, share)


def trial(job):
    """What the words say, and the plan they name: that to treat or, if the test does not say, that of the largest estimate."""
    i, t = job
    rows, name, treated = CELLS[i]
    seed = SEED + 10_000 * i + t
    try:
        out = compare(answers.test(name, treated, seed, rows), "w", "y", {m: m for m in treat.MODELS}, replicates=REPLICATES, seed=seed,
                      primary="V3", top=treat.SHARES, cost=treat.WORLDS[name][2])
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    kind, row = decide(out)
    plan = ["everybody", 1] if kind == "everybody" else [row["a"], row["share"]] if kind == "share" or row["difference"] > 0 else ["nobody", 1]
    return {"says": kind, "plan": plan}


def cell(i, records):
    """Of the tests that do not say, what the largest estimate earns, as a part of the best plan's gain or, where none earns, loses as a
    part of the cost of treating everybody; and of all tests, what the answer earns with it and without it."""
    rows, name, treated = CELLS[i]
    ran, cost = [r for r in records if "stopped" not in r], treat.WORLDS[name][2]
    gain = lambda rs: np.array([value(name, *r["plan"]) for r in rs])
    unsaid = [r for r in ran if r["says"] == "open"]
    every = value(name, "everybody", 1)
    best = max(0.0, every, *(value(name, m, s) for m in treat.MODELS for s in treat.SHARES))
    earned, spent = gain(unsaid), np.array([cost * r["plan"][1] * (r["plan"][0] != "nobody") for r in unsaid])
    mean = lambda x: float(np.mean(x)) if len(unsaid) else None
    return {"cell": i, "rows": rows, "world": name, "treated": treated, "trials": len(records), "stopped": len(records) - len(ran),
            "says": {k: sum(r["says"] == k for r in ran) / len(records) for k in ("share", "everybody", "nobody", "open")},
            "best plan": best, "everybody": every, "cost": cost,
            "where the test does not say": {
                "tests": len(unsaid), "mean gain": mean(earned), "less that of everybody": mean(earned - every),
                "part": mean(earned) / (best or -cost) if len(unsaid) else None,
                "treats nobody": mean(spent == 0), "loses": mean(earned < 0), "loses more than the cost": mean(earned < -spent - 1e-9)},
            "all tests": {"the answer with the largest estimate": float(gain(ran).mean()),
                          "the answer alone": float(gain([r for r in ran if r["says"] in ("share", "everybody")]).sum() / len(ran))}}


def numbers(cells, rows):
    """The numbers of the words for tests of so many people, over the cells with enough tests that do not say; None if one is missing."""
    parts = lambda kind: [c["where the test does not say"]["part"] for c in cells
                          if (c["rows"], c["world"].split(", ")[1]) == (rows, kind) and c["where the test does not say"]["tests"] >= OPEN]
    earned, lost = parts("effect"), parts("no effect")
    return {"earned": [min(earned), max(earned)], "lost": max(lost), "lost by harm": max(parts("harm"), default=None)} if earned and lost else None


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = [cell(i, records[TRIALS * i:TRIALS * (i + 1)]) for i in range(len(CELLS))]
    result = {"made": made, "stopped too often": [c["cell"] for c in cells if c["stopped"] > 0.05 * TRIALS],
              "sizes": {rows: numbers(cells, rows) for rows in ROWS}, "cells": cells}
    runs.write(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=1))


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
