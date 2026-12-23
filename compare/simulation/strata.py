"""The check of DECISIONS.md D034 on --strata, run after the commit that registers it.

    python simulation/strata.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/strata.py summary TRIALS.jsonl RECORD.json

A test in parts, each with a treated share and a rate of buying of its own. x is standard normal, and a purchase has the probability
rate x exp(0.8 x - 0.32), times 1.5 if the person is treated and the treatment has an effect; an amount is 20 exp(Z) for each purchase.
With an effect a treated person costs half of what treating earns on average, and without one nothing, so that every true difference is 0.
The models are x, which ranks by the propensity to buy, and a random score, at the shares 0.2 and 0.8.

- "weeks": four of 3,000 people, treated 20%, 40%, 60% and 80%, with the rates 4%, 5%, 6% and 7%.
- "countries": 15 of 100 to 3,000 people, with treated shares between 10% and 90% and rates between 2% and 10%, drawn for each test.
- "days": 60 of 100 people, with treated shares that rise from 20% to 80% and rates from 4% to 7%.
- "weeks, customers": the weeks with four rows for each customer, who is treated once, in the week of the first.
"""

import json
import sys

import misses
import numpy as np
import pandas as pd
import runs

from uplift_compare import compare

SEED, REPLICATES, MEAN = 160_000_000, 200, {"purchase": 1.0, "amount": 20 * np.exp(0.5)}
WAYS = ("strata", "nothing", "true probability")
# judged: the strata without an effect. Beside them, on the same tests, the same without the option, and with an effect the true probability
CELLS = [*(("strata", False, parts, outcome) for parts in ("weeks", "countries", "days") for outcome in MEAN), ("strata", False, "weeks, customers", "purchase"),
         *(("nothing", False, parts, outcome) for parts in ("weeks", "countries") for outcome in MEAN),
         *((way, True, parts, outcome) for parts in ("weeks", "countries") for outcome in MEAN for way in ("strata", "true probability"))]
OF = [1500 if cell[:2] == ("strata", False) else 300 for cell in CELLS]


def data(effect, parts, outcome, seed):
    rng = np.random.default_rng(seed)
    each = 1
    if parts.startswith("weeks"):
        size, share, rate = np.full(4, 3000), np.array([0.2, 0.4, 0.6, 0.8]), np.array([0.04, 0.05, 0.06, 0.07])
        each = 4 if "customers" in parts else 1
    elif parts == "countries":
        size, share, rate = np.round(np.exp(rng.uniform(np.log(100), np.log(3000), 15))).astype(int), rng.uniform(0.1, 0.9, 15), rng.uniform(0.02, 0.1, 15)
    else:
        size, share, rate = np.full(60, 100), np.linspace(0.2, 0.8, 60), np.linspace(0.04, 0.07, 60)
    customers = np.repeat(np.arange(len(size)), size // each)
    customer = np.repeat(np.arange(len(customers)), each)
    part = customers[customer]
    x, w = rng.normal(size=len(customers))[customer], (rng.random(len(customers)) < share[customers])[customer]
    p = rate[part] * np.exp(0.8 * x - 0.32) * np.where(w & effect, 1.5, 1)
    if each > 1:
        p = p * rng.gamma(0.5, 2, len(customers))[customer]
    y = (rng.random(len(x)) < p) * (20 * np.exp(rng.normal(size=len(x))) if outcome == "amount" else 1.0)
    return pd.DataFrame({"w": w.astype(int), "y": y, "x": x, "z": rng.normal(size=len(x)), "part": part, "e": share[part], "customer": customer}), rate, size


def trial(job):
    i, t = job
    way, effect, parts, outcome = CELLS[i]
    seed = SEED + 10_000 * [cell[1:] for cell in CELLS].index(CELLS[i][1:]) + t  # the same tests for each way
    d, rate, size = data(effect, parts, outcome, seed)
    mean_rate = float((rate * size).sum() / size.sum())
    cost = 0.25 * mean_rate * MEAN[outcome] if effect else 0
    options = {"strata": {"strata": "part"}, "true probability": {"propensity": "e"}, "nothing": {}}[way]
    if parts == "weeks, customers":
        options["group"] = "customer"
    columns = ["w", "y", "x", "z", *(c for c in ("part", "e", "customer") if c in options.values())]
    try:
        out = compare(d[columns], "w", "y", {"x": "x", "z": "z"}, replicates=REPLICATES, seed=seed, primary="V3", top=(0.2, 0.8), cost=cost, **options)
    except ValueError as error:
        if "the treated share differs" in str(error) or "have rows of one group only" in str(error):
            return {"stopped": 1}
        raise
    # with an effect the signs are those of misses.py, whose purchase depends on x in the same way
    sign = lambda p: misses.sign((outcome, effect, 0.5, "shares", 0), *({"z": "random"}.get(m, m) for m in (p["a"], p["b"])), p.get("share"))
    tables = {"against": out["top"]["against"]["pairs"], "models": out["top"]["pairs"], "V3": out["families"]["V3"]["pairs"]}
    return {"wrong": [name for name, pairs in tables.items() if any(p["separated"] not in (0, sign(p)) for p in pairs)],
            "right": sum(p["separated"] != 0 and p["separated"] == sign(p) for pairs in tables.values() for p in pairs)}


def jobs():
    return [(i, t) for i, trials in enumerate(OF) for t in range(trials)]


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for i, cell in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == i]
        ran = [r for r in of if "stopped" not in r]
        cells.append({"cell": i, **dict(zip(("way", "effect", "parts", "outcome"), cell)), "trials": len(of), "stopped": len(of) - len(ran),
                      "wrong": {name: sum(name in r["wrong"] for r in ran) / len(of) for name in ("against", "models", "V3")},
                      "any wrong": sum(bool(r["wrong"]) for r in ran) / len(of), "right": sum(r["right"] for r in ran) / len(of)})
    judged = [c for c in cells if (c["way"], c["effect"]) == ("strata", False)]
    result = {"made": made, "bound": misses.bound(1500), "beyond it": [(c["cell"], name) for c in judged for name, x in c["wrong"].items() if x > misses.bound(1500)],
              "stopped too often": [c["cell"] for c in judged if c["stopped"] > 0.05 * c["trials"]], "cells": cells}
    runs.write(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}))
    for c in cells:
        print(json.dumps(c))


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
