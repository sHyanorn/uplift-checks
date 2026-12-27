"""The check of DECISIONS.md D043 on `--cost` with a column of what each treated person cost, run after the commit that registers it.

    python simulation/own.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/own.py summary TRIALS.jsonl RECORD.json

The cost of a control person is left empty. Three kinds of tests:

- "scored": 6,000 people of the worlds of treat.py, whose first two models score what treating a person earns if the treatment works. Its
  cost is a part of that, so it goes with the scores. "even": the treatment works and costs each person all that it earns there, so every
  true difference is 0. "half": it works and costs half of that. "lost": it does nothing and costs as much as in "half".
- "coupon": a treated person buys with the probability min(1, 0.1 exp(x - 0.5)), a control person with two thirds of it, and x is one of the
  two scores. Every treated buyer uses a coupon, whose cost is lognormal with a log-SD of 1 and takes a third of a purchase on average, all
  that the treatment earns. Every true difference is 0. The outcome is the purchase, or an amount, 20 exp(Z).
- "rare": each person gains 0.006 purchases and costs 0.0015 to 0.0045, so everybody earns more than the top 90%, below whose cut 1 or 3
  purchases are expected. Beside, the same files run with the mean cost, 0.003, as a number, and with each cost taken off the outcome before.
"""

import itertools
import json
import sys

import answers
import misses
import numpy as np
import pandas as pd
import runs
import treat

from uplift_compare import compare

TRIALS, REPLICATES, SEED, WORSE = 1000, 200, 200_000_000, 0.01
KINDS = {"even": (True, 1.0), "half": (True, 0.5), "lost": (False, 0.5)}  # whether the treatment works, and the cost as a part of the gain if so
CELLS = [*(("scored", outcome, kind, 6000, treated) for outcome in ("visit", "revenue") for kind in KINDS for treated in (0.1, 0.5, 0.9)),
         *(("coupon", outcome, "even", rows, treated) for outcome in ("purchase", "amount") for rows in (2300, 6000) for treated in (0.1, 0.5, 0.9)),
         *(("rare", "purchase", "half", rows, 0.5) for rows in (2300, 6900))]


def test(cell, seed):
    """The data of a test, its models and its top shares."""
    name, outcome, kind, rows, treated = cell
    if name == "scored":
        works, part = KINDS[kind]
        _, _, _, rise, _, mean, _ = treat.world(rows, seed, outcome)
        d = answers.test(f"{outcome}, {'effect' if works else 'no effect'}", treated, seed, rows)
        return d.assign(cost=np.where(d["w"] == 1, part * rise * mean, np.nan)), treat.MODELS, treat.SHARES
    rng = np.random.default_rng(seed)
    x, w = rng.normal(size=rows), (rng.random(rows) < treated).astype(int)
    if name == "rare":
        y, cost, shares = rng.random(rows) < 0.012 * np.exp(x - 0.5) + 0.006 * w, 0.003 * rng.uniform(0.5, 1.5, rows), (0.9,)
    else:
        worth = 20 * np.exp(0.5) if outcome == "amount" else 1
        y = (rng.random(rows) < np.minimum(1, 0.1 * np.exp(x - 0.5)) * np.where(w == 1, 1, 2 / 3)) * (20 * np.exp(rng.normal(size=rows)) if outcome == "amount" else 1)
        cost, shares = (y > 0) * worth / 3 * np.exp(rng.normal(size=rows) - 0.5), (0.1, 0.5, 0.9)
    return pd.DataFrame({"w": w, "y": y.astype(float), "x": x, "z": rng.normal(size=rows), "cost": np.where(w == 1, cost, np.nan)}), ("x", "z"), shares


def value(cell, plan, share):
    """The true gain per person, after each person's cost, of treating a model's top share, everybody or nobody."""
    name, outcome, kind, *_ = cell
    if plan == "nobody" or kind == "even":
        return 0.0
    if name == "rare":
        return 0.003 * share
    (works, part), world = KINDS[kind], f"{outcome}, effect"
    return (works - part) * (answers.value(world, plan, share) + treat.WORLDS[world][2] * share)


def signs(cell):
    """The signs of the true differences, by table, in the order of its rows."""
    name, outcome, kind, *_ = cell
    models, shares = (treat.MODELS, treat.SHARES) if name == "scored" else (("x", "z"), (0.9,) if name == "rare" else (0.1, 0.5, 0.9))
    of = lambda a, b, s: value(cell, a, s) - value(cell, b, 1 if b == "everybody" else s)
    area = answers.areas(f"{outcome}, effect") if name == "scored" else dict.fromkeys(models, 0.0)
    pairs = list(itertools.combinations(models, 2))
    return {"against": np.sign([*(of(m, b, s) for m in models for b in ("nobody", "everybody") for s in shares), of("everybody", "nobody", 1)]),
            "models": np.sign([of(a, b, s) for s in shares for a, b in pairs]),
            "V3": np.sign([(KINDS[kind][0] - KINDS[kind][1]) * (area[a] - area[b]) for a, b in pairs])}


def wrong(out, cell):
    """The tables with a wrong verdict."""
    found = {"against": out["top"]["against"]["pairs"], "models": out["top"]["pairs"], "V3": out["families"]["V3"]["pairs"]}
    return [name for name, sign in signs(cell).items() if any(p["separated"] not in (0, true) for p, true in zip(found[name], sign, strict=True))]


def trial(job):
    i, t = job
    seed = SEED + 10_000 * i + t
    data, models, shares = test(CELLS[i], seed)
    run = lambda data, cost: compare(data, "w", "y", {m: m for m in models}, replicates=REPLICATES, seed=seed, primary="V3", top=shares, cost=cost)
    try:
        out = run(data, "cost")
    except ValueError as error:
        # the test of D014, which stops 0.5% of the trials by chance, or a half-sample without a purchase, which stops a number too
        if not any(text in str(error) for text in ("the treated share differs", "lacks treated rows, control rows or outcomes of 1")):
            raise
        return {"stopped": 1}
    return {"wrong": wrong(out, CELLS[i]), "gains": treat.short(p["difference"] for p in out["top"]["against"]["pairs"] if p["b"] == "nobody"),
            "few": sum(p["few"] for p in out["top"]["against"]["pairs"])} | ({
                "wrong with a number": wrong(run(data, 0.003), CELLS[i]),
                "wrong with the cost in the outcome": wrong(run(data.assign(y=data["y"] - data["cost"].fillna(0)), 0), CELLS[i])} if CELLS[i][0] == "rare" else {})


def cell(i, records):
    """The shares of the trials with a wrong verdict, by table, and how far the mean gain of each plan lies from the true one, in the standard
    errors of that mean."""
    ran = [r for r in records if "stopped" not in r]
    share = lambda key: {table: sum(table in r[key] for r in ran) / len(records) for table in ("against", "models", "V3")}
    _, models, shares = test(CELLS[i], 0)
    gains, true = np.array([r["gains"] for r in ran]), np.array([*(value(CELLS[i], m, s) for m in models for s in shares), value(CELLS[i], "everybody", 1)])
    away = (gains.mean(axis=0) - true) / (gains.std(axis=0, ddof=1) / np.sqrt(len(ran)))
    return {"cell": i, **dict(zip(("test", "outcome", "kind", "rows", "treated"), CELLS[i])), "trials": len(records), "stopped": len(records) - len(ran),
            **{key: share(key) for key in ("wrong", "wrong with a number", "wrong with the cost in the outcome") if key in ran[0]},
            "with a row that is few": sum(r["few"] > 0 for r in ran) / len(records), "true gains": true.tolist(), "mean gains": gains.mean(axis=0).tolist(),
            "furthest from the true gain, in standard errors": float(np.abs(away).max())}


def limit(c, table):
    """The largest share of trials with a wrong verdict in a table that a cell may have. Where the mean cost as a number runs beside, the table of
    the shares has that of the number and WORSE, and the others too if it is larger."""
    if "wrong with a number" not in c:
        return misses.bound(TRIALS)
    beside = c["wrong with a number"][table] + WORSE
    return beside if table == "against" else max(beside, misses.bound(TRIALS))


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = [cell(i, records[TRIALS * i:TRIALS * (i + 1)]) for i in range(len(CELLS))]
    result = {"made": made, "bound": misses.bound(TRIALS), "beyond it": [(c["cell"], table) for c in cells for table, x in c["wrong"].items() if x > limit(c, table)],
              "stopped too often": [c["cell"] for c in cells if c["stopped"] > 0.05 * TRIALS],
              "away from the true gain": [c["cell"] for c in cells if c["furthest from the true gain, in standard errors"] > 4], "cells": cells}
    runs.write(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=1))


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
