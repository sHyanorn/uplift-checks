"""The check of DECISIONS.md D030 and D031 on the row everybody - nobody and on the answer in words, run after the commit that registers it.

    python simulation/answers.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/answers.py summary TRIALS.jsonl RECORD.json

The worlds, models, shares, costs and true values are those of treat.py: 20,000 people, a visit or a revenue as the outcome, three models at
five shares, with an effect or with none, where treating anyone costs more than it earns. Here 10%, 50% or 90% of the people are treated.
"""

import itertools
import json
import sys
from functools import lru_cache

import misses
import numpy as np
import pandas as pd
import runs
import treat

from uplift_compare import compare, draws
from uplift_compare.answer import decide

TRIALS, REPLICATES, SEED, OPEN = 1000, 200, 130_000_000, 100
CELLS = [(name, treated) for name in treat.WORLDS for treated in (0.1, 0.5, 0.9)]
RECORD = json.loads((runs.HERE / "treat.json").read_text())["worlds"]


def test(name, treated, seed, rows=treat.ROWS):
    """The data of a test of a world of treat.py."""
    outcome, works, _, noise = treat.WORLDS[name]
    x, _, p0, rise, value, mean, u = treat.world(rows, seed, outcome)
    w = (np.random.default_rng([seed, 9]).random(rows) < treated).astype(int)
    return pd.DataFrame({"w": w, "y": value * (u < p0 + works * rise * w)} | dict(zip(treat.MODELS, treat.scores(seed, x, rise * mean, noise))))


def value(name, plan, share):
    """The true gain per person, after the cost, of treating a model's top share, everybody or nobody."""
    true = RECORD[name]["true values"]
    return 0.0 if plan == "nobody" else true["m0"][-1] if plan == "everybody" else true[plan][treat.SHARES.index(share)]


@lru_cache
def areas(name, sets=10, n=1_000_000):
    """The true V3 of each model for a treated share of 1, the mean over the shares of its gain less that of a random order, as the mean of
    the ten sets of people that gave treat.json its true values."""
    outcome, works, _, noise = treat.WORLDS[name]
    if not works:
        return dict.fromkeys(treat.MODELS, 0.0)
    values = []
    for seed in range(first := 100_000 * (list(treat.WORLDS).index(name) + 3) + 50_000, first + sets):
        x, _, _, rise, _, mean, _ = treat.world(n, seed, outcome)
        gained = [np.cumsum((rise * mean)[np.argsort(-score)]) / n for score in treat.scores(seed, x, rise * mean, noise)]
        values.append([np.mean(g) - g[-1] / 2 for g in gained])
    return dict(zip(treat.MODELS, np.mean(values, axis=0).tolist()))


def trial(job):
    """The verdicts of the shares and of V3; the critical values of the shares' table and what they were without its last row, everybody -
    nobody; and what the words say with the plan they name: that to treat or, if the test does not say, that of the largest estimate."""
    i, t = job
    name, treated = CELLS[i]
    kept, critical = [], draws.critical
    draws.critical = lambda x, live: kept.append((x, live)) or critical(x, live)
    try:
        out = compare(test(name, treated, SEED + 10_000 * i + t), "w", "y", {m: m for m in treat.MODELS}, replicates=REPLICATES,
                      seed=SEED + 10_000 * i + t, primary="V3", top=treat.SHARES, cost=treat.WORLDS[name][2])
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    finally:
        draws.critical = critical
    x, live = kept[-1]
    rows = out["top"]["against"]["pairs"]
    without = critical(x[:, :-1], live[:-1])[0]
    before = [int(p["difference"] > without[0] * p["se"]) - int(p["difference"] < -without[1] * p["se"]) for p in rows[:-1]]
    kind, row = decide(out)
    largest = max((p for p in rows if p["b"] == "nobody"), key=lambda p: p["difference"])
    plan = lambda p: [p["a"], p["share"]] if p["difference"] > 0 else ["nobody", 1]
    return {"c": [round(c, 4) for c in out["top"]["against"]["c"]], "without": [round(c, 4) for c in without],
            "shares": [p["separated"] for p in rows], "before": before, "V3": [p["separated"] for p in out["families"]["V3"]["pairs"]], "says": kind,
            "plan": ["everybody", 1] if kind == "everybody" else plan(row) if kind != "nobody" else ["nobody", 1], "largest": plan(largest)}


def cell(i, records):
    name, treated = CELLS[i]
    ran = [r for r in records if "stopped" not in r]
    labels = [(m, b, s) for m in treat.MODELS for b in ("nobody", "everybody") for s in treat.SHARES] + [("everybody", "nobody", 1)]
    signs = np.sign([value(name, a, s) - value(name, b, s) for a, b, s in labels])
    order = np.sign([areas(name)[a] - areas(name)[b] for a, b in itertools.combinations(treat.MODELS, 2)])
    shares, before, models = (np.array([r[key] for r in ran]) for key in ("shares", "before", "V3"))
    wrong = lambda verdicts, true: float(((verdicts != 0) & (verdicts != true)).any(axis=1).sum() / len(records))
    of = lambda key, rs: float(np.mean([value(name, *r[key]) for r in rs]))
    says = {k: [r for r in ran if r["says"] == k] for k in ("share", "everybody", "nobody", "open")}
    acted = says["share"] + says["everybody"]
    best = max(value(name, a, s) for a, b, s in labels if b == "nobody")
    # a plan that earns nothing or less, "nobody" where a plan earns something, or a share beside which everybody would earn more
    false = sum(value(name, *r["plan"]) <= 0 for r in acted) + len(says["nobody"]) * (best > 0)
    unit = best if best > 0 else -treat.WORLDS[name][2]  # the part of the best plan's gain, or of the cost of treating everybody that is lost
    return {"cell": i, "world": name, "treated": treated, "trials": len(records), "stopped": len(records) - len(ran),
            "wrong verdict, shares": wrong(shares, signs), "wrong verdict, V3": wrong(models, order), "wrong advice": false / len(records),
            "c with the row over c without": float(np.mean([np.divide(r["c"], r["without"]) for r in ran])),
            "right verdicts with the row over those without": float((shares[:, :-1] == signs[:-1])[shares[:, :-1] != 0].sum()
                                                                    / max(1, (before == signs[:-1])[before != 0].sum())),
            "true verdict on everybody": float((shares[:, -1] == signs[-1]).mean()),
            "says": {k: len(rs) / len(records) for k, rs in says.items()}, "best plan": best, "cost": treat.WORLDS[name][2],
            "by the rule": sum(value(name, *r["plan"]) for r in acted) / len(ran) / unit, "by the largest estimate": of("largest", ran) / unit,
            "by the largest estimate where the test does not say": of("plan", says["open"]) / unit if says["open"] else None}


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = [cell(i, records[TRIALS * i:TRIALS * (i + 1)]) for i in range(len(CELLS))]
    bound = misses.bound(TRIALS)
    judged = ("wrong verdict, shares", "wrong verdict, V3", "wrong advice")
    enough = [c for c in cells if c["says"]["open"] * TRIALS >= OPEN]
    unsaid = {works: [c["by the largest estimate where the test does not say"] for c in enough if (c["best plan"] > 0) == works] for works in (True, False)}
    result = {"made": made, "bound": bound, "beyond it": [(c["cell"], k) for c in cells for k in judged if c[k] > bound],
              "stopped too often": [c["cell"] for c in cells if c["stopped"] > 0.05 * TRIALS],
              "earned": [min(unsaid[True]), max(unsaid[True])], "lost": max(unsaid[False]), "cells": cells}
    runs.write(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=1))


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
