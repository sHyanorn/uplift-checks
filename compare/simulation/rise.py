"""How often a verdict is wrong where the treatment makes many more people buy and earns exactly what it costs (DECISIONS.md D047). It judges
nothing.

    python simulation/rise.py run rise.jsonl       # appends the trials not yet in the file, and logs to rise.log
    python simulation/rise.py run rise-few.jsonl   # the cell that was added during the run
    python simulation/rise.py summary RECORD.json rise.jsonl rise-few.jsonl

The people, the models and the shares are those of equal.py, and the outcome is a revenue. A cell sets how many people buy without treatment, how
many times as many with it, and the spread of the amounts. The replicates are the default of the command, and compare() runs without the rule of
D046, which is then put on its rows as in right.py, so each trial has both. Every true difference is 0, so every verdict is wrong.
"""

import collections
import json
import sys
from pathlib import Path

import equal
import numpy as np
import runs
import treat
from buyers import bought

from uplift_compare import compare, draws
from uplift_compare.answer import decide

TRIALS, SEED, LEAST = 1000, 250_000_000, 3
# people, the part treated, the part of the control people who buy, times as many treated ones, the SD of the logarithm of the amounts
CELLS = [(21_000, 0.5, 0.0057, 1.25 / 0.57, 0.9), (6000, 0.5, 0.03, 2, 1.1), (20_000, 0.5, 0.03, 1.5, 1.1),
         *((rows, treated, 0.03, times, spread) for times, treated in ((2, 0.5), (3, 0.5), (2, 0.1), (1.5, 0.5), (1.2, 0.5))
           for rows in (6000, 20_000) for spread in (0.9, 1.5)), (20_000, 0.1, 0.0057, 1.25 / 0.57, 0.9)]
FILES = {"rise": range(23), "rise-few": range(23, 24)}  # the cells of each file


def trial(job):
    """The wrong verdicts of each table, those against nobody and everybody with the treated people who bought and decide them, all treated people who
    bought, and what the words say without the rule and with it."""
    i, t = job
    rows, treated, *world = CELLS[i]
    seed = SEED + 10_000 * i + t
    data, cost = equal.test(rows, "revenue", treated, seed, *world)
    draws.TREATED = 0
    try:
        out = compare(data, "w", "y", {m: m for m in treat.MODELS}, seed=seed, primary="V3", top=treat.SHARES, cost=cost)
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    pairs = out["top"]["against"]["pairs"]
    record = {"against": [[p["a"], p["b"], p["share"], p["separated"], bought(data, p["a"], p["b"], p["share"])] for p in pairs if p["separated"]],
              **{name: sum(p["separated"] != 0 for p in family["pairs"]) for name, family in (("models", out["top"]), ("V3", out["families"]["V3"]))},
              "bought": bought(data, "everybody", "nobody", 1), "says": [decide(out)[0]]}
    for p in pairs:
        if p["separated"] and bought(data, p["a"], p["b"], p["share"]) < LEAST:
            p |= {"few": True, "separated": 0, "low": None, "high": None}
    return record | {"says": record["says"] + [decide(out)[0]]}


def interval(k, n):
    """Wilson's 95% interval of a share."""
    p, z = k / n, 1.96
    middle, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [(middle - half) / (1 + z**2 / n), (middle + half) / (1 + z**2 / n)]


def cell(i, records):
    ran, n = [r for r in records if "stopped" not in r], len(records)
    left = [[v for v in r["against"] if v[4] >= LEAST] for r in ran]
    wrong = [sum(bool(r["against"]) for r in ran), sum(map(bool, left))]
    kind = lambda v: ("everybody" if v[0] == "everybody" else "a share", *v[1:4])
    verdicts = collections.Counter(key for r in ran for key in {kind(v) for v in r["against"]})
    said = collections.Counter(key for of in left for key in {(kind(v)[0], *v[1:4:2]) for v in of})
    deciding = [v[4] for r in ran for v in r["against"]]
    return {"cell": i, **dict(zip(("rows", "treated", "bought without treatment", "times", "spread"), CELLS[i])), "trials": n, "stopped": n - len(ran),
            "treated who bought": np.percentile([r["bought"] for r in ran], (5, 50, 95)).tolist(),
            "wrong without the rule and with it": [k / n for k in wrong], "95% interval": [interval(k, n) for k in wrong],
            **{f"wrong, {name}": sum(r[name] > 0 for r in ran) / n for name in ("models", "V3")},
            "tests with a wrong verdict, by verdict": [[*key, k / n] for key, k in verdicts.most_common()],
            "tests with a wrong verdict with the rule, by verdict at any share": [[*key, k / n] for key, k in said.most_common()],
            "treated who bought behind a wrong verdict": np.percentile(deciding, (5, 50, 95)).tolist() if deciding else None,
            "says": [{kind: sum(r["says"][k] == kind for r in ran) / n for kind in ("share", "everybody", "nobody", "open")} for k in (0, 1)]}


def summary(out, *paths):
    made, records = zip(*(runs.summarised(path, jobs(path)) for path in paths))
    cells = [cell(i, [r for of in records for r in of if r["job"][0] == i]) for path in paths for i in FILES[Path(path).stem]]
    runs.write(out, {"made": made, "cells": cells})
    for c in cells:
        print(json.dumps(c))


def jobs(path):
    return [(i, t) for i in FILES[Path(path).stem] for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs(sys.argv[2])) if sys.argv[1] == "run" else summary(*sys.argv[2:])
