"""The intervals that the package has since D050 on tests of earlier checks and on people who stay (DECISIONS.md D051), run after the commit that
registers it.

    python simulation/again.py run 0.6.0/again.jsonl   # appends the trials not yet in the file, and logs to 0.6.0/again.log
    python simulation/again.py summary 0.6.0/again.jsonl 0.6.0/again.json
    python simulation/again.py run 0.6.0/again-2000.jsonl       # the tests of one cell of rise.py with as many half-samples as there
    python simulation/again.py beside 0.6.0/again.jsonl 0.6.0/again-2000.jsonl 0.6.0/again-2000.json

- "rise": the tests of rise.py, from its seeds, with 200 half-samples in place of 2,000.
- "special": the tests of wider.py that went through the whole of compare(), from its seeds. The package has to be wrong in as many of a cell.
- "stay": most people have an outcome of 1, as customers who stay. With a chance of `rate` they do without treatment, by the first score, and with it
  that of everybody rises by `more`, which it costs. Between 0.48 and 0.53 the most common outcome of the treated people is 1 and of the others 0.
Every true difference is 0.
"""

import json
import sys
from pathlib import Path

import equal
import misses
import numpy as np
import pandas as pd
import rise
import runs
import treat
import wider

from uplift_compare import compare
from uplift_compare.answer import decide

SEED, TRIALS, REPLICATES = 410_000_000, 1000, 200
BOTH = 8  # the cell of rise.py with 6,000 people, half of them treated, purchases from 3% to 9% and a log-SD of 1.5, where 0.5.0 was wrong most often
STAY = [(6000, 0.5, 0.9, 0.03), (6000, 0.2, 0.9, 0.03), (6000, 0.5, 0.48, 0.05), (20_000, 0.5, 0.48, 0.05)]  # people, the part treated, rate, more
CELLS = [*(("rise", i, cell) for i, cell in enumerate(rise.CELLS)), *(("special", i, cell) for i, (kind, _, cell) in enumerate(wider.CELLS)
                                                                         if kind == "special" and cell[0] != wider.SPECIAL[0]), *(("stay", i, cell) for i, cell in enumerate(STAY))]


def stay(people, treated, rate, more, seed):
    rng = np.random.default_rng(seed)
    x, w, noise = rng.normal(size=(3, people)), rng.random(people) < treated, rng.normal(size=people)
    likely = np.clip(rate + 0.05 * x[0], 0, 1 - more)
    return pd.DataFrame({"w": w.astype(int), "y": (rng.random(people) < likely + more * w).astype(int), "m0": x[0], "m1": x[1], "m2": 0.5 * x[0] + noise}), {"cost": more}


def test(kind, i, cell, t):
    """The data, the options of compare() and the seed of trial t of a cell."""
    if kind == "rise":
        rows, treated, *world = cell
        seed = rise.SEED + 10_000 * i + t
        data, cost = equal.test(rows, "revenue", treated, seed, *world)
        return data, {"cost": cost}, seed
    seed = (wider.SEED["run"] if kind == "special" else SEED) + 10_000 * i + t
    return *(wider.special(*cell, seed) if kind == "special" else stay(*cell, seed)), seed


def trial(job, replicates=REPLICATES):
    """The verdicts against nobody and everybody, all wrong, how many the other two tables have, and what the words say."""
    k, t = job
    data, options, seed = test(*CELLS[k], t)
    try:
        out = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=replicates, seed=seed, primary="V3", top=treat.SHARES, **options)
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    given = lambda family: [[p["a"], p["b"], p.get("share"), p["separated"]] for p in family["pairs"] if p["separated"]]
    return {"against": given(out["top"]["against"]), "models": len(given(out["top"])), "V3": len(given(out["families"]["V3"])), "says": decide(out)[0]}


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    before = {c["cell"]: c["wrong"] for c in json.loads((runs.HERE / "wider.json").read_text())["cells"]}
    cells, apart = [], []
    for k, (kind, i, cell) in enumerate(CELLS):
        of = [r for r in records if r["job"][0] == k]
        ran = [r for r in of if "stopped" not in r]
        part = lambda n, of=of: n / len(of)
        wrong = {"against": part(sum(bool(r["against"]) for r in ran))} | {name: part(sum(r[name] > 0 for r in ran)) for name in ("models", "V3")}
        cells.append({"cell": k, "kind": kind, "of": i, "world": cell, "trials": len(of), "stopped": len(of) - len(ran), "wrong": wrong,
                      "95% interval": rise.interval(wrong["against"] * len(of), len(of)), "says a share or everybody": part(sum(r["says"] in ("share", "everybody") for r in ran))})
        apart += [k] * (kind == "special" and wrong["against"] != before[i]["new"])
    bound = misses.bound(TRIALS)
    runs.write(out, {"made": made, "bound": bound, "beyond it": [c["cell"] for c in cells if c["wrong"]["against"] > bound], "not as in wider.json": apart, "cells": cells})
    for c in cells:
        print(json.dumps(c))


def beside(path, other, out):
    """Of the cell that has run with 200 and with 2,000 half-samples: the tests with a wrong verdict in each, and those in which one of the two alone has one."""
    of = {n: [bool(r.get("against")) for job, r in sorted(runs.read(file)[1].items()) if job[0] == BOTH] for n, file in ((200, path), (2000, other))}
    result = {"made": runs.read(other)[0], "world": CELLS[BOTH][2], "trials": len(of[200]), "wrong, by half-samples": {n: sum(x) for n, x in of.items()},
              "wrong with one of the two alone": {n: sum(a and not b for a, b in zip(of[n], of[2200 - n], strict=True)) for n in of}}
    runs.write(out, result)
    print(json.dumps(result))


def jobs():
    return [(k, t) for k, (kind, *_) in enumerate(CELLS) for t in range(wider.TRIALS["run"] if kind == "special" else TRIALS)]


def with_all(job):
    return trial(job, 2000)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        runs.run(sys.argv[2], *((with_all, [(BOTH, t) for t in range(TRIALS)]) if Path(sys.argv[2]).stem == "again-2000" else (trial, jobs())))
    else:
        {"summary": summary, "beside": beside}[sys.argv[1]](*sys.argv[2:])
