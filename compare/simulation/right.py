"""What the rule of three treated people takes from the right verdicts, and what it changes in the words (DECISIONS.md D046), run after the
commit that registers it.

    python simulation/right.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/right.py summary TRIALS.jsonl RECORD.json

The tests are those of sizes.py and answers.py, from the same seeds. compare() runs without the rule, and the rule then takes the verdicts
behind which fewer treated people bought, so each trial has both. Without it the words are those of the records of these scripts.
"""

import json
import sys

import answers
import numpy as np
import runs
import sizes
import treat
from buyers import bought

from uplift_compare import compare, draws
from uplift_compare.answer import decide

TRIALS, JUDGED, LOST = 1000, 100, 0.1  # the right verdicts from which on a cell is judged, and the part of them that it may lose
OWN = len(sizes.CELLS)  # the cells of sizes.py; those of answers.py, of 20,000 people, follow
sizes.CELLS += [(treat.ROWS, *cell) for cell in answers.CELLS]
CELLS, LEAST = sizes.CELLS, draws.TREATED


def words(out):
    """What the words say, and the plan they name, as in sizes.py."""
    kind, row = decide(out)
    return kind, ["everybody", 1] if kind == "everybody" else [row["a"], row["share"]] if kind == "share" or row["difference"] > 0 else ["nobody", 1]


def trial(job):
    i, t = job
    rows, name, treated = CELLS[i]
    seed = sizes.SEED + 10_000 * i + t if i < OWN else answers.SEED + 10_000 * (i - OWN) + t
    data = answers.test(name, treated, seed, rows)
    draws.TREATED = 0
    try:
        out = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=sizes.REPLICATES, seed=seed, primary="V3", top=treat.SHARES, cost=treat.WORLDS[name][2])
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return {"stopped": 1}
    pairs = out["top"]["against"]["pairs"]
    true = [int(np.sign(sizes.value(name, p["a"], p["share"]) - sizes.value(name, p["b"], 1 if p["b"] == "everybody" else p["share"]))) for p in pairs]
    record = {key: [] for key in ("says", "plan", "right", "wrong")}
    for rule in (False, True):
        for p in pairs if rule else []:
            if p["separated"] and bought(data, p["a"], p["b"], p["share"]) < LEAST:
                p |= {"few": True, "separated": 0, "low": None, "high": None}
        kind, plan = words(out)
        for key, x in (("says", kind), ("plan", plan), ("right", sum(p["separated"] == s != 0 for p, s in zip(pairs, true))),
                       ("wrong", sum(p["separated"] not in (0, s) for p, s in zip(pairs, true)))):
            record[key].append(x)
    return record


def cell(i, records):
    """The verdicts of a cell without the rule and with it, and what sizes.py makes of the words."""
    ran = [r for r in records if "stopped" not in r]
    right = [sum(r["right"][k] for r in ran) for k in (0, 1)]
    of = [sizes.cell(i, [r if "stopped" in r else {"says": r["says"][k], "plan": r["plan"][k]} for r in records]) for k in (0, 1)]
    return {"cell": i, **dict(zip(("rows", "world", "treated"), CELLS[i])), "stopped": len(records) - len(ran), "right verdicts": right,
            "lost": 1 - right[1] / right[0] if right[0] else None, "tests with a wrong verdict": [sum(r["wrong"][k] > 0 for r in ran) / len(records) for k in (0, 1)],
            "words": [{key: c[key] for key in ("says", "where the test does not say", "all tests")} for c in of]}, of


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells, of = zip(*(cell(i, records[TRIALS * i:TRIALS * (i + 1)]) for i in range(len(CELLS))))
    judged = [c for c in cells if c["right verdicts"][0] >= JUDGED]
    result = {"made": made, "judged": len(judged), "beyond it": [c["cell"] for c in judged if c["lost"] > LOST],
              "sizes": {rows: [sizes.numbers([x[k] for x in of], rows) for k in (0, 1)] for rows in (*sizes.ROWS, treat.ROWS)}, "cells": cells}
    runs.write(out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=1))


def jobs():
    return [(i, t) for i in range(len(CELLS)) for t in range(TRIALS)]


if __name__ == "__main__":
    runs.run(sys.argv[2], trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
