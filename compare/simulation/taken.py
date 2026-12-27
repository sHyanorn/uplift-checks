"""What the rule of three treated people takes where it takes more right verdicts than its line allows (DECISIONS.md D046). It was written after
the first cells of right.py were seen, explains them, and judges nothing.

    python simulation/taken.py run TAKEN.jsonl right.jsonl            # the tests of right.py in which a right verdict is taken, again
    python simulation/taken.py summary TAKEN.jsonl right.jsonl equal.jsonl RECORD.json

Beside the right verdicts taken in a cell stand the wrong ones that the rule takes in the cell of equal.py with as many people, the same outcome
and the same treated share, where every true difference is 0. A saying that comes as often there tells little where it is right. The classes
count the right verdicts of all tests of right.py by the treated people who bought.
"""

import collections
import json
import multiprocessing
import sys

import answers
import equal
import numpy as np
import right
import runs
import sizes
import treat
from buyers import FROM, bought

from uplift_compare import compare, draws

LEAST = right.LEAST


def saying(a, b, side):
    """A verdict in words, whichever share or model it is on."""
    first, second = ("everybody" if x == "everybody" else "nobody" if x == "nobody" else "a share" for x in ((a, b) if side == 1 else (b, a)))
    return f"{first} beats {second}"


def tested(i, t):
    """A test of right.py, and its seed."""
    rows, name, treated = right.CELLS[i]
    seed = sizes.SEED + 10_000 * i + t if i < right.OWN else answers.SEED + 10_000 * (i - right.OWN) + t
    return answers.test(name, treated, seed, rows), seed


def trial(job):
    """The sayings of the right verdicts that the rule takes in a test of right.py."""
    (data, seed), name = tested(*job), right.CELLS[job[0]][1]
    value = lambda m, share: sizes.value(name, m, share)
    draws.TREATED = 0
    pairs = compare(data, "w", "y", {m: m for m in treat.MODELS}, replicates=sizes.REPLICATES, seed=seed, primary="V3", top=treat.SHARES,
                    cost=treat.WORLDS[name][2])["top"]["against"]["pairs"]
    return {"taken": [saying(p["a"], p["b"], p["separated"]) for p in pairs
                      if p["separated"] and p["separated"] == np.sign(value(p["a"], p["share"]) - value(p["b"], 1 if p["b"] == "everybody" else p["share"]))
                      and bought(data, p["a"], p["b"], p["share"]) < LEAST]}


def wrong(record):
    """The cell of a test of equal.py and the sayings of its verdicts, all wrong, that the rule takes."""
    i, t = record["job"]
    data, _ = equal.test(*equal.CELLS[i], equal.SEED + 10_000 * i + t)
    return equal.CELLS[i], [saying(a, b, side) for a, b, share, side in record["wrong"]["against"] if bought(data, a, b, share) < LEAST]


def counted(record):
    """What the treatment does in a test of right.py, the treated people who bought, and the right verdicts without the rule and with it."""
    return right.CELLS[record["job"][0]][1].split(", ")[1], bought(tested(*record["job"])[0], "everybody", "nobody", 1), record["right"]


def beyond(records):
    """The judged cells of right.py that lose more than their line, and the tests in them that lose a right verdict."""
    lost = collections.defaultdict(lambda: [0, 0, []])
    for r in records:
        if "stopped" not in r:
            of = lost[r["job"][0]]
            of[0], of[1] = of[0] + r["right"][0], of[1] + r["right"][1]
            of[2] += [tuple(r["job"])] if r["right"][0] > r["right"][1] else []
    return {i: (before - after, jobs) for i, (before, after, jobs) in lost.items() if before >= right.JUDGED and 1 - after / before > right.LOST}


def summary(path, of_right, of_equal, out):
    made, records = runs.summarised(of_right, right.jobs())
    cells = beyond(records)
    by, found = runs.summarised(path, [job for _, jobs in cells.values() for job in jobs])
    taken = {i: collections.Counter(x for r in found if r["job"][0] == i for x in r["taken"]) for i in cells}
    if other := [i for i, (lost, _) in cells.items() if lost != taken[i].total()]:
        sys.exit(f"cells whose verdicts are not those that right.py counted: {other}")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        none = collections.defaultdict(collections.Counter)
        for cell, said in pool.imap_unordered(wrong, [r for r in runs.summarised(of_equal, equal.jobs())[1] if "stopped" not in r], chunksize=50):
            none[cell].update(said)
        ran = [r for r in records if "stopped" not in r]
        seen = pool.map(counted, ran, chunksize=50)
    classes = []
    for world in ("effect", "no effect", "harm"):
        for low, high in zip(FROM, (*FROM[1:], np.inf)):
            of = [n for name, buyers, n in seen if name == world and low <= buyers < high]
            classes.append({"world": world, "treated who bought from": low, "tests": len(of), "right verdicts": [sum(n[k] for n in of) for k in (0, 1)]})
    lines = []
    for i in cells:
        rows, name, treated = right.CELLS[i]
        beside = none.get((rows, name.split(", ")[0], treated))
        lines.append({"cell": i, "rows": rows, "world": name, "treated": treated, "right verdicts taken": taken[i],
                      "wrong ones taken without a true difference": beside and {x: beside[x] for x in taken[i]}})
    words = {"tests": len(ran), **{f"another {name}": sum(r[key][0] != r[key][1] for r in ran) for name, key in (("saying", "says"), ("plan", "plan"))},
             "by cell": {i: n for i, n in collections.Counter(r["job"][0] for r in ran if r["says"][0] != r["says"][1]).items()}}
    runs.write(out, {"made": by, "made right": made, "words": words, "classes": classes, "cells": lines})
    print(json.dumps(words))
    for line in classes + lines:
        print(json.dumps(line))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        runs.run(sys.argv[2], trial, [job for _, jobs in beyond(runs.summarised(sys.argv[3], right.jobs())[1]).values() for job in jobs])
    else:
        summary(*sys.argv[2:])
