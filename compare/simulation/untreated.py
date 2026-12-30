"""How often the command says that none of the largest customers was treated, run after the commit that registers it (DECISIONS.md D056).

    python simulation/untreated.py run COUNTS.jsonl   # a line for each hundred tests not yet in the file, and logs to COUNTS.log
    python simulation/untreated.py summary COUNTS.jsonl RECORD.json
    python simulation/untreated.py shops RECORD.json  # how often the table is wrong with the note in shops with fewer buyers

The data of a test are enough for this: those of largest.py, with its record beside them, of every cell of carry.py, which has the cells of wider.py with a revenue,
and of the cells of answers.py and sizes.py with one. The models are compared only in the tests with an effect in which the note comes, to see whether a verdict
of the table of the shares is right, so that the note says too much.
"""

import multiprocessing
import sys
from types import SimpleNamespace

import answers
import carry
import large
import numpy as np
import pandas as pd
import runs
import sizes
import treat

from uplift_compare import checks, compare

THEIRS = large.CELLS
import largest  # puts its own cells and seed in those of large.py, whose cells carry.py takes

FEW, large.CELLS = large.CELLS, THEIRS
PART, RECORD = 100, runs.HERE / "0.6.0/carriers/largest.jsonl"
CELLS = [*(("largest", i, largest.TRIALS) for i in range(len(FEW))), *(("carry", k, carry.TRIALS) for k in range(len(carry.CELLS))),
         *(("answers", i, answers.TRIALS) for i, (name, _) in enumerate(answers.CELLS) if "revenue" in name),
         *(("sizes", i, sizes.TRIALS) for i, (rows, name, _) in enumerate(sizes.CELLS) if "revenue" in name and rows in sizes.ROWS)]

# tests as in largest.py of 10,000 people with 3 treated ones who buy for much on average: the part treated, and that of the people who buy for little
SHOPS, SHOP_TRIALS, SHOP_SEED = [(treated, often) for often in (0.1, 0.03, 0.01, 0.005) for treated in (0.5, 0.2)], 800, 991_000_000


def test(name, i, t):
    """The data of a test or its reduced form, the options of compare(), the signs of the true differences of the table, or None, and the seed."""
    if name == "largest":
        return large.test(*FEW[i], large.SEED + 10_000 * i + t)[0], {}, None, None
    if name == "carry":
        seed = carry.SEED + 10_000 * i + t
        of = carry.test(*carry.CELLS[i][1:], seed)
        return (of, {}, of.sign[:of.against], seed) if isinstance(of, SimpleNamespace) else (*of, seed)
    rows, world, treated = (treat.ROWS, *answers.CELLS[i]) if name == "answers" else sizes.CELLS[i]
    seed = (answers if name == "answers" else sizes).SEED + 10_000 * i + t
    value = lambda m, s: sizes.value(world, m, 1 if m == "everybody" else s)
    signs = np.sign([value(m, s) - value(b, s) for m in treat.MODELS for b in ("nobody", "everybody") for s in treat.SHARES] + [value("everybody", 1)])
    return answers.test(world, treated, seed, rows), {"models": {m: m for m in treat.MODELS}, "top": treat.SHARES, "cost": treat.WORLDS[world][2]}, signs, seed


def sides(of, options, seed):
    """The sides of the verdicts of the table of the shares, or None if the command stops."""
    if isinstance(of, SimpleNamespace):
        return carry.of_reduced(of, seed)["carriers"]
    try:
        out = compare(of, "w", "y", replicates=200, seed=seed, primary="V3", **{key: x for key, x in options.items() if x is not None})
    except ValueError as error:
        if "the treated share differs" not in str(error):  # the test of D014, which stops 0.5% of the trials by chance
            raise
        return None
    return np.array([p["separated"] for p in out["top"]["against"]["pairs"]])


def noted(of, options):
    y, w = np.asarray(of.y, float), np.asarray(of.w, int)
    group = options.get("group")
    return not np.isin(y, (0, 1)).all() and checks.untreated(y, w, np.arange(len(y)) if group is None else pd.factorize(of[group])[0]) is not None


def trial(job):
    """The tests of a hundred that get the note, and with an effect those of them in which some verdict of the table is right, and in which one is wrong."""
    k, part = job
    name, i, _ = CELLS[k]
    found, right, wrong = [], [], []
    for t in range(part * PART, (part + 1) * PART):
        of, options, signs, seed = test(name, i, t)
        if noted(of, options):
            found.append(t)
            if signs is not None and np.any(signs) and (side := sides(of, options, seed)) is not None:
                right += [t] * bool(np.any((side != 0) & (side == signs)))
                wrong += [t] * bool(np.any((side != 0) & (side != signs)))
    return {"note": found, "right": right, "wrong": wrong}


def jobs():
    return [(k, part) for k, (*_, trials) in enumerate(CELLS) for part in range(trials // PART)]


def world(name, i):
    """The cell in the words of its script, and whether the treatment has an effect after its cost."""
    signs = test(name, i, 0)[2]
    of = FEW[i] if name == "largest" else carry.CELLS[i][1:] if name == "carry" else (answers if name == "answers" else sizes).CELLS[i]
    if name == "carry" and of[0] == "wider":
        of = (*of, carry.wider.CELLS[of[1]][2])
    return of, signs is not None and bool(np.any(signs))


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    cells = []
    for k, (name, i, trials) in enumerate(CELLS):
        of, effect = world(name, i)
        count = lambda key: sum(len(r[key]) for r in records if r["job"][0] == k)  # noqa: B023
        cells.append({"cell": k, "of": name, "its cell": i, "world": of, "effect": effect, "trials": trials, "note": count("note")}
                     | ({"note, and a right verdict": count("right"), "note, and a wrong one": count("wrong")} if effect else {}))
    ran = {tuple(r["job"]): r["half"] for r in runs.read(RECORD)[1].values() if "stopped" not in r}
    of_class = {job for job, half in ran.items() if largest.SEEN[next(iter(largest.SEEN))](*half)}
    with_note = {(CELLS[r["job"][0]][1], t) for r in records if CELLS[r["job"][0]][0] == "largest" for t in r["note"]}
    part = lambda key, effect: max(((c[key] / c["trials"], c["cell"]) for c in cells if c["effect"] == effect and c["of"] != "largest"), default=None)
    result = {"made": made, "largest.py": {"tests of the class": len(of_class), "tests with the note": len(with_note & set(ran)), "the same tests": of_class == with_note & set(ran)},
              "most with the note, without an effect": part("note", False), "most with the note, with an effect": part("note", True),
              "most with the note and a right verdict": part("note, and a right verdict", True), "cells": cells}
    runs.write(out, result)
    for c in cells:
        if c["note"]:
            print(c)
    print({key: x for key, x in result.items() if key != "cells"})


def shop(job):
    """Of a test with the note the people who bring half of the total, those who buy, and whether a verdict of the table is wrong."""
    i, t = job
    (treated, often), seed = SHOPS[i], SHOP_SEED + 10_000 * i + t
    data, cost = large.test(10_000, treated, 3 / 10_000 / treated / 2, 2, 0.6, seed, often)
    if not noted(data, {}) or (side := sides(data, {"models": {"A": "A", "B": "B"}, "top": large.SHARES, "cost": cost}, seed)) is None:
        return i, None
    y = np.sort(data["y"].to_numpy())[::-1]
    return i, (int(np.searchsorted(np.cumsum(y), y.sum() / 2)) + 1, int((y > 0).sum()), bool(side.any()))


def shops(out):
    made, found = runs.made(), [[] for _ in SHOPS]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for i, record in pool.imap(shop, [(i, t) for i in range(len(SHOPS)) for t in range(SHOP_TRIALS)], chunksize=4):
            found[i] += [record] if record else []
    cells = [{"cell": i, "treated": treated, "buy for little": often, "trials": SHOP_TRIALS, "note": len(of), "people who bring half, median": float(np.median([x[0] for x in of])),
              "buyers, median": float(np.median([x[1] for x in of])), "wrong with the note": sum(x[2] for x in of) / len(of)}
             for i, ((treated, often), of) in enumerate(zip(SHOPS, found, strict=True))]
    runs.write(out, {"made": made, "cells": cells})
    print(*cells, sep="\n")


if __name__ == "__main__":
    {"run": lambda path: runs.run(path, trial, jobs()), "summary": summary, "shops": shops}[sys.argv[1]](*sys.argv[2:])
