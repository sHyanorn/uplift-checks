"""The check of DECISIONS.md D025's amendment on the outcomes of the smaller arm, run after the commit that holds it, with the
package at 0db0e0a: D028 removed the count of outcomes from the package, so the script needs that commit.

    python simulation/arms.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/arms.py summary TRIALS.jsonl RECORD.json

How often a verdict is wrong when few outcomes of one arm decide it. A row has a feature x, standard normal, and a purchase
with probability 0.05 exp(0.8 x - 0.32), 0.05 on average, times 1.5 if it is treated and the treatment has an effect. The
outcome is the purchase, 0 or 1, or its amount, 20 exp(Z), Z standard normal. The models are x, which ranks by the
propensity to buy, and a random score. With an effect a treated row costs half of what treating it earns on average, and
without one it costs nothing, so that every true difference is 0. "shares" cells take the top shares 0.2 and 0.8 and are
sized by the control group's outcomes in a fifth of the rows, "file" cells give the main table of all versions and are
sized by the control group's outcomes in the file: 5, 10, 20 or 30 are expected.
"""

import json
import multiprocessing
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare
from uplift_compare.metrics import OWN

REPLICATES, SHARES, RATE = 200, (0.2, 0.8), 0.05
CANDIDATES = (5, 10, 15, 20, 30)
MEAN = {"purchase": 1.0, "amount": 20 * np.exp(0.5)}  # what a purchase is worth on average
TRIALS = {("purchase", False): 1000, ("purchase", True): 400, ("amount", False): 200, ("amount", True): 200}
CELLS = [(outcome, effect, treated, table, size) for outcome, effect in TRIALS for treated in (0.5, 0.8, 0.9, 0.95)
         for table in ("shares", "file") for size in (5, 10, 20, 30)]
AGAINST = [(m, b, s) for m in ("x", "random") for b in ("nobody", "everybody") for s in SHARES]
KINDS = {"nobody": [p for p, d in enumerate(AGAINST) if d[1] == "nobody"],
         "everybody": [p for p, d in enumerate(AGAINST) if d[1] == "everybody"], "models": [8, 9]}
# the signs of the true differences with an effect: those of AGAINST, then x - random at each share
SIGNS = [1, 1, -1, 1, 1, 1, -1, -1, 1, 1]


def rows(treated, table, size):
    return round(size / (RATE * (1 - treated) * (SHARES[0] if table == "shares" else 1)))


def data(cell, seed, n):
    outcome, effect, treated, *_ = cell
    rng = np.random.default_rng(seed)
    x, w = rng.normal(size=n), (rng.random(n) < treated).astype(int)
    y = (rng.random(n) < RATE * np.exp(0.8 * x - 0.32) * np.where(effect, 1 + 0.5 * w, 1)).astype(float)
    if outcome == "amount":
        y *= 20 * np.exp(rng.normal(size=n))
    return pd.DataFrame({"w": w, "y": y, "x": x, "random": rng.normal(size=n), "e": w.mean()})


def trial(job):
    """The verdicts of the intervals before any is withheld, 1, -1 or 0, and the outcomes that decide each difference."""
    i, t = job
    cell = CELLS[i]
    outcome, effect, treated, table, size = cell
    seed = 1_000_000 + 10_000 * i + t
    options = {"primary": "V4", "top": SHARES, "cost": 0.25 * RATE * MEAN[outcome] * effect} if table == "shares" else {}
    try:
        out = compare(data(cell, seed, rows(treated, table, size)), "w", "y", {"x": "x", "random": "random"},
                      replicates=REPLICATES, seed=seed, propensity="e", **options)
    except ValueError as error:  # the command stops: a half-sample without an outcome or without an arm
        if "lacks" not in str(error) and "has only the value" not in str(error):
            raise
        return {"cell": i, "trial": t, "stopped": True}
    if table == "shares":
        pairs = out["top"]["against"]["pairs"] + out["top"]["pairs"]
    else:
        pairs = [out["families"][v]["pairs"][0] for v in OWN if v in out["families"]]
    return {"cell": i, "trial": t, "verdict": [(int(p["low"] > 0) - int(p["high"] < 0)) * (p["se"] > 0) for p in pairs],
            "outcomes": [p["outcomes"] for p in pairs]}


def jobs():
    return [(i, t) for i, cell in enumerate(CELLS) for t in range(TRIALS[cell[:2]])]


def log(path, text):
    with Path(path).with_suffix(".log").open("a") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def run(path):
    """Appends the trials not yet in `path`, in order; a last line left incomplete by a stopped run is run again."""
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    whole = [line for line in lines if line.endswith("\n")]
    if len(whole) < len(lines):
        path.write_text("".join(whole))
    done = {(r["cell"], r["trial"]) for r in map(json.loads, whole)}
    log(path, f"{'resume' if done else 'start'}, {len(done)} trials done, {len(lines) - len(whole)} incomplete")
    with multiprocessing.get_context("fork").Pool(4) as pool, path.open("a") as f:
        for record in pool.imap(trial, [job for job in jobs() if job not in done], chunksize=4):
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
            done.add((record["cell"], record["trial"]))
    log(path, f"end, {len(done)} trials done")


def bound(trials):
    """5% plus three standard errors of a share of 5% over the trials of a cell."""
    return 0.05 + 3 * np.sqrt(0.05 * 0.95 / trials)


def rates(cell, trials):
    """For the kinds of difference of a cell, the share of trials with a verdict on the wrong side, and with one on the right
    side, when a verdict needs each number of `CANDIDATES`; 0 is every verdict of the intervals."""
    kinds = KINDS if cell[3] == "shares" else {v: [p] for p, v in enumerate(OWN if cell[0] == "purchase" else
                                                                         [v for v in OWN if v not in ("V2*", "V5")])}
    signs = np.array(SIGNS if cell[3] == "shares" else [1] * len(kinds)) * cell[1]
    ran = [r for r in trials if "stopped" not in r]
    verdict, outcomes = (np.array([r[key] for r in ran]) for key in ("verdict", "outcomes"))
    out = {}
    for kind, at in kinds.items():
        given = {k: verdict[:, at] * (outcomes[:, at] >= k) for k in (0, *CANDIDATES)}
        out[kind] = {
            "mean outcomes": float(outcomes[:, at].mean()),
            "wrong": {k: float(((v != 0) & (v != signs[at])).any(axis=1).sum() / len(trials)) for k, v in given.items()},
            "right": {k: float(((v != 0) & (v == signs[at])).sum() / (len(trials) * len(at))) for k, v in given.items()}}
    return out


def threshold(cells):
    """The smallest of CANDIDATES from which on the wrong verdicts of every judged kind stay within the bound in every
    purchase cell, or the largest candidate if none does, and whether one does."""
    judged = [(c["bound"], c["kinds"][kind]["wrong"]) for c in cells if c["outcome"] == "purchase"
              for kind in ("nobody", "everybody", "models", "V3") if kind in c["kinds"]]
    enough = [k for k in CANDIDATES if all(wrong[j] <= limit for limit, wrong in judged for j in CANDIDATES if j >= k)]
    return min(enough, default=max(CANDIDATES)), bool(enough)


def summary(path, out):
    records = {(r["cell"], r["trial"]): r for r in map(json.loads, Path(path).read_text().splitlines())}
    missing = [job for job in jobs() if job not in records]
    if missing:
        sys.exit(f"{path} lacks {len(missing)} trials, the first {missing[0]}; the summary needs all {len(jobs())}")
    cells = []
    for i, cell in enumerate(CELLS):
        outcome, effect, treated, table, size = cell
        trials = [records[i, t] for t in range(TRIALS[cell[:2]])]
        cells.append({"outcome": outcome, "effect": effect, "treated share": treated, "table": table, "expected outcomes": size,
                      "rows": rows(treated, table, size), "trials": len(trials), "bound": bound(len(trials)),
                      "stopped": sum("stopped" in r for r in trials), "kinds": rates(cell, trials)})
    level, met = threshold(cells)
    result = {"software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                           "python": sys.version.split()[0]},
              "replicates": REPLICATES, "candidates": CANDIDATES, "threshold": level, "a candidate meets the bound": met,
              "cells": cells}
    Path(out).write_text(json.dumps(result, separators=(",", ":")).replace('{"outcome"', '\n{"outcome"') + "\n")
    print(f"threshold {level}, met {met}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
