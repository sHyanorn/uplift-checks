"""The simulation of DECISIONS.md D014: how often compare() refuses a trial in which every row had the same
probability of treatment.

    python simulation/shares.py RECORD.json

Each run draws a trial of one of six kinds and k = 2 to 8 models, 40 runs for each kind and k, and computes
resample.share_test on each model's score; compare() refuses the run when the smallest p-value is below
SHARE_LEVEL / k. The record counts the runs in which k times the smallest p-value is below 0.01, 0.005
and 0.001, and lists those below 0.01.

- probe: the trial of the probe that found the gap, 200,000 rows in two strata, every row treated with
  probability 0.5; the models alternate between A, the stratum plus uniform noise of width 0.01, and B,
  uniform noise.
- criteo, lazada, hillstrom: the first study's test sets as far as the test sees them, with their numbers of
  rows and resampling groups (rows with identical features, ranking/results) and their treated shares
  (registration Section 2). Rows join groups at random, each group is treated or not as a whole, and a
  model's score is the same on the rows of a group: continuous, or with 2, 5, 20, 200 or 5,000 values of
  random frequencies, which tie most rows as in the study (`ties` in ranking/results). Models are
  independent of each other, which makes a refusal by some model of a run the most likely.
- 20 groups, 40 groups: 100,000 rows in groups of equal size, each group treated or not as a whole with
  probability 0.5; a model's score is a value drawn for each group plus row noise of standard deviation 0, 0.1,
  1 or 10, so that a group is one tie block or its rows spread over every decile.

The record also holds k times the smallest p-value of the probe's trial with treated shares 0.2 and 0.8 at
its two seeds.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import resample
from uplift_compare.compare import SHARE_LEVEL

KINDS = {  # test rows, resampling groups, treated share
    "criteo": (4_195_534, 3_558_212, 11_882_655 / 13_979_592),
    "lazada": (181_669, 179_232, 94_682 / 181_669),
    "hillstrom": (25_775, 22_405, (21_307 + 21_387) / 64_000),
}
FEW = {"20 groups": 20, "40 groups": 40}
ORDER, MODELS, RUNS = ("probe", *KINDS, *FEW), range(2, 9), 40
LEVELS = (0.01, SHARE_LEVEL, 0.001)


def probe(n, shares, k, rng):
    """w, the k scores and the groups of the probe's trial; models 0 and 1 are its A and B."""
    s = rng.integers(0, 2, n)
    w = (rng.random(n) < np.where(s == 1, shares[1], shares[0])).astype(np.int64)
    rng.random(n)  # the outcome
    scores = [s + 0.01 * rng.random(n) if j % 2 == 0 else rng.random(n) for j in range(k)]
    return w, scores, np.arange(n)


def study(kind, k, rng):
    n, groups, share = KINDS[kind]
    group = rng.permutation(np.r_[np.arange(groups), rng.integers(0, groups, n - groups)])
    w = (rng.random(groups) < share)[group].astype(np.int64)
    scores = []
    for _ in range(k):
        z, values = rng.normal(size=groups), rng.choice([0, 2, 5, 20, 200, 5000])
        if values:
            z = np.searchsorted(np.quantile(z, np.sort(rng.random(values - 1))), z).astype(float)
        scores.append(z[group])
    return w, scores, group


def few(groups, k, rng, n=100_000):
    group = np.repeat(np.arange(groups), n // groups)
    w = (rng.random(groups) < 0.5)[group].astype(np.int64)
    scores = [rng.normal(size=groups)[group] + rng.choice([0, 0.1, 1, 10]) * rng.normal(size=n) for _ in range(k)]
    return w, scores, group


def run(job):
    kind, k, r = job
    rng = np.random.default_rng([20261218, ORDER.index(kind), k, r])
    if kind == "probe":
        w, scores, group = probe(200_000, (0.5, 0.5), k, rng)
    else:
        w, scores, group = study(kind, k, rng) if kind in KINDS else few(FEW[kind], k, rng)
    return {"kind": kind, "models": k, "run": r, "k p": k * min(resample.share_test(s, w, group)[1] for s in scores)}


def stratified(seed):
    """The probe's trial with shares 0.2 and 0.8 as the probe draws it (strat.py, seeds 1 and 2)."""
    w, scores, group = probe(200_000, (0.2, 0.8), 2, np.random.default_rng(seed))
    return 2 * min(resample.share_test(s, w, group)[1] for s in scores)


def main(path):
    jobs = [(kind, k, r) for kind in ORDER for k in MODELS for r in range(RUNS)]
    with multiprocessing.get_context("fork").Pool(3) as pool:
        runs = pool.map(run, jobs, chunksize=1)
    refused = {str(a): {kind: sum(x["k p"] < a for x in runs if x["kind"] == kind) for kind in ORDER} for a in LEVELS}
    record = {
        "software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "runs": len(runs), "level": SHARE_LEVEL,
        "refused, by level and kind": refused,
        "share refused, by level": {a: sum(c.values()) / len(runs) for a, c in refused.items()},
        "stratified probe, k p by seed": {seed: stratified(seed) for seed in (1, 2)},
        "runs with k p below 0.01": [x for x in runs if x["k p"] < 0.01],
    }
    Path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
