"""The coverage check of DECISIONS.md D017, run after the commit that holds it.

    python simulation/top.py run START STOP TRIALS.jsonl   # appends the trials not yet in the file
    python simulation/top.py summary TRIALS.jsonl RECORD.json

Trial s is rct(4000, 20_000 + s) from uplift_compare.example with three models of one score column each: the true
effect mu1 - mu0 plus normal noise of SD 0.02, the same with noise of SD 0.10, and x0 plus noise of SD 0.10 (noise j
from default_rng([20_000 + s, 3, j])). Every row is its own group, V6 and V11's scores use the trial's true mu0 and
mu1, and compare() runs with seed=s and the top shares 0.1, 0.3 and 0.5. Each trial gives its treated share as the
propensity of every row, which gives the values of a run without a propensity and skips the share test of D014, as
in check.py. A model's true value at share k is the mean of mu1 - mu0 times 1 for the k N rows with its highest
scores, 0 for the others, over N = 10,000,000 rows drawn as ten trials of 1,000,000 rows, rct(1_000_000, 30_000 + c)
with the noise of default_rng([30_000 + c, 3, j]), c = 0, ..., 9.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare
from uplift_compare.example import rct

ROWS, TRIALS, REPLICATES = 4000, 1000, 500
SHARES = (0.1, 0.3, 0.5)
COVERAGE = (0.93, 0.97)
MODELS = ("m0", "m1", "m2")
PAIRS = [f"{a} - {b} at {k}" for k in SHARES for a, b in (("m0", "m1"), ("m0", "m2"), ("m1", "m2"))]


def scores(seed, x, mu0, mu1):
    noise = [np.random.default_rng([seed, 3, j]).normal(size=len(mu0)) for j in range(3)]
    return [mu1 - mu0 + 0.02 * noise[0], mu1 - mu0 + 0.10 * noise[1], x[:, 0] + 0.10 * noise[2]]


def trial(s):
    x, w, y, mu0, mu1 = rct(ROWS, 20_000 + s)
    data = pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "e": w.mean()}
                        | dict(zip(MODELS, scores(20_000 + s, x, mu0, mu1))))
    top = compare(data, "w", "y", {m: m for m in MODELS}, "mu0", "mu1", replicates=REPLICATES, seed=s, propensity="e",
                  top=SHARES)["top"]
    return {"trial": s, "c": top["c"]} | {key: [p[key] for p in top["pairs"]] for key in ("difference", "se", "low", "high")}


def run(start, stop, path):
    path = Path(path)
    done = {json.loads(line)["trial"] for line in path.read_text().splitlines()} if path.exists() else set()
    with multiprocessing.get_context("fork").Pool(3) as pool, path.open("a") as f:
        for record in pool.imap(trial, [s for s in range(start, stop) if s not in done]):
            f.write(json.dumps(record) + "\n")
            f.flush()


def value(tau, score, k):
    """The mean over rows of tau times 1 for the k n rows with the highest scores (no ties: the scores are continuous)."""
    return tau[np.argsort(-score)[: round(k * len(score))]].sum() / len(score)


def truth():
    """Each model's true value at each share, on all ten chunks together and on each chunk."""
    tau, score = [], []
    for c in range(10):
        x, _, _, mu0, mu1 = rct(1_000_000, 30_000 + c)
        tau.append(mu1 - mu0)
        score.append(scores(30_000 + c, x, mu0, mu1))
    pooled = np.array([[value(np.concatenate(tau), np.concatenate([s[j] for s in score]), k) for k in SHARES]
                       for j in range(3)])
    chunks = np.array([[[value(tau[c], score[c][j], k) for k in SHARES] for j in range(3)] for c in range(10)])
    return pooled, chunks


def summary(path, out):
    records = {r["trial"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    trials = [records[s] for s in range(TRIALS) if s in records]
    pooled, chunks = truth()
    pairs = lambda v: np.array([v[..., a, k] - v[..., b, k] for k in range(3) for a, b in ((0, 1), (0, 2), (1, 2))]).T
    true, by_chunk = pairs(pooled), pairs(chunks)
    low, high = (np.array([r[key] for r in trials]) for key in ("low", "high"))
    covered = (low <= true) & (true <= high)
    every = float(covered.all(axis=1).mean())
    difference, se = (np.array([r[key] for r in trials]) for key in ("difference", "se"))
    result = {
        "software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "trials": len(trials), "replicates": REPLICATES, "rows": ROWS, "shares": SHARES, "band": COVERAGE,
        "true values": {m: list(pooled[j]) for j, m in enumerate(MODELS)},
        "pairs": PAIRS, "true differences": list(true),
        "Monte Carlo SE of the true differences": list(by_chunk.std(axis=0, ddof=1) / np.sqrt(len(by_chunk))),
        "share of trials whose intervals cover every true difference": every,
        "within band": COVERAGE[0] <= every <= COVERAGE[1],
        "coverage of each difference": list(covered.mean(axis=0)),
        "mean SE / SD of the difference": list(se.mean(axis=0) / difference.std(axis=0, ddof=1)),
        "mean difference - true difference": list(difference.mean(axis=0) - true),
        "mean c*": float(np.mean([r["c"] for r in trials])),
        "trials with a difference not covered": [r["trial"] for r, c in zip(trials, covered) if not c.all()],
    }
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "trials with a difference not covered"}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        summary(sys.argv[2], sys.argv[3])
