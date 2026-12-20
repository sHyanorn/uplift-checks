"""The coverage check of DECISIONS.md D020 on a real-valued outcome, run after the commit that holds it.

    python simulation/margin.py run START STOP TRIALS.jsonl   # appends the trials not yet in the file
    python simulation/margin.py summary TRIALS.jsonl RECORD.json

The outcome is a margin: rct() from uplift_compare.example gives each row's purchase, 0 or 1, and its probabilities
mu0 and mu1; a purchase's margin is lognormal, exp(log 20 + 0.5 x4 + Z) with Z standard normal from
default_rng([seed, 5]), less a coupon of 5 when the row is treated, and a row without a purchase has margin 0. The
expected margins are mu0 g and mu1 (g - 5), g = 20 exp(0.5 x4 + 0.5), and their difference tau is the true effect.
Trial s is margin(10_000, 40_000 + s) with three models of one score column each: tau plus normal noise of SD 1,
tau plus noise of SD 4, and x0 plus noise of SD 0.1 (noise j from default_rng([40_000 + s, 3, j])). Every row is its
own group, V6 and V11's scores use the true expected margins, and compare() runs with seed=s, 500 replicates and the
top shares 0.1, 0.3 and 0.5. Each trial gives its treated share as the propensity of every row, which gives the values
of a run without a propensity and skips the share test of D014, as in check.py and top.py. A model's true value of a
version, or at a share, is the mean of its values on ten sets of 1,000,000 rows, margin(1_000_000, 50_000 + c) with
the noise of default_rng([50_000 + c, 3, j]), c = 0, ..., 9.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare, resample
from uplift_compare.example import rct

ROWS, TRIALS, REPLICATES = 10_000, 1000, 500
SHARES = (0.1, 0.3, 0.5)
VERSIONS = ("V3", "V4", "V6", "V9", "V10", "V11")
COVERAGE = (0.93, 0.97)
MODELS = ("m0", "m1", "m2")
PAIRS = [(0, 1), (0, 2), (1, 2)]


def margin(n, seed):
    """Treatment, margin, expected margins under control and treatment, and x."""
    x, w, y, mu0, mu1 = rct(n, seed)
    z = np.random.default_rng([seed, 5]).normal(size=n)
    g = 20 * np.exp(0.5 * x[:, 4] + 0.5)  # the mean of exp(log 20 + 0.5 x4 + Z) given x4
    return w, y * (20 * np.exp(0.5 * x[:, 4] + z) - 5 * w), mu0 * g, mu1 * (g - 5), x


def scores(seed, x, tau):
    noise = [np.random.default_rng([seed, 3, j]).normal(size=len(tau)) for j in range(3)]
    return [tau + noise[0], tau + 4 * noise[1], x[:, 0] + 0.1 * noise[2]]


def trial(s):
    w, m, m0, m1, x = margin(ROWS, 40_000 + s)
    data = pd.DataFrame({"w": w, "margin": m, "mu0": m0, "mu1": m1, "e": w.mean()}
                        | dict(zip(MODELS, scores(40_000 + s, x, m1 - m0))))
    out = compare(data, "w", "margin", {k: k for k in MODELS}, "mu0", "mu1", replicates=REPLICATES, seed=s,
                  propensity="e", top=SHARES)
    families = {v: out["families"][v] for v in VERSIONS} | {"top": out["top"]}
    keys = ("difference", "se", "low", "high")
    return {"trial": s} | {name: {"c": f["c"]} | {key: [p[key] for p in f["pairs"]] for key in keys}
                           for name, f in families.items()}


def run(start, stop, path):
    path = Path(path)
    done = {json.loads(line)["trial"] for line in path.read_text().splitlines()} if path.exists() else set()
    with multiprocessing.get_context("fork").Pool(3) as pool, path.open("a") as f:
        for record in pool.imap(trial, [s for s in range(start, stop) if s not in done]):
            f.write(json.dumps(record) + "\n")
            f.flush()


def truth():
    """Each model's value of each version and at each share (model, statistic) on each of the ten sets of rows."""
    parts = []
    for c in range(10):
        w, m, m0, m1, x = margin(1_000_000, 50_000 + c)
        perm = np.random.default_rng([20261115, 4, 0]).permutation(len(w))  # the scores have no ties
        ranked = [resample.Ranked(s, w, m, m0, m1, perm, None, SHARES) for s in scores(50_000 + c, x, m1 - m0)]
        parts.append(resample.point_values(ranked))
    return np.array(parts)


def summary(path, out):
    records = {r["trial"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    trials = [records[s] for s in range(TRIALS) if s in records]
    parts = truth()
    columns = {v: [resample.STATISTICS.index(v)] for v in VERSIONS} | {"top": list(range(8, 8 + len(SHARES)))}
    result = {
        "software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "trials": len(trials), "replicates": REPLICATES, "rows": ROWS, "shares": SHARES, "band": COVERAGE,
        "true values": {v: {k: [float(x) for x in parts.mean(axis=0)[j, columns[v]]] for j, k in enumerate(MODELS)}
                        for v in columns},
        "families": {},
    }
    for name, at in columns.items():
        differences = lambda v, at=at: np.array([v[..., a, c] - v[..., b, c] for c in at for a, b in PAIRS]).T
        true, by_part = differences(parts.mean(axis=0)), differences(parts)
        low, high, difference, se = (np.array([r[name][key] for r in trials]) for key in ("low", "high", "difference", "se"))
        covered = (low <= true) & (true <= high)
        every = float(covered.all(axis=1).mean())
        result["families"][name] = {
            "pairs": [f"{MODELS[a]} - {MODELS[b]}" + (f" at {SHARES[c - 8]}" if name == "top" else "")
                      for c in at for a, b in PAIRS],
            "true differences": list(true),
            "Monte Carlo SE of the true differences": list(by_part.std(axis=0, ddof=1) / np.sqrt(len(by_part))),
            "share of trials whose intervals cover every true difference": every,
            "within band": COVERAGE[0] <= every <= COVERAGE[1],
            "coverage of each difference": list(covered.mean(axis=0)),
            "mean SE / SD of the difference": list(se.mean(axis=0) / difference.std(axis=0, ddof=1)),
            "mean difference - true difference": list(difference.mean(axis=0) - true),
            "mean SE": list(se.mean(axis=0)),
            "mean c*": float(np.mean([r[name]["c"] for r in trials])),
            "trials with a difference not covered": [r["trial"] for r, c in zip(trials, covered) if not c.all()],
        }
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({name: {k: v for k, v in f.items() if k != "trials with a difference not covered"}
                      for name, f in result["families"].items()}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        summary(sys.argv[2], sys.argv[3])
