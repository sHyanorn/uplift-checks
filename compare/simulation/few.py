"""The check of DECISIONS.md D025's amendment on few outcomes, run after the commit that holds it.

    python simulation/few.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/few.py summary TRIALS.jsonl RECORD.json

How often the intervals against treating nobody and everybody cover the true differences when few rows with an outcome
other than 0 lie below the cut of the top 90%. A row has a feature x, standard normal, treatment with probability 0.5 and
a purchase with probability 0.012 exp(x - 0.5), plus 0.006 if treated; the outcome is the purchase, 0 or 1, or its amount,
20 exp(Z), Z standard normal. The models are x and a constant score, and treating a row costs half of what it earns, so
that treating everybody is best. The number of rows sets the number of outcomes expected below x's cut: 1, 3, 5, 10 or 20.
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

TRIALS, REPLICATES, SHARE = 300, 500, 0.9
COVERAGE = 0.93
ROWS = {1: 2_300, 3: 6_900, 5: 11_500, 10: 23_000, 20: 46_000}  # by the outcomes expected below the cut
MEAN = {"purchase": 1.0, "amount": 20 * np.exp(0.5)}  # what a purchase is worth on average
CELLS = [(outcome, level) for outcome in MEAN for level in ROWS]
DIFFERENCES = [(m, b) for m in ("x", "random") for b in ("nobody", "everybody")]


def true_differences(outcome):
    """Every row gains 0.006 purchases from treatment and costs 0.003, so a share s earns s times the net gain."""
    net = 0.003 * MEAN[outcome]
    return np.array([SHARE * net if b == "nobody" else (SHARE - 1) * net for _, b in DIFFERENCES])


def trial(job):
    outcome, level, seed = job
    rng, n = np.random.default_rng(seed), ROWS[level]
    x, w = rng.normal(size=n), rng.integers(0, 2, n)
    y = (rng.random(n) < 0.012 * np.exp(x - 0.5) + 0.006 * w).astype(float)
    if outcome == "amount":
        y = y * 20 * np.exp(rng.normal(size=n))
    data = pd.DataFrame({"w": w, "y": y, "x": x, "random": 0.0, "e": w.mean()})
    top = compare(data, "w", "y", {"x": "x", "random": "random"}, replicates=REPLICATES, seed=seed, propensity="e",
                  primary="V3", top=[SHARE], cost=0.003 * MEAN[outcome])["top"]["against"]
    pairs = top["pairs"][:len(DIFFERENCES)]  # without everybody against nobody, the row that D030 added
    assert [(p["a"], p["b"]) for p in pairs] == DIFFERENCES
    below = int(np.count_nonzero(y[np.argsort(-x)][round(SHARE * n):]))
    return {"outcome": outcome, "level": level, "seed": seed, "below": below, "c": top["c"],
            **{key: [p[key] for p in pairs] for key in ("difference", "se", "separated")}}


def jobs():
    return [(outcome, level, 700_000 + 1_000 * i + t) for i, (outcome, level) in enumerate(CELLS) for t in range(TRIALS)]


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
    done = {json.loads(line)["seed"] for line in whole}
    log(path, f"{'resume' if done else 'start'}, {len(done)} trials done, {len(lines) - len(whole)} incomplete")
    with multiprocessing.get_context("fork").Pool(4) as pool, path.open("a") as f:
        for record in pool.imap(trial, [job for job in jobs() if job[2] not in done]):
            f.write(json.dumps(record) + "\n")
            f.flush()
            done.add(record["seed"])
    log(path, f"end, {len(done)} trials done")


def threshold(coverage):
    """The smallest level from which on every level's coverage is at least COVERAGE under both outcomes, or the largest
    level if there is none. `coverage`: outcome -> level -> coverage."""
    enough = [level for level in ROWS if all(coverage[o][k] >= COVERAGE for o in MEAN for k in ROWS if k >= level)]
    return min(enough, default=max(ROWS)), bool(enough)


def summary(path, out):
    records = {r["seed"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    missing = [seed for *_, seed in jobs() if seed not in records]
    if missing:
        sys.exit(f"{path} lacks {len(missing)} trials, the first {missing[0]}; the summary needs all {len(jobs())}")
    table, coverage = [], {o: {} for o in MEAN}
    for outcome, level in CELLS:
        trials = [records[seed] for o, k, seed in jobs() if (o, k) == (outcome, level)]
        difference, se, separated = (np.array([r[key] for r in trials]) for key in ("difference", "se", "separated"))
        c, true = np.array([r["c"] for r in trials])[:, None], true_differences(outcome)
        # an interval of width 0 covers nothing but itself; the tolerance is that of the cost's own rounding
        covered = np.abs(difference - true) <= c * se + 1e-15
        coverage[outcome][level] = float(covered.all(axis=1).mean())
        everybody = DIFFERENCES.index(("x", "everybody"))
        table.append({
            "outcome": outcome, "expected below the cut": level, "rows": ROWS[level],
            "mean below the cut": float(np.mean([r["below"] for r in trials])),
            "share of trials whose intervals cover all four differences": coverage[outcome][level],
            "coverage of x - everybody": float(covered[:, everybody].mean()),
            "share of trials with a verdict on the wrong side": float((separated * np.sign(true) < 0).any(axis=1).mean()),
            "share of trials with x - everybody at SE 0": float((se[:, everybody] == 0).mean())})
    level, met = threshold(coverage)
    result = {"software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                           "python": sys.version.split()[0]},
              "trials": TRIALS, "replicates": REPLICATES, "share": SHARE, "bound": COVERAGE,
              "threshold": level, "bound met at the threshold and above": met, "table": table}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
