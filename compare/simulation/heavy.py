"""The coverage check of DECISIONS.md D023 on a real-valued outcome, run after the commit that holds it, with the
package at 38a6a34: D023's result removed the Gaussian value from the package, so the script needs that commit.

    python simulation/heavy.py run TRIALS.jsonl              # appends the trials not yet in the file, S1 then S2
    python simulation/heavy.py summary TRIALS.jsonl RECORD.json   # once the file holds all 1,000 of each scenario

The outcome is D020's margin with the lognormal's spread sigma: a purchase's margin is exp(log 20 + 0.5 x4 + sigma Z)
with Z standard normal from default_rng([seed, 5]), less a coupon of 5 when the row is treated, and a row without a
purchase has margin 0. The expected margins are mu0 g and mu1 (g - 5), g = 20 exp(0.5 x4 + sigma^2 / 2), and their
difference tau is the true effect. Scenario S1 has sigma 1 and s = 4, S2 sigma 1.5 and s = 7.49, s about the SD of
tau. Trial s of scenario k is margin(10_000, 100_000 k + s) with three models of one score column each: tau plus
normal noise of SD s / 4, tau plus noise of SD s, and x0 plus noise of SD 0.1 (noise j from
default_rng([100_000 k + s, 3, j])). Every row is its own group, V6 and V11's scores use the true expected margins,
and compare() runs with seed=100_000 k + s, 500 replicates and the top shares 0.1, 0.3 and 0.5, with the trial's
treated share as every row's propensity, as in margin.py. compare() gives each family's c by the Gaussian value of
D023; the script also keeps c*, the value of resample.critical_value on the same replicates. A model's true value of
a version, or at a share, is the mean of its values on ten sets of 1,000,000 rows, margin(1_000_000,
110_000 + 1_000 k + c) with the noise of default_rng([110_000 + 1_000 k + c, 3, j]), c = 0, ..., 9.
"""

import json
import multiprocessing
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare, resample
from uplift_compare.example import rct

ROWS, TRIALS, REPLICATES = 10_000, 1000, 500
SCENARIOS = {"S1": (1, 1.0, 4.0), "S2": (2, 1.5, 7.49)}  # k, sigma, s
SHARES = (0.1, 0.3, 0.5)
VERSIONS = ("V3", "V4", "V6", "V9", "V10", "V11")
COVERAGE = (0.93, 0.97)
MODELS = ("m0", "m1", "m2")
PAIRS = [(0, 1), (0, 2), (1, 2)]


def margin(n, seed, sigma):
    """Treatment, margin, expected margins under control and treatment, and x."""
    x, w, y, mu0, mu1 = rct(n, seed)
    z = np.random.default_rng([seed, 5]).normal(size=n)
    g = 20 * np.exp(0.5 * x[:, 4] + sigma ** 2 / 2)  # the mean of exp(log 20 + 0.5 x4 + sigma Z) given x4
    return w, y * (20 * np.exp(0.5 * x[:, 4] + sigma * z) - 5 * w), mu0 * g, mu1 * (g - 5), x


def scores(seed, x, tau, s):
    noise = [np.random.default_rng([seed, 3, j]).normal(size=len(tau)) for j in range(3)]
    return [tau + s / 4 * noise[0], tau + s * noise[1], x[:, 0] + 0.1 * noise[2]]


def trial(seed):
    """The trial's record: each family's c (the Gaussian value), the c* of resample.critical_value on the same
    replicates, kept as compare() calls it, and the differences and their SEs."""
    start, stars, seconds = time.perf_counter(), [], []
    critical_value, gaussian = resample.critical_value, resample.gaussian_critical_value

    def star(point, values):
        c, se = critical_value(point, values)
        stars.append(c)
        return c, se

    def timed(values, seed):
        begin = time.perf_counter()
        c = gaussian(values, seed)
        seconds.append(time.perf_counter() - begin)
        return c

    _, sigma, s = next(v for v in SCENARIOS.values() if v[0] == seed // 100_000)
    w, m, m0, m1, x = margin(ROWS, seed, sigma)
    data = pd.DataFrame({"w": w, "margin": m, "mu0": m0, "mu1": m1, "e": w.mean()}
                        | dict(zip(MODELS, scores(seed, x, m1 - m0, s))))
    resample.critical_value, resample.gaussian_critical_value = star, timed
    try:
        out = compare(data, "w", "margin", {k: k for k in MODELS}, "mu0", "mu1", replicates=REPLICATES, seed=seed,
                      propensity="e", top=SHARES)
    finally:
        resample.critical_value, resample.gaussian_critical_value = critical_value, gaussian
    families = out["families"] | {"top": out["top"]}
    stars = dict(zip(families, stars))
    return {"seed": seed, "seconds": time.perf_counter() - start, "Gaussian seconds": sum(seconds)} | {
        name: {"c": families[name]["c"], "c*": stars[name]}
        | {key: [p[key] for p in families[name]["pairs"]] for key in ("difference", "se")}
        for name in (*VERSIONS, "top")}


def log(path, line):
    with path.with_suffix(".log").open("a") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {line}\n")


def run(path):
    """Appends the trials not yet in `path`, in order. The log, `path` ending in .log, gets the time and the trials
    done at each start, resume and end. A last line left incomplete by a stopped run is moved to `path` ending in
    .partial before the run goes on, and the log says so."""
    path = Path(path)
    text, moved = path.read_text() if path.exists() else "", ""
    if text and not text.endswith("\n"):
        text, _, rest = text.rpartition("\n")
        text = text + "\n" if text else ""
        with path.with_suffix(".partial").open("a") as f:
            f.write(rest + "\n")
        path.write_text(text)
        moved = f"; an incomplete last line of {len(rest)} characters moved to {path.with_suffix('.partial').name}"
    done = {json.loads(line)["seed"] for line in text.splitlines()}
    log(path, f"{'resume' if done else 'start'}, {len(done)} trials done{moved}")
    seeds = [100_000 * k + s for k, _, _ in SCENARIOS.values() for s in range(TRIALS)]
    with multiprocessing.get_context("fork").Pool(3) as pool, path.open("a") as f:
        for record in pool.imap(trial, [seed for seed in seeds if seed not in done]):
            f.write(json.dumps(record) + "\n")
            f.flush()
            done.add(record["seed"])
    log(path, f"end, {len(done)} trials done")


def truth(k, sigma, s):
    """Each model's value of each version and at each share (model, statistic) on each of the ten sets of rows."""
    parts = []
    for c in range(10):
        seed = 110_000 + 1_000 * k + c
        w, m, m0, m1, x = margin(1_000_000, seed, sigma)
        perm = np.random.default_rng([20261115, 4, 0]).permutation(len(w))  # the scores have no ties
        ranked = [resample.Ranked(v, w, m, m0, m1, perm, None, SHARES) for v in scores(seed, x, m1 - m0, s)]
        parts.append(resample.point_values(ranked))
    return np.array(parts)


def summary(path, out):
    records = {r["seed"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    missing = [seed for k, _, _ in SCENARIOS.values() for seed in range(100_000 * k, 100_000 * k + TRIALS)
               if seed not in records]
    if missing:
        sys.exit(f"{path} lacks {len(missing)} trials, the first {missing[0]}; "
                 f"the summary needs all {TRIALS} of each scenario")
    columns = {v: [resample.STATISTICS.index(v)] for v in VERSIONS} | {"top": list(range(8, 8 + len(SHARES)))}
    result = {
        "software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "replicates": REPLICATES, "rows": ROWS, "shares": SHARES, "band": COVERAGE, "scenarios": {},
    }
    for scenario, (k, sigma, s) in SCENARIOS.items():
        trials = [records[100_000 * k + t] for t in range(TRIALS)]
        parts, t = truth(k, sigma, s), [r["seconds"] for r in trials]
        families = {}
        for name, at in columns.items():
            differences = lambda v, at=at: np.array([v[..., a, c] - v[..., b, c] for c in at for a, b in PAIRS]).T
            true, by_part = differences(parts.mean(axis=0)), differences(parts)
            difference, se = (np.array([r[name][key] for r in trials]) for key in ("difference", "se"))
            family = {
                "pairs": [f"{MODELS[a]} - {MODELS[b]}" + (f" at {SHARES[c - 8]}" if name == "top" else "")
                          for c in at for a, b in PAIRS],
                "true differences": list(true),
                "Monte Carlo SE of the true differences": list(by_part.std(axis=0, ddof=1) / np.sqrt(len(by_part))),
                "mean SE / SD of the difference": list(se.mean(axis=0) / difference.std(axis=0, ddof=1)),
                "(mean difference - true difference) / mean SE":
                    list((difference.mean(axis=0) - true) / se.mean(axis=0)),
            }
            for method, key in (("Gaussian value", "c"), ("c*", "c*")):
                c = np.array([r[name][key] for r in trials])[:, None]
                covered = (difference - c * se <= true) & (true <= difference + c * se)
                every = float(covered.all(axis=1).mean())
                family[method] = {
                    "share of trials whose intervals cover every true difference": every,
                    "within band": COVERAGE[0] <= every <= COVERAGE[1],
                    "coverage of each difference": list(covered.mean(axis=0)),
                    "mean c": float(c.mean()),
                    "trials with a difference not covered": [r["seed"] for r, v in zip(trials, covered) if not v.all()],
                }
            family["mean MDD_sim under the Gaussian value / under c*"] = float(np.mean(
                [(r[name]["c"] + 0.84) / (r[name]["c*"] + 0.84) for r in trials]))
            families[name] = family
        result["scenarios"][scenario] = {
            "sigma": sigma, "s": s, "trials": len(trials), "true values": {
                v: {m: [float(x) for x in parts.mean(axis=0)[j, columns[v]]] for j, m in enumerate(MODELS)}
                for v in columns},
            "seconds of the trials, sum and mean": [float(np.sum(t)), float(np.mean(t))],
            "seconds of a family's Gaussian value, mean":
                float(np.mean([r["Gaussian seconds"] for r in trials])) / len(columns),
            "families": families,
        }
    result["Gaussian value kept: its coverage at least that of c* in every family"] = all(
        f["Gaussian value"]["share of trials whose intervals cover every true difference"]
        >= f["c*"]["share of trials whose intervals cover every true difference"]
        for r in result["scenarios"].values() for f in r["families"].values())
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({scenario: {name: {m: f[m]["share of trials whose intervals cover every true difference"]
                                        for m in ("Gaussian value", "c*")} for name, f in r["families"].items()}
                      for scenario, r in result["scenarios"].items()}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
