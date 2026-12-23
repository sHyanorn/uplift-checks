"""The coverage check of DECISIONS.md D025, run after the commit that holds it.

    python simulation/treat.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/treat.py summary TRIALS.jsonl RECORD.json

Each trial compares three models at the top shares 0.1, 0.3, 0.5, 0.7 and 0.9 with treating nobody and treating
everybody, on 20,000 rows of one of four worlds: a visit or a revenue as the outcome, and a treatment that raises the rate
of visits and purchases or changes nothing, so that treating anyone costs more than it earns. world() draws the rows and
scores() the models' scores. compare() runs without outcome predictions, so the scores of the top shares are IPW scores,
with 500 replicates and seed the trial's data seed; each trial's treated share is every row's propensity, which gives the
values of a run without one and skips the share test of D014, as in check.py, top.py and margin.py. A model's true value at
a share is the mean of its values on ten sets of 1,000,000 rows, each the mean over the rows of the true effect times 1 for
the rows with the highest scores, 0 for the others, less the cost.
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
from uplift_compare.example import expit

ROWS, TRIALS, REPLICATES = 20_000, 1000, 500
SHARES = (0.1, 0.3, 0.5, 0.7, 0.9)
COVERAGE = (0.93, 0.97)
MODELS = ("m0", "m1", "m2")
# world: outcome, whether the treatment works, cost of a treated row, noise SDs of the first two models' scores.
# Trial t of world k has the data seed 100,000 (k + 3) + t, and set c of its true values 100,000 (k + 3) + 50,000 + c.
WORLDS = {"visit, effect": ("visit", True, 0.03, (0.02, 0.08)), "visit, no effect": ("visit", False, 0.03, (0.02, 0.08)),
          "revenue, effect": ("revenue", True, 0.2, (0.2, 0.8)), "revenue, no effect": ("revenue", False, 0.2, (0.2, 0.8))}
AGAINST = [(m, b, k) for m in range(3) for b in ("nobody", "everybody") for k in range(len(SHARES))]
PAIRS = [(a, b, k) for k in range(len(SHARES)) for a, b in ((0, 1), (0, 2), (1, 2))]


def world(n, seed, outcome):
    """Features, treatment, the rate of a visit or purchase without treatment, its rise if the treatment works, the value
    of a visit (1) or of each row's purchase, its mean given the features, and the draw that decides the outcome."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    w = (rng.random(n) < 0.5).astype(np.int64)
    p0 = expit((-2.3 if outcome == "visit" else -4.1) + 0.8 * x[:, 0] - 0.5 * x[:, 1])
    rise = np.minimum(p0 * 0.8 * expit(2 * x[:, 2]), 1 - p0)
    if outcome == "visit":
        value = mean = np.ones(n)
    else:  # a purchase is lognormal with a median of 20 at x3 = 0
        value, mean = 20 * np.exp(0.5 * x[:, 3] + rng.normal(size=n)), 20 * np.exp(0.5 * x[:, 3] + 0.5)
    return x, w, p0, rise, value, mean, rng.random(n)


def scores(seed, x, gain, noise):
    """The gain of a treatment that works plus noise, the same with more noise, and the feature that drives the outcome."""
    z = [np.random.default_rng([seed, 3, j]).normal(size=len(x)) for j in range(3)]
    return [gain + noise[0] * z[0], gain + noise[1] * z[1], x[:, 0] + 0.1 * z[2]]


def short(values):
    return [float(f"{v:.7g}") for v in values]


def trial(job):
    name, seed = job
    outcome, works, cost, noise = WORLDS[name]
    x, w, p0, rise, value, mean, u = world(ROWS, seed, outcome)
    y = value * (u < p0 + works * rise * w)
    data = pd.DataFrame({"w": w, "y": y, "e": w.mean()} | dict(zip(MODELS, scores(seed, x, rise * mean, noise))))
    top = compare(data, "w", "y", {m: m for m in MODELS}, replicates=REPLICATES, seed=seed, propensity="e", primary="V3",
                  top=SHARES, cost=cost)["top"]
    family = lambda f: {"c": f["c"], "difference": short(p["difference"] for p in f["pairs"]), "se": short(p["se"] for p in f["pairs"])}
    against = top["against"] | {"pairs": top["against"]["pairs"][:len(AGAINST)]}  # without everybody against nobody, the row that D030 added
    return {"world": name, "seed": seed, "zeros": float(np.mean(y == 0)), "against": family(against), "pairs": family(top)}


def jobs():
    return [(name, 100_000 * (k + 3) + t) for k, name in enumerate(WORLDS) for t in range(TRIALS)]


def log(path, text):
    line = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}"
    with Path(path).with_suffix(".log").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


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
        for record in pool.imap(trial, [job for job in jobs() if job[1] not in done]):
            f.write(json.dumps(record) + "\n")
            f.flush()
            done.add(record["seed"])
    log(path, f"end, {len(done)} trials done")


def true_values(name, seed, n):
    """The true value less the cost of treating each model's top shares, then everybody, over n rows: (model, share or
    everybody)."""
    outcome, works, cost, noise = WORLDS[name]
    x, _, _, rise, _, mean, _ = world(n, seed, outcome)
    effect, values = works * rise * mean, []
    for score in scores(seed, x, rise * mean, noise):
        ranked = effect[np.argsort(-score)]
        values.append([ranked[: round(s * n)].sum() / n - cost * s for s in SHARES] + [effect.mean() - cost])
    return np.array(values)


def against(v):
    return np.array([v[..., m, k] - (v[..., m, -1] if b == "everybody" else 0) for m, b, k in AGAINST]).T


def between(v):
    return np.array([v[..., a, k] - v[..., b, k] for a, b, k in PAIRS]).T


def summary(path, out):
    records = {r["seed"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    missing = [seed for _, seed in jobs() if seed not in records]
    if missing:
        sys.exit(f"{path} lacks {len(missing)} trials, the first {missing[0]}; the summary needs all {TRIALS} of each world")
    result = {"software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                           "python": sys.version.split()[0]},
              "rows": ROWS, "trials": TRIALS, "replicates": REPLICATES, "shares": SHARES, "band": COVERAGE, "worlds": {}}
    for i, name in enumerate(WORLDS):
        trials = [records[seed] for world_name, seed in jobs() if world_name == name]
        sets = np.array([true_values(name, 100_000 * (i + 3) + 50_000 + c, 1_000_000) for c in range(10)])
        families = {}
        for key, contrast, labels in (("against", against, [f"{MODELS[m]} - {b} at {SHARES[k]}" for m, b, k in AGAINST]),
                                      ("pairs", between, [f"{MODELS[a]} - {MODELS[b]} at {SHARES[k]}" for a, b, k in PAIRS])):
            true, by_set = contrast(sets.mean(axis=0)), contrast(sets)
            difference, se = (np.array([r[key][field] for r in trials]) for field in ("difference", "se"))
            c = np.array([r[key]["c"] for r in trials])[:, None]
            low, high = difference - c * se, difference + c * se
            covered = (low <= true) & (true <= high)
            wrong = ((low > 0) & (true <= 0)) | ((high < 0) & (true >= 0))
            families[key] = {
                "share of trials whose intervals cover every true difference": float(covered.all(axis=1).mean()),
                "share of trials with a difference separated on the wrong side of 0": float(wrong.any(axis=1).mean()),
                "coverage of each difference": dict(zip(labels, covered.mean(axis=0).tolist())),
                "true differences": true.tolist(),
                "Monte Carlo SE of the true differences": (by_set.std(axis=0, ddof=1) / np.sqrt(len(by_set))).tolist(),
                "mean SE / SD of the difference": (se.mean(axis=0) / difference.std(axis=0, ddof=1)).tolist(),
                "(mean difference - true difference) / mean SE": ((difference.mean(axis=0) - true) / se.mean(axis=0)).tolist(),
                "mean c*": float(c.mean()),
                "trials with a difference not covered": [r["seed"] for r, v in zip(trials, covered) if not v.all()]}
        coverage = families["against"]["share of trials whose intervals cover every true difference"]
        nobody = [p for p, (_, b, _) in enumerate(AGAINST) if b == "nobody"]
        best = np.array([r["against"]["difference"] for r in trials])[:, nobody].max(axis=1)
        result["worlds"][name] = {
            "within band": COVERAGE[0] <= coverage <= COVERAGE[1],
            "mean share of zeros in the outcome": float(np.mean([r["zeros"] for r in trials])),
            "true values": {m: sets.mean(axis=0)[j].tolist() for j, m in enumerate(MODELS)},
            "share of trials whose largest point value of a share is above 0": float((best > 0).mean()),
            "families": families}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    for name, r in result["worlds"].items():
        f = r["families"]
        print(f"{name}: against nobody and everybody {f['against']['share of trials whose intervals cover every true difference']}"
              f" ({'within' if r['within band'] else 'outside'} the band), pairs "
              f"{f['pairs']['share of trials whose intervals cover every true difference']}, wrong side "
              f"{f['against']['share of trials with a difference separated on the wrong side of 0']}, best point value above 0 "
              f"{r['share of trials whose largest point value of a share is above 0']}, zeros {r['mean share of zeros in the outcome']:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
