"""How far the estimate of the share that the answer names lies above what the same share comes to on all rows of a real test (DECISIONS.md D059).

    python -I simulation/criteo.py fit criteo-research-uplift-v2.1.csv.gz PAIR ROWS.npz   # the file of ranking/src/uplift_ranking/data.py
    python -I simulation/criteo.py run ROWS.npz TRIALS.jsonl                         # appends the samples not yet in the file, logs to TRIALS.log
    python -I simulation/criteo.py time ROWS.npz TIME.json                           # the command on all rows: its seconds, its memory, its stops
    python -I simulation/criteo.py made [DECIMALS] TIME.json   # the time and the memory on as many made-up rows, with scores of so many decimals or all
    python -I simulation/criteo.py summary ROWS.npz TRIALS.jsonl RECORD.json

The rows are those of Criteo's test, with a visit as the outcome, that neither study here has in its test set. A tenth of them, by a hash of the
features, are for training, and the others get the scores. Each of the PAIRS is a T-learner and an S-learner. Each sample holds PEOPLE of these, and treating a person costs COST
visits. The value of a share on all rows is an estimate too, by the same formula as in a sample. The data are licensed under CC BY-NC-SA 4.0
and stay outside the repository, as do ROWS.npz and what is made from it but for the numbers of the records.
"""

import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "ranking/src")]  # with -I Python leaves out the folder of the script

import numpy as np
import pandas as pd
import runs
from uplift_ranking import roles

from uplift_compare import compare, draws
from uplift_compare.answer import decide
from uplift_compare.resample import deciles

SEED, SAMPLES, PEOPLE, REPLICATES = 470_000_000, 200, 20_000, 200
MODELS, SHARES, COST = ("T", "S"), (0.1, 0.3, 0.5, 0.7, 0.9), 0.005
FEATURES, TRAIN = [f"f{j}" for j in range(12)], 0.1
# the classifier of both learners, the part of all rows that it is trained on, and the first seed of the samples
PAIRS = {"boosting": ("boosting", TRAIN, SEED), "boosting, a hundredth": ("boosting", TRAIN / 10, SEED + 10_000), "logistic": ("logistic", TRAIN, SEED + 20_000)}
ROLES, KEPT = {roles.TEST: 4_195_534, roles.VALIDATION: 1_398_844, roles.TRAINING: 8_385_214}, json.loads((HERE.parents[1] / "efin/records/counts.json").read_text())["n"]


def unread(frame):
    """Which rows are in no test set of the two studies. That of the second is a random fifth of the distinct rows outside the first one's, and a
    row that repeats one of them is left out with it, so that who stays does not depend on the treatment or the outcome."""
    role = roles.roles(frame[FEATURES].to_numpy(np.float32), "criteo")
    if {r: int((role == r).sum()) for r in ROLES} != ROLES:
        sys.exit("the roles are not those of the first study")
    outside = np.flatnonzero(role != roles.TEST)
    distinct, first = pd.factorize(pd.util.hash_pandas_object(frame.iloc[outside], index=False))
    if len(first) != KEPT:
        sys.exit(f"{len(first)} distinct rows, where the second study has {KEPT}")
    place = np.arange(KEPT)
    np.random.seed(0)
    np.random.shuffle(place)
    test = np.zeros(KEPT, dtype=bool)
    test[place[int(0.8 * KEPT):]] = True
    return outside[~test[distinct]]


def fit(path, pair, out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    kind, part, seed = PAIRS[pair]
    classifier = {"boosting": lambda: HistGradientBoostingClassifier(random_state=0), "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression())}[kind]
    frame = pd.read_csv(path)
    frame = frame.iloc[unread(frame)]
    x, w, y = frame[FEATURES].to_numpy(np.float32), frame["treatment"].to_numpy(np.int64), frame["visit"].to_numpy(np.int64)
    u = roles.unit_hash(x, SEED)
    train, test = u < part, u >= TRAIN
    model = lambda x, y: classifier().fit(x, y).predict_proba
    treated, control = (model(x[train & (w == arm)], y[train & (w == arm)]) for arm in (1, 0))
    both, x_test = model(np.c_[x, w][train], y[train]), x[test]
    arm = lambda value: np.c_[x_test, np.full(len(x_test), value)]
    np.savez(out, seed=seed, w=w[test], y=y[test], T=(treated(x_test) - control(x_test))[:, 1], S=(both(arm(1)) - both(arm(0)))[:, 1], trained=train.sum())


def trial(job):
    """The share that the answer names in a sample, with its estimate and its interval against nobody."""
    seed = FIRST + job[0]
    rows = np.random.default_rng(seed).choice(len(ROWS), PEOPLE, replace=False)
    try:
        out = compare(ROWS.iloc[rows], "w", "y", {m: m for m in MODELS}, replicates=REPLICATES, seed=seed, primary="V3", top=SHARES, cost=COST)
    except ValueError as error:
        if "the treated share differs" not in str(error):
            raise
        return {"says": "stopped"}
    kind, row = decide(out)
    return {"says": kind} | ({"plan": [row["a"], row["share"]], **{k: row[k] for k in ("difference", "low", "high")}} if kind == "share" else {})


def made(decimals=None):
    """As many rows as `fit` leaves, made up, with about their treated share and their visits. The scores differ in every row, or have `decimals`."""
    rng, n = np.random.default_rng(SEED + 30_000), 7_045_770
    x, first, second = rng.normal(size=(3, n))
    w, scores = (rng.random(n) < 0.85).astype(int), {"T": x + first, "S": x + second}
    y = (rng.random(n) < 0.042 * np.exp(0.5 * x - 0.125) * (1 + 0.1 * w)).astype(int)
    return pd.DataFrame({"w": w, "y": y} | {m: s if decimals is None else s.round(decimals) for m, s in scores.items()})


def timed(stops=True):
    """Runs the command on all rows as a user would, with the treated share of each pair of deciles as the strata, as in Criteo's test it differs with
    the scores. With `stops` it runs before without a word on the treatment and with one probability for every row, which stop it. The last run is timed."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "rows.csv")
        ROWS.assign(part=10 * deciles(ROWS["T"].to_numpy()) + deciles(ROWS["S"].to_numpy()), e=0.85).to_csv(path, index=False)
        words = [path, "--treatment", "w", "--outcome", "y", *(x for m in MODELS for x in ("--model", f"{m}={m}")), "--primary", "V3",
                 *(x for s in SHARES for x in ("--top", str(s))), "--cost", str(COST), "--replicates", str(REPLICATES)]
        command = lambda *more: subprocess.run([Path(sys.executable).with_name("uplift-compare"), *words, *more], capture_output=True, text=True, check=False)
        stops = {name: command(*more).stderr.splitlines()[-1] for name, more in (("no option", []), ("0.85 in every row", ["--propensity", "e"])) if stops}
        start = time.perf_counter()
        done = command("--strata", "part")
        seconds = time.perf_counter() - start
    return {"made": runs.made(), "rows": len(ROWS), "different scores": {m: ROWS[m].nunique() for m in MODELS}, "replicates": REPLICATES, "seconds": round(seconds), "peak GB": round(resource.getrusage(
        resource.RUSAGE_CHILDREN).ru_maxrss * 1024 / 1e9, 2), "said on standard error": done.stderr.splitlines(), "answer": done.stdout.split("Answer (")[1].splitlines()[1:]} | ({"stops": stops} if stops else {})


def write(out, result):
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def summary(path, out):
    made, records = runs.summarised(path, [(t,) for t in range(SAMPLES)])
    w, y = ROWS["w"].to_numpy(), ROWS["y"].to_numpy(float)
    none, whole = np.zeros(len(w)), np.full(len(w), w.mean())
    values = draws.share_values([draws.Placed(ROWS[m].to_numpy()) for m in MODELS], SHARES, y, none, none, w, whole)
    value = {(m, s): float(values[i, k] - COST * s) for i, m in enumerate(MODELS) for k, s in enumerate(SHARES)}
    named = [r for r in records if r["says"] == "share"]
    all_rows = [value[tuple(r["plan"])] for r in named]
    estimate, true = float(np.mean([r["difference"] for r in named])), float(np.mean(all_rows))
    result = {"made": made, "pair": next(pair for pair, (*_, seed) in PAIRS.items() if seed == FIRST), "rows": len(w), "trained on": TRAINED, "treated": float(w.mean()), "visits": float(y.mean()), "samples": SAMPLES, "people": PEOPLE,
              "says": {k: sum(r["says"] == k for r in records) for k in ("share", "everybody", "nobody", "open", "stopped")},
              "mean estimate": estimate, "mean on all rows": true, "estimate over that on all rows": estimate / true,
              "intervals that hold it": sum(r["low"] <= x <= r["high"] for r, x in zip(named, all_rows)),
              "on all rows": {f"{m} {s:g}": x for (m, s), x in value.items()}, "everybody on all rows": float(values[0, -1] - COST)}
    write(out, result)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(*sys.argv[2:])
    elif sys.argv[1] == "made":
        ROWS = made(*map(int, sys.argv[2:-1]))  # each in a process of its own, whose children have one peak
        write(sys.argv[-1], timed(stops=False))
    else:
        with np.load(sys.argv[2]) as saved:
            FIRST, TRAINED, ROWS = int(saved["seed"]), int(saved["trained"]), pd.DataFrame({name: saved[name] for name in ("w", "y", *MODELS)})
        if sys.argv[1] == "run":
            runs.run(sys.argv[3], trial, [(t,) for t in range(SAMPLES)])
        elif sys.argv[1] == "time":
            write(sys.argv[3], timed())
        else:
            summary(*sys.argv[3:])
