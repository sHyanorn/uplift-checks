"""The search of B and D (Section 5): 40 configurations drawn from each grid and fitted at seed 0, one record per
trial in efin/records/trials.jsonl, and the selection, which reads only the committed records."""

import math
import time

import numpy as np
from uplift_ranking import learners, tuning, versions
from uplift_ranking.learners import Split

from . import common, loop, neural

GRIDS = {"B": "TARNet", "D": "T"}  # the first registration's deep grid without alpha, and its LightGBM grid
SIZES = {"B": 480, "D": 360}
DRAWS = {"B": 1, "D": 3}
BUDGET = 40
FIELDS = ("model", "config", "seed", "v2", "stopping", "seconds", "peak GiB", "versions", "cpu", "threads", "commit",
          "code")


def grid(model):
    configs = tuning.grid(GRIDS[model])
    assert len(configs) == SIZES[model]
    return configs


def drawn(model):
    """The configuration indices of the search: numpy.random.default_rng([20261207, 2, i]).choice(size, 40)."""
    rng = np.random.default_rng([20261207, 2, DRAWS[model]])
    return [int(i) for i in rng.choice(SIZES[model], BUDGET, replace=False)]


def validation_value(score, valid):
    """V2 of a score on the validation rows; NaN if the score has a non-finite value."""
    return common.metric(valid[2], score, valid[1]) if np.isfinite(score).all() else math.nan


def fit_d(config, seed, train, valid):
    """D: the first study's LightGBM T-learner with the configuration's settings and LightGBM's seed."""
    return learners.fit("T", Split(*train), Split(*valid), config, seed, cross_fitted_e=False)


def trial(model, index, train, valid, commit, seed=0):
    """Fit configuration `index` of the model at seed 0 and return its record. The trials of a model run in one
    process, so its peak memory is that of the search process up to the trial's end, an upper bound."""
    config = grid(model)[index]
    if model == "B":
        common.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
        _, record = neural.fit("B", config, seed, train, valid, checkpoint(index))
        v2, stopping, seconds = neural.value(record), neural.stopping(record), neural.seconds(record)
    else:
        start = time.perf_counter()
        fitted = fit_d(config, seed, train, valid)
        v2, stopping = validation_value(fitted.effect(valid[0]), valid), fitted.trees
        seconds = round(time.perf_counter() - start, 1)
    return dict(zip(FIELDS, (model, index, seed, v2, stopping, seconds, common.peak_gib(), versions.check(),
                             common.cpu_model(), loop.THREADS if model == "B" else learners.THREADS, commit,
                             common.code_hash(model))))


def checkpoint(index):
    """B's trial checkpoint; it is removed once the trial's record is written, so a repeated trial fits again."""
    return common.CHECKPOINTS / f"search B {index} {common.code_hash('B')[:12]}.pt"


def usable(records, model):
    """First record of each seed-0 trial of the model written with the current fitting code."""
    code, first = common.code_hash(model), {}
    for r in records:
        if r["model"] == model and r["seed"] == 0 and r["code"] == code:
            first.setdefault(r["config"], r)
    return first


def pending(records, model):
    done = usable(records, model)
    return [i for i in drawn(model) if i not in done]


def disagreements(records, model):
    """Later records of a trial whose validation value differs from its first record."""
    first = usable(records, model)
    code = common.code_hash(model)
    return [r for r in records if r["model"] == model and r["seed"] == 0 and r["code"] == code
            and r is not first[r["config"]] and r["v2"] != first[r["config"]]["v2"]]


def select(records, model):
    """The drawn configuration with the highest validation V2*, ties to the smaller index; NaN is never selected."""
    if pending(records, model):
        raise ValueError(f"{model}: trials without a record: {pending(records, model)}")
    trials = usable(records, model)
    finite = [(r["v2"], -i) for i, r in trials.items() if i in drawn(model) and math.isfinite(r["v2"])]
    if not finite:
        raise ValueError(f"{model}: no trial with a finite validation value")
    return -max(finite)[1]


def run(model, repo):
    """Fit the drawn configurations without a committed record, appending each record as it finishes."""
    versions.check()
    train, valid = common.part("training"), common.part("validation")
    commit = common.ready_to_fit(repo, {"training": train, "validation": valid})
    written = common.lines(common.TRIALS.read_text()) if common.TRIALS.exists() else []
    for index in pending(written, model):
        record = trial(model, index, train, valid, commit)
        common.append(common.TRIALS, record)
        if model == "B":
            checkpoint(index).unlink()
        print(f"{model} {index}: validation V2 {record['v2']!r}, {record['seconds']} s", flush=True)
