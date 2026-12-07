"""Models A, B and C (Sections 4 and 5): their settings, a fit through the shared loop, their model files and
their scores. A runs in the authors' environment (Python 3.8.20, torch 1.13.1), B and C in the study's.

    python -m uplift_efin.neural fit A --seed S              final fit of A at seed S
    python -m uplift_efin.neural score A --seed S --rows ROWS --out OUT   scores of A's model file at seed S

ROWS and OUT are .npy files: features in, scores out. B and C run through uplift_efin.run.
"""

import argparse
import hashlib
import json
import pickle

import numpy as np
import torch

from . import authors, common, loop, models

D = 12
# A: tables/criteo/op_hyper_params.yml at the registered commit, as tune_efin.py passes it; the authors ran 256 rows
# per process on 8 processes under DistributedDataParallel.
PUBLISHED = {"rank": 128, "rank2": 128, "batch": loop.rows_per_step(256, 8), "lr": 1e-3, "weight_decay": 1e-3}
# C: the first study's EFIN at A's configuration; A's constraint loss has weight 1.
OURS = {"rank": 128, "batch": PUBLISHED["batch"], "lr": 1e-3, "weight_decay": 1e-3, "alpha": 1.0}


def standardisation(x, on):
    """Training means and standard deviations as uplift_ranking.deep.fit computes them, a deviation of 0 set to 1."""
    if not on:
        return np.zeros(x.shape[1], np.float32), np.ones(x.shape[1], np.float32)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = x.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd == 0] = 1
    return mean, sd


def builder(model, config, x=None, source_dir=None):
    """A function that builds the model; the loop calls it after torch.manual_seed."""
    if model == "A":
        architecture = authors.architecture(source_dir)
        return lambda: models.Authors(architecture, D, config["rank"], config["rank2"])
    if model == "B":
        mean, sd = standardisation(x, config["standardise"]) if x is not None else (None, None)
        return lambda: models.NeuralT(D, config["rank"], mean, sd)
    if model == "C":
        return lambda: models.Ours(D, config["rank"], config["alpha"])
    raise ValueError(f"no neural model {model!r}")


def fit(model, config, seed, train, valid, checkpoint=None, source_dir=None, threads=loop.THREADS):
    """One fit of A, B or C through the shared loop; returns the module and the loop's record."""
    return loop.fit(builder(model, config, train[0], source_dir), train, valid, common.metric, batch=config["batch"],
                    lr=config["lr"], weight_decay=config["weight_decay"], seed=seed, checkpoint=checkpoint, threads=threads)


def value(record):
    """Validation V2* of the weights a fit returns: the restored epoch's, or the last epoch's if none was above 0."""
    return record["history"][record["best_epoch"] - 1] if record["best_epoch"] else record["history"][-1]


def stopping(record):
    return {"epochs": len(record["history"]), "best epoch": record["best_epoch"], "history": record["history"]}


def seconds(record):
    """Training and validation time summed over the epochs, across resumes."""
    return round(sum(map(sum, record["seconds"])), 1)


def frozen_bytes(model, config, seed, module):
    """A model file: the weights as raw bytes with dtype and shape, which numpy 1.24 and 2.5 read alike."""
    state = {k: (str(v.numpy().dtype), list(v.shape), v.numpy().tobytes()) for k, v in module.state_dict().items()}
    return pickle.dumps({"model": model, "config": config, "seed": seed, "state": state}, protocol=4)


def thaw(raw, source_dir=None):
    """The module of a model file, under the torch settings of its fit."""
    saved = pickle.loads(raw)
    torch.set_num_threads(loop.THREADS)
    torch.use_deterministic_algorithms(True)
    module = builder(saved["model"], saved["config"], None, source_dir)()
    state = {k: torch.from_numpy(np.frombuffer(raw_v, dtype).reshape(shape).copy()) for k, (dtype, shape, raw_v) in saved["state"].items()}
    module.load_state_dict(state)
    return module.eval()


def score(module, x):
    with torch.no_grad():
        return module.score(loop.tensor(x))


def final(model, config, seed, versions, repo, source_dir=None):
    """A final fit of Section 5 on the parts of the data step: writes the model file and returns its record."""
    train, valid = common.part("training"), common.part("validation")
    commit = common.ready_to_fit(repo, {"training": train, "validation": valid})
    common.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    common.FROZEN.mkdir(parents=True, exist_ok=True)
    name = f"final {model} {seed} {common.config_hash(config)[:12]} {common.code_hash(model)[:12]}.pt"
    checkpoint = common.CHECKPOINTS / name
    module, record = fit(model, config, seed, train, valid, checkpoint, source_dir)
    raw = frozen_bytes(model, config, seed, module)
    (common.FROZEN / f"{model} {seed}.pkl").write_bytes(raw)
    return {"model": model, "config": config, "seed": seed, "v2": value(record), "stopping": stopping(record),
            "seconds": seconds(record), "peak GiB": common.peak_gib(), "versions": versions, "cpu": common.cpu_model(),
            "threads": loop.THREADS, "commit": commit, "code": common.code_hash(model),
            "sha256": hashlib.sha256(raw).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m uplift_efin.neural")
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("model", choices=("A",))
    parser.add_argument("--seed", type=int, required=True, choices=range(5))
    parser.add_argument("--rows")
    parser.add_argument("--out")
    a = parser.parse_args(argv)
    if (a.action == "score") != (a.rows is not None and a.out is not None):
        parser.error("score takes --rows and --out; fit takes neither")
    found = authors.check()
    if a.action == "fit":
        record = final("A", PUBLISHED, a.seed, found, common.Repository())
        common.append(common.FITS, record)
        print(json.dumps(record))
    else:
        module = thaw((common.FROZEN / f"A {a.seed}.pkl").read_bytes())
        np.save(a.out, score(module, np.load(a.rows)))


if __name__ == "__main__":
    main()
