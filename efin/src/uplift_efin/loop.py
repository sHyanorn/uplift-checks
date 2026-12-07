"""The training loop of models A, B and C: AdamW, a seeded batch order, validation Qini after each epoch,
a stop after 6 epochs without a higher value, the best epoch's weights restored, and a checkpoint after
every epoch from which an interrupted fit resumes bitwise.

It runs under torch 1.13.1 on Python 3.8 (model A) and torch 2.15.0 on Python 3.13 (B and C). A model is an
nn.Module with `loss(x, w, y)`, a mean over the batch's rows, and `score(x)`, a float64 numpy array.
"""

import copy
import os
import time

import numpy as np
import torch

MAX_EPOCHS = 20
PATIENCE = 6  # KDD23_EFIN tune_efin.py stops when result_early_stop > 5
FLOOR = 0.0  # tune_efin.py starts best_valid_metric at 0: a value counts as higher only above it
THREADS = 4


def rows_per_step(per_process, processes):
    """Rows per step of one process that stands for `processes` DDP processes of `per_process` rows each:
    DDP averages the processes' gradients of their batch means, which is the gradient of the mean over all."""
    return per_process * processes


def batch_order(seed):
    """The generator of a fit's batch order, a stream apart from torch's global one that draws the weights."""
    state = np.random.SeedSequence([20261207, 6, seed]).generate_state(1, np.uint64)[0]
    return torch.Generator().manual_seed(int(state))


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def fit(build, train, valid, metric, *, batch, lr, weight_decay, seed, checkpoint=None,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, threads=THREADS):
    """Fit `build()` on train = (x, w, y) and select its epoch by metric(y, score, w) on valid = (x, w, y).

    Returns the model with the best epoch's weights and the fit's record. With `checkpoint`, the state after
    each epoch is written there, and a fit that finds it continues from it."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = build()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    order = batch_order(seed)
    key = {"batch": batch, "lr": lr, "weight_decay": weight_decay, "seed": seed, "patience": patience,
           "threads": threads, "rows": len(train[0])}
    record = {"history": [], "best_epoch": 0, "best_value": FLOOR, "seconds": []}
    best = None
    if checkpoint is not None and os.path.exists(checkpoint):
        saved = torch.load(checkpoint)
        if saved["key"] != key:
            raise ValueError(f"checkpoint {checkpoint} is of {saved['key']}, this fit is {key}")
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        order.set_state(saved["order"])
        record, best = saved["record"], saved["best"]
    x, w, y = (tensor(a) for a in train)
    valid_x = tensor(valid[0])
    while len(record["history"]) < max_epochs and len(record["history"]) - record["best_epoch"] < patience:
        start = time.perf_counter()
        model.train()
        for rows in torch.randperm(len(x), generator=order).split(batch):
            optimiser.zero_grad()
            model.loss(x[rows], w[rows], y[rows]).backward()
            optimiser.step()
        trained = time.perf_counter()
        model.eval()
        with torch.no_grad():
            score = model.score(valid_x)
        value = float(metric(valid[2], score, valid[1])) if np.isfinite(score).all() else float("nan")
        record["history"].append(value)
        if value > record["best_value"]:  # a NaN is never higher
            record["best_value"], record["best_epoch"] = value, len(record["history"])
            best = copy.deepcopy(model.state_dict())
        record["seconds"].append([trained - start, time.perf_counter() - trained])
        if checkpoint is not None:
            save(checkpoint, {"key": key, "model": model.state_dict(), "optimiser": optimiser.state_dict(),
                              "order": order.get_state(), "record": record, "best": best})
    if best is not None:  # no value above FLOOR: the last weights stay, and the fit is reported as such
        model.load_state_dict(best)
    return model, record


def save(path, state):
    """Write to a temporary file and rename it, so that a kill leaves the previous checkpoint whole."""
    temporary = f"{path}.part"
    torch.save(state, temporary)
    os.replace(temporary, path)
