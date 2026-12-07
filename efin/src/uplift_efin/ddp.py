"""Model A's optimiser step as the authors run it (tune_efin.py: DistributedDataParallel with
find_unused_parameters=True around calculate_loss, AdamW) in `world` gloo processes of `per_process` rows,
against one process of loop.rows_per_step(per_process, world) rows.

In float64: in float32 the gradients of att_embed_1 and t_rep, which are zero in exact arithmetic (they add
the same value to every feature's attention logit before the softmax), are round-off, and AdamW turns
round-off of either sign into steps of up to the learning rate, so the two runs part by up to 1.2e-5 after
3 steps without any difference in what they compute."""

import os

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from . import authors, loop

LR, WEIGHT_DECAY = 1e-3, 1e-3


class Wrapper(nn.Module):
    """tune_efin.py's WrapperModel: the forward pass returns calculate_loss."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, w, y):
        return self.model.calculate_loss(x, w, y)


def blocks(steps, rows):
    """The rows of each step, in the shuffled order of one epoch."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(steps):
        x = rng.normal(size=(rows, 12))
        w = (rng.random(rows) < 0.85).astype(np.float64)
        y = (rng.random(rows) < 0.2).astype(np.float64)
        out.append([torch.from_numpy(a) for a in (x, w, y)])
    return out


def build(directory, widths):
    torch.manual_seed(0)
    return authors.architecture(directory).EFIN(12, widths, widths, False, "elu").double()


def worker(index, world, directory, init, out, per_process, steps, widths):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=index, world_size=world)
    net = build(directory, widths)
    model = nn.parallel.DistributedDataParallel(Wrapper(net), find_unused_parameters=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    for x, w, y in blocks(steps, per_process * world):
        rows = slice(index, None, world)  # DistributedSampler deals a shuffled epoch out to the processes in turn
        loss = model(x[rows], w[rows], y[rows])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    if index == 0:
        torch.save(net.state_dict(), out)
    dist.destroy_process_group()


def single(directory, world, per_process, steps, widths):
    torch.set_num_threads(1)
    net = build(directory, widths)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = loop.rows_per_step(per_process, world)
    for x, w, y in blocks(steps, per_process * world):
        loss = net.calculate_loss(x[:n], w[:n], y[:n])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return net.state_dict()


def differences(directory, scratch, world=2, per_process=64, steps=3, widths=128):
    """Largest absolute difference per parameter after `steps` steps."""
    out = os.path.join(scratch, "ddp.pt")
    torch.multiprocessing.spawn(worker, nprocs=world, args=(
        world, str(directory), os.path.join(scratch, "init"), out, per_process, steps, widths))
    ddp, one = torch.load(out), single(directory, world, per_process, steps, widths)
    return {name: float((ddp[name] - one[name]).abs().max()) for name in one}
