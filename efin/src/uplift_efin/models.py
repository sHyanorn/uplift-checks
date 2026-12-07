"""Models A, B and C of Section 4, each an nn.Module with loss(x, w, y), a mean over the batch's rows, and
score(x), a float64 numpy array, for the shared loop."""

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

CHUNK = 8192  # rows per forward pass when scoring


def chunks(x):
    return (x[i : i + CHUNK] for i in range(0, len(x), CHUNK))


class Authors(nn.Module):
    """A: EFIN(d, rank, rank2, False, "elu") of KDD23_EFIN, its calculate_loss, scored by its output u_tau.

    Its forward pass reads the treatment only for its shape, so scores are computed with w = 0."""

    def __init__(self, architecture, d=12, rank=128, rank2=128):
        super().__init__()
        self.net = architecture.EFIN(d, rank, rank2, False, "elu")

    def loss(self, x, w, y):
        return self.net.calculate_loss(x, w, y)

    def score(self, x):
        return torch.cat([self.net(part, torch.zeros(len(part)))[5][:, 0] for part in chunks(x)]).double().numpy()


def mlp(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.ELU(), nn.Linear(h, h // 2), nn.ELU(), nn.Linear(h // 2, 1))


class NeuralT(nn.Module):
    """B: one network per arm with hidden widths h and h/2, ELU and a logit; binary cross-entropy with logits
    of the row's arm; score sigmoid(logit_1) - sigmoid(logit_0) in float64.

    Inputs are standardised as uplift_ranking.deep.Fitted.inputs does, with the training means and standard
    deviations held as buffers (zeros and ones without standardisation), which AdamW does not change."""

    def __init__(self, d, h, mean=None, sd=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(d) if sd is None else torch.as_tensor(sd, dtype=torch.float32))
        self.control, self.treated = mlp(d, h), mlp(d, h)

    def logits(self, x):
        x = (x - self.mean) / self.sd
        return self.control(x)[:, 0], self.treated(x)[:, 0]

    def loss(self, x, w, y):
        control, treated = self.logits(x)
        return F.binary_cross_entropy_with_logits(torch.where(w > 0, treated, control), y)

    def score(self, x):
        out = [self.logits(part) for part in chunks(x)]
        return np.concatenate([expit(t.double().numpy()) - expit(c.double().numpy()) for c, t in out])


class Ours(nn.Module):
    """C: the first study's EFIN (uplift_ranking.deep.EFIN) with its loss at weight alpha, raw features, scored
    by deep.Fitted.effect."""

    def __init__(self, d=12, h=128, alpha=1.0):
        super().__init__()
        from uplift_ranking import deep

        self.net, self.alpha = deep.EFIN(d, h), alpha

    def loss(self, x, w, y):
        return self.net.loss(x, w, y, self.alpha)

    def score(self, x):
        from uplift_ranking import deep

        d = self.net.scale.shape[0]
        return deep.Fitted(self.net, np.zeros(d, np.float32), np.ones(d, np.float32), 0, []).effect(np.asarray(x))
