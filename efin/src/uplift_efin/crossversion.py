"""Outputs of the authors' module on fixed weights and inputs: `write` under one torch, `check` under another.

python -m uplift_efin.crossversion write|check KDD23_EFIN_DIRECTORY FILE.npz
"""

import sys

import numpy as np
import torch

from . import authors

TOLERANCE = 1e-5
OUTPUTS = ["c_logit", "c_prob", "c_tau", "t_logit", "t_prob", "u_tau"]


def outputs(net, x, w, y):
    with torch.no_grad():
        values = [o[:, 0].numpy() for o in net(torch.from_numpy(x), torch.from_numpy(w))]
        loss = float(net.calculate_loss(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(y)))
    return dict(zip(OUTPUTS, values), loss=np.array(loss))


def main(action, directory, path):
    efin = authors.architecture(directory).EFIN
    if action == "write":
        torch.manual_seed(0)
        net = efin(12, 128, 128, False, "elu")
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2000, 12)).astype(np.float32)
        w = (rng.random(2000) < 0.85).astype(np.float32)
        y = (rng.random(2000) < 0.2).astype(np.float32)
        weights = {"weight." + k: v.numpy() for k, v in net.state_dict().items()}
        np.savez(path, x=x, w=w, y=y, torch=torch.__version__, **weights, **outputs(net, x, w, y))
        print(f"wrote {path} under torch {torch.__version__}")
        return 0
    saved = np.load(path)
    net = efin(12, 128, 128, False, "elu")
    net.load_state_dict({k[len("weight."):]: torch.from_numpy(saved[k]) for k in saved.files if k.startswith("weight.")})
    now = outputs(net, saved["x"], saved["w"], saved["y"])
    worst = {k: float(np.abs(now[k] - saved[k]).max()) for k in now}
    print(f"torch {saved['torch']} against {torch.__version__}: largest differences {worst}")
    return 0 if max(worst.values()) <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
