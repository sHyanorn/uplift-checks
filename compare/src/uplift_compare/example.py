"""A synthetic randomised trial with three models' scores, to try the command on:

    python -m uplift_compare.example example.csv [--rows N] [--seed S]

Columns: w (treatment), y (outcome), mu0 and mu1 (true outcome probabilities), three score columns per
model, one per training seed: a0-a2 (the true effect plus a little noise), b0-b2 (plus more noise) and
c0-c2 (a feature that drives the outcome but not the effect), and constant (0 in every row, the scores of
a model that ranks at random).
"""

import argparse

import numpy as np
import pandas as pd


def expit(x):
    return 1 / (1 + np.exp(-x))


def rct(n, seed, d=6, treated=0.5, base=-1.0):
    """Randomised trial: the outcome depends on x0 and x1, the effect on x2 (and its sign on x3).

    As `rct` in ranking/src/uplift_ranking/synthetic.py, without selective treatment and with float64 features."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    mu0 = expit(base + 0.8 * x[:, 0] - 0.5 * x[:, 1])
    tau = 0.25 * expit(2.0 * x[:, 2]) - 0.05 * (x[:, 3] > 1.5)
    mu1 = np.clip(mu0 + tau, 0.0, 1.0)
    w = (rng.random(n) < treated).astype(np.int64)
    y = (rng.random(n) < np.where(w == 1, mu1, mu0)).astype(np.int64)
    return x, w, y, mu0, mu1


def example(rows=20_000, seed=0):
    x, w, y, mu0, mu1 = rct(rows, seed)
    rng = np.random.default_rng([seed, 1])
    data = {"w": w, "y": y, "mu0": mu0, "mu1": mu1}
    for s in range(3):
        data[f"a{s}"] = mu1 - mu0 + 0.03 * rng.normal(size=rows)
        data[f"b{s}"] = mu1 - mu0 + 0.10 * rng.normal(size=rows)
        data[f"c{s}"] = x[:, 0] + 0.10 * rng.normal(size=rows)
    data["constant"] = 0
    return pd.DataFrame(data)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m uplift_compare.example", description=__doc__.splitlines()[0])
    parser.add_argument("path", help="CSV file to write")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    example(args.rows, args.seed).to_csv(args.path, index=False)


if __name__ == "__main__":
    main()
