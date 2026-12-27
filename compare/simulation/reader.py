"""How often some verdict of the table of the shares is wrong where every true difference is 0, in ten designs of a reader, eight with a purchase of
0 or 1 as the outcome and two with an amount: with the rule of three treated people and without it.

    OPENBLAS_NUM_THREADS=1 python reader.py run 4   # 1,000 trials of each design on 4 processes, the purchases first, into reader.jsonl
    python reader.py table

Treating a person earns exactly what it costs, or nothing at no cost. Trial t of design i has the seed 920,000,000 + 100,000 i + t, for its data and
for compare(). compare() draws the treatments 1,000 times (20 half-samples x 50; the table of the shares uses the half-samples for nothing else).
It runs without the rule, and the rule then takes the verdicts that fewer than 3 treated buyers, or customers who buy, decide."""
import json
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd

from uplift_compare import compare, draws

SHARES, MODELS, TRIALS = (0.1, 0.3, 0.5, 0.7, 0.9), ("base", "noise", "mixed"), 1000
# people, part treated, part of the control people who buy, how many times as many treated ones do, log-SD of an amount given the person or None
# for a purchase of 0 or 1, and the option of the command
CELLS = {
    17: (6000, .5, .03, 1.5, None, ""), 18: (20000, .1, .03, 1.5, None, ""), 19: (6000, .2, .03, 3, None, ""), 20: (3000, .5, .03, 3, None, ""),
    25: (6000, .2, .03, 1.5, None, "strata"), 26: (6000, .2, .03, 1.5, None, "propensity"), 27: (9000, .2, .03, 1.5, None, "group"),
    30: (20000, .1, .03, 1, None, ""), 8: (6000, .2, .03, 2, 1, ""), 14: (6000, .5, .03, 1.5, 1.5, "")}


def test(cell, seed):
    """The data of a test, the cost of a treated person, and the options of compare()."""
    (n, treated, buy, times, sd, option), rng = cell, np.random.default_rng([seed, 77])
    x, person = rng.normal(size=(n, 3)), np.arange(n)
    if option == "group":  # customers with 1 to 5 rows, who share features, treatment and scores
        person = np.repeat(np.arange(n), rng.integers(1, 6, n))[:n]
        x = x[person]
    p0 = np.minimum(buy * np.exp(0.6 * x[:, 0] - 0.18), 0.5)
    mean = np.ones(n) if sd is None else 20 * np.exp(0.4 * x[:, 2] + sd**2 / 2)  # of a purchase of this person
    cost = buy * (times - 1) * (1 if sd is None else 20 * np.exp(0.08 + sd**2 / 2))
    chance, columns, options = np.full(n, treated), {}, {}
    if option == "strata":
        week = rng.integers(0, 4, n)
        chance, p0 = treated * np.array([0.4, 0.8, 1.2, 1.6])[week], np.minimum(p0 * np.array([0.6, 0.9, 1.1, 1.4])[week], 0.5)
        columns, options = {"week": week}, {"strata": "week"}
    elif option == "propensity":
        chance = np.clip(1 / (1 + np.exp(-np.log(treated / (1 - treated)) - 0.7 * x[:, 0])), 0.01, 0.99)
        columns, options = {"e": chance}, {"propensity": "e"}
    elif option == "group":
        columns, options = {"person": person}, {"group": "person"}
    w = (rng.random(n)[person] < chance).astype(int)
    amount = 1 if sd is None else 20 * np.exp(0.4 * x[:, 2] + sd * rng.normal(size=n))
    y = amount * (rng.random(n) < np.minimum(p0 + w * cost / mean, 1))  # each person earns the cost, by buying more often
    scores = {"base": x[:, 0] + 0.3 * rng.normal(size=n), "noise": rng.normal(size=n), "mixed": x[:, 1] + 0.5 * x[:, 0]}
    first = np.unique(person, return_index=True)[1][np.unique(person, return_inverse=True)[1]]
    return pd.DataFrame({"w": w, "y": y} | {m: s[first] for m, s in scores.items()} | columns), float(cost), options


def trial(job):
    """Whether some verdict of the table is wrong with the rule and without it."""
    i, t = job
    seed = 920_000_000 + 100_000 * i + t
    data, cost, options = test(CELLS[i], seed)
    draws.TREATED, draws.DRAWS = 0, 50
    try:
        out = compare(data, "w", "y", {m: m for m in MODELS}, replicates=20, seed=seed, primary="V3", top=SHARES, cost=cost, **options)
    except ValueError as error:  # the test of D014, or a half-sample without a purchase
        return {"job": job, "stopped": str(error)[:60]}
    buyer, person = ((data["w"] == 1) & (data["y"] > 0)).to_numpy(), data.get("person", pd.Series(range(len(data)))).to_numpy()
    behind = []  # the treated buyers who decide each verdict
    for p in out["top"]["against"]["pairs"]:
        if p["separated"]:
            part = np.ones(len(data)) if p["a"] == "everybody" else draws.Placed(data[p["a"]].to_numpy()).part(p["share"])
            behind.append(len(np.unique(person[buyer & ((1 - part if p["b"] == "everybody" else part) != 0)])))
    return {"job": job, "with": max(behind, default=0) >= 3, "without": bool(behind)}


def main(path="reader.jsonl"):
    lines = [line for line in open(path) if line.endswith("\n")] if os.path.exists(path) else []  # noqa: SIM115
    records = {tuple(r["job"]): r for r in map(json.loads, lines)}
    if sys.argv[1] == "run":
        with multiprocessing.get_context("fork").Pool(int(sys.argv[2])) as pool, open(path, "w") as f:
            f.writelines(lines)
            for r in pool.imap_unordered(trial, [(i, t) for i in CELLS for t in range(TRIALS) if (i, t) not in records], chunksize=4):
                f.write(json.dumps(r) + "\n")
                f.flush()
        return
    print("| Design | People | Treated | Of the control people buy | Times as many with treatment | Outcome | Option | First seed | Trials, stopped | Wrong without the rule | Wrong with it | 95% interval |\n" + "|---" * 12 + "|")
    for i, (n, treated, buy, times, sd, option) in CELLS.items():
        of = [r for (c, _), r in records.items() if c == i]
        ran = [r for r in of if "stopped" not in r]
        k, m = sum(r["with"] for r in ran), len(ran)
        middle, half = (k + 1.92) / (m + 3.84), 1.96 * np.sqrt(k * (m - k) / m + 0.96) / (m + 3.84)  # Wilson
        print(f"| {i} | {n:,} | {treated:.0%} | {buy:.0%} | {times} | {'purchase' if sd is None else f'amount, log-SD {np.hypot(sd, 0.4):.1f}'} | {option} | {920_000_000 + 100_000 * i:,} | {m}, {len(of) - m} "
              f"| {sum(r['without'] for r in ran) / m:.1%} | {k / m:.1%} "
              f"| {middle - half:.1%} to {middle + half:.1%} |")


if __name__ == "__main__":
    main()
