"""Four designs of the reader beside those of rise.py (DECISIONS.md D047): how often some verdict of the table of the shares is wrong where the outcome is
an amount and every true difference is 0, with the rule of three treated people and without it.

    OPENBLAS_NUM_THREADS=1 python reader_rise.py run 4   # 1,000 trials of each design on 4 processes, into reader-rise.jsonl; goes on where it stopped
    python reader_rise.py table

The people, the models and the shares are those of test() in reader.py. Trial t of design i has the seed 940,000,000 + 100,000 i + t, for its data and
for compare(). compare() runs with its rule and draws the treatments 10,000 times, the default of the command (20 half-samples x 500; the table of the
shares uses the half-samples for nothing else). Without the rule a verdict is a difference beyond the critical values of the result. The package had the
rule up to 34eb5cd and has the intervals of D049 since 0bd95f2: run in 0.6.0/ the records are those of D051, whose verdicts are the ones without it."""
import json
import multiprocessing
import os
import sys

import numpy as np
from reader import MODELS, SHARES, test

from uplift_compare import compare, draws

TRIALS, FILE = 1000, "reader-rise.jsonl"
# people, part treated, part of the control people who buy, times as many treated ones, log-SD of the amounts, of which 0.4 lies between the people
CELLS = [(6000, .5, .03, 3, 1.5), (6000, .1, .03, 2, .9), (6000, .5, .03, 1.5, 1.5), (6000, .5, .03, 1.2, 1.5)]


def trial(job):
    """The verdicts of the table without the rule, each with the treated people who bought and decide it, and the beginning of the words on the share."""
    i, t = job
    (*people, spread), seed = CELLS[i], 940_000_000 + 100_000 * i + t
    data, cost, _ = test((*people, float(np.sqrt(spread**2 - 0.16)), ""), seed)
    draws.DRAWS = 500
    try:
        out = compare(data, "w", "y", {m: m for m in MODELS}, replicates=20, seed=seed, primary="V3", top=SHARES, cost=cost)
    except ValueError as error:  # the test of D014, or a half-sample without a purchase
        return {"job": job, "stopped": str(error)[:50]}
    bought, table, verdicts = ((data["w"] == 1) & (data["y"] > 0)).to_numpy(), out["top"]["against"], []
    for p in table["pairs"]:
        part = np.ones(len(data)) if p["a"] == "everybody" else draws.Placed(data[p["a"]].to_numpy()).part(p["share"])
        buyers = int((bought & ((1 - part if p["b"] == "everybody" else part) != 0)).sum())
        side = int(p["difference"] > table["c"][0] * p["se"]) - int(p["difference"] < -table["c"][1] * p["se"])
        assert p["separated"] in (side, side if buyers >= 3 else 0)  # the rule of the command was this count in 0.5.0, and there is none since D050
        if side:
            verdicts.append([p["a"], p["b"], p["share"], side, buyers])
    return {"job": job, "against": verdicts, "say": out["answer"].split("Share: ")[1][:28]}


def table(records):
    print("| Design | People | Treated | Purchases raised from, to | Log-SD | First seed | Trials, stopped | Wrong without the rule | Wrong with it | 95% interval "
          "| More than nobody | More than everybody | Less than nobody | Names a share or everybody |\n" + "|---" * 14 + "|")
    for i, (people, treated, buy, times, spread) in enumerate(CELLS):
        of = [r for (c, _), r in records.items() if c == i]
        ran = [r for r in of if "stopped" not in r]
        m, part = len(ran), lambda fits: sum(any(map(fits, r["against"])) for r in ran) / len(ran)  # noqa: B023
        ruled = lambda b, side: part(lambda v: (v[1], v[3]) == (b, side) and v[4] >= 3)  # noqa: B023
        p = part(lambda v: v[4] >= 3)
        middle, half = p + 1.96**2 / (2 * m), 1.96 * np.sqrt(p * (1 - p) / m + 1.96**2 / (4 * m**2))  # Wilson
        names = sum(r["say"].startswith(("treat the", "treat every")) for r in ran) / m
        print(f"| {i} | {people:,} | {treated:.0%} | {buy:.1%} to {buy * times:.1%} | {spread} | {940_000_000 + 100_000 * i:,} | {m}, {len(of) - m} | {part(bool):.1%} | {p:.1%} "
              f"| {(middle - half) / (1 + 1.96**2 / m):.1%} to {(middle + half) / (1 + 1.96**2 / m):.1%} | {ruled('nobody', 1):.1%} | {ruled('everybody', 1):.1%} "
              f"| {ruled('nobody', -1):.1%} | {names:.1%} |")


def main():
    lines = [line for line in open(FILE) if line.endswith("\n")] if os.path.exists(FILE) else []  # noqa: SIM115
    records = {tuple(r["job"]): r for r in map(json.loads, lines)}
    if sys.argv[1] == "table":
        return table(records)
    with multiprocessing.get_context("fork").Pool(int(sys.argv[2])) as pool, open(FILE, "w") as f:
        f.writelines(lines)
        for r in pool.imap_unordered(trial, [(i, t) for i in range(len(CELLS)) for t in range(TRIALS) if (i, t) not in records]):
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
