"""How often the table of the shares is wrong where hardly any treated person buys for much, and what a user can see of it in the file (DECISIONS.md D055).
It judges nothing, and runs with the package of its checkout.

    python simulation/largest.py run TRIALS.jsonl   # appends the trials not yet in the file, and logs to TRIALS.log
    python simulation/largest.py summary TRIALS.jsonl RECORD.json

The tests are those of large.py, in which every verdict is wrong, with 2, 3 and 5 treated people who buy for much on average. A user can take the people with
the largest outcomes, the largest first, until they bring half of the total, and see how many they are and how many of them were treated.
"""

import sys

import large
import runs

TRIALS, FEW, MANY = 1500, 10, 50
large.SEED = 445_000_000
large.CELLS = [(10_000, treated, people / 10_000 / treated / 2, 2, 0.6) for treated in (0.5, 0.2) for people in (2, 3, 5)]
SEEN = {f"fewer than {FEW} people bring half, none of them treated": lambda people, treated: people < FEW and treated == 0,
        f"fewer than {FEW}, one of them treated": lambda people, treated: people < FEW and treated == 1,
        f"fewer than {FEW}, more of them treated": lambda people, treated: people < FEW and treated > 1,
        f"{FEW} to {MANY - 1} people": lambda people, _: FEW <= people < MANY, f"{MANY} people or more": lambda people, _: people >= MANY}


def jobs():
    return [(i, t) for i in range(len(large.CELLS)) for t in range(TRIALS)]


def seen(of):
    """For each thing that a user can see the tests, those of them with a wrong verdict, and those in which everybody seems to earn less than nobody."""
    loses = lambda r: ["everybody", "nobody"] in [v[:2] for v in r["wrong"] if v[3] < 0]
    return {what: [len(tests := [r for r in of if fits(*r["half"])]), sum(bool(r["wrong"]) for r in tests), sum(map(loses, tests))] for what, fits in SEEN.items()}


def summary(path, out):
    made, records = runs.summarised(path, jobs())
    ran, cells = [r for r in records if "stopped" not in r], []
    for i, (people, treated, rate, times, _) in enumerate(large.CELLS):
        of = [r for r in ran if r["job"][0] == i]
        cells.append({"cell": i, "treated": treated, "treated people who buy for much": round(people * treated * rate * times), "trials": TRIALS, "stopped": TRIALS - len(of),
                      "wrong": sum(bool(r["wrong"]) for r in of) / TRIALS, "tests, wrong, everybody loses": seen(of)})
    runs.write(out, {"made": made, "tests, wrong, everybody loses": seen(ran),
                     "the answer names a share or everybody": sum(any((b, side) == ("nobody", 1) for _, b, _, side in r["wrong"]) for r in ran), "cells": cells})
    print(seen(ran), *cells, sep="\n")


if __name__ == "__main__":
    runs.run(sys.argv[2], large.trial, jobs()) if sys.argv[1] == "run" else summary(*sys.argv[2:])
