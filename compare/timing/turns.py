"""Seconds of compare() with a table of the shares by an earlier package and by the installed one, in turns, on Linux (DECISIONS.md D051).

    git archive e2fd0dd compare/src | tar x -C BEFORE
    python timing/turns.py BEFORE/compare/src RUNS.jsonl RECORD.json [ROUNDS]   # appends missing runs, then writes the record

The data are those of timing.py: 1,000,000 rows and two models, with V3, five top shares and the default number of replicates, without and with
the predictions. In each of the rounds, ROUNDS if no other number is given, both packages make both runs, one right after the other, and who goes first changes with the round.
Each run is its own process with one thread for numpy's libraries. The record gives the seconds of every round and the range of the ratio.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import versions

import timing

ROUNDS = 3
SHARES = {"primary": "V3", "top": [0.1, 0.3, 0.5, 0.7, 0.9]}
versions.RUNS = {"without predictions": (1_000_000, 2, SHARES), "with predictions": (1_000_000, 2, SHARES | {"mu0": "mu0", "mu1": "mu1"})}


def main(before, path, out, rounds=ROUNDS):
    path, rounds = Path(path), int(rounds)
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for job in [(r, run, src) for r in range(rounds) for run in versions.RUNS for src in (("before", "after"), ("after", "before"))[r % 2]]:
        if job in [tuple(r["job"]) for r in records]:
            continue
        env = os.environ | timing.THREADS | ({"PYTHONPATH": before} if job[2] == "before" else {})
        start = {"job": job, "start": timing.utc(), "load before": timing.loadavg()}
        done = subprocess.run([sys.executable, __file__, "one", job[1]], env=env, stdout=subprocess.PIPE, check=True, text=True)
        records.append(start | json.loads(done.stdout))
        with path.open("a") as f:
            f.write(json.dumps(records[-1]) + "\n")
    runs = {}
    for run in versions.RUNS:
        of = {src: [{tuple(r["job"]): r for r in records}[i, run, src] for i in range(rounds)] for src in ("before", "after")}
        ratio = [new["compare seconds"] / old["compare seconds"] for old, new in zip(of["before"], of["after"], strict=True)]
        runs[run] = {src: {key: [round(r[key], 1) for r in rs] for key in ("compare seconds", "draw seconds")} for src, rs in of.items()}
        runs[run]["after over before"] = {"median": float(np.median(ratio)), "range": [min(ratio), max(ratio)]}
    Path(out).write_text(json.dumps({"machine": records[0]["machine"], "runs": runs}, indent=1) + "\n")


if __name__ == "__main__":
    versions.one(sys.argv[2]) if sys.argv[1] == "one" else main(*sys.argv[1:])
