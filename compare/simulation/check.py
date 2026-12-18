"""The simulation checks of DECISIONS.md D005, run after the commit that holds them.

    python simulation/check.py run PART START STOP TRIALS.jsonl   # PART: null or calibration; appends missing trials
    python simulation/check.py summary TRIALS.jsonl RECORD.json

Trial s is rct(4000, 10_000 + s) from uplift_compare.example, with four models of one score column
each, every row its own group, the trial's true mu0 and mu1, and compare(..., seed=s). Each trial gives
its treated share as the propensity of every row, which gives the values of a run without a propensity
and skips the share test of D014; that test refuses 4 of the 800 trials by chance.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare
from uplift_compare.example import rct
from uplift_compare.metrics import OWN

ROWS, TRIALS = 4000, 400
REPLICATES = {"null": 500, "calibration": 200}
FAMILY_WISE = (0.022, 0.078)  # 99% binomial band around 0.05 over 400 trials
JUDGED = ("V3", "V6")
SE_RATIO = (0.85, 1.15)


def scores(part, s, x, mu0, mu1):
    if part == "null":
        return [np.random.default_rng([10_000 + s, 1, j]).normal(size=ROWS) for j in range(4)]
    noise = [np.random.default_rng([10_000 + s, 2, j]).normal(size=ROWS) for j in range(4)]
    return [mu1 - mu0 + sd * z for sd, z in zip((0.02, 0.05, 0.10), noise)] + [x[:, 0] + 0.10 * noise[3]]


def trial(job):
    part, s = job
    x, w, y, mu0, mu1 = rct(ROWS, 10_000 + s)
    data = pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "e": w.mean()}
                        | {f"m{j}": v for j, v in enumerate(scores(part, s, x, mu0, mu1))})
    out = compare(data, "w", "y", {f"m{j}": f"m{j}" for j in range(4)}, "mu0", "mu1", replicates=REPLICATES[part], seed=s,
                  propensity="e")
    record = {"part": part, "trial": s}
    for key in ("separated", "difference", "se"):
        record[key] = {v: [p[key] for p in out["families"][v]["pairs"]] for v in OWN}
    return record


def run(part, start, stop, path):
    path = Path(path)
    done = {(r["part"], r["trial"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    jobs = [(part, s) for s in range(start, stop) if (part, s) not in done]
    with multiprocessing.get_context("fork").Pool(2) as pool, path.open("a") as f:
        for record in pool.imap(trial, jobs):
            f.write(json.dumps(record) + "\n")
            f.flush()


def summary(path, out):
    records = {(r["part"], r["trial"]): r for r in map(json.loads, Path(path).read_text().splitlines())}
    result = {"software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                           "python": sys.version.split()[0]}}
    null = [records[("null", s)] for s in range(TRIALS) if ("null", s) in records]
    share = {v: float(np.mean([any(d != 0 for d in r["separated"][v]) for r in null])) for v in OWN}
    result["null"] = {"trials": len(null), "replicates": REPLICATES["null"], "band": FAMILY_WISE, "judged": JUDGED,
                      "share with a separated pair": share,
                      "within band": {v: FAMILY_WISE[0] <= share[v] <= FAMILY_WISE[1] for v in JUDGED}}
    cal = [records[("calibration", s)] for s in range(TRIALS) if ("calibration", s) in records]
    ratio = {v: [float(np.mean([r["se"][v][p] for r in cal]) / np.std([r["difference"][v][p] for r in cal], ddof=1))
                 for p in range(6)] for v in OWN}
    result["calibration"] = {"trials": len(cal), "replicates": REPLICATES["calibration"], "band": SE_RATIO,
                             "pairs": ["m0 - m1", "m0 - m2", "m0 - m3", "m1 - m2", "m1 - m3", "m2 - m3"],
                             "mean SE / SD of the difference": ratio,
                             "within band": all(SE_RATIO[0] <= x <= SE_RATIO[1] for v in OWN for x in ratio[v])}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        summary(sys.argv[2], sys.argv[3])
