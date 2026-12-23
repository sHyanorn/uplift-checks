"""What the row everybody - nobody costs the other rows of the table of the shares (DECISIONS.md D030).

    python simulation/cost.py RECORD.json

The critical values of the table with the row over those without it, from the same draws, on 100 tests of 5,000 people from
uplift_compare.example, seeds 0 to 99: with one share or three and two models, and with five shares and three models.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare, draws
from uplift_compare.example import example

TABLES, TESTS = [("AB", (0.3,)), ("AB", (0.1, 0.3, 0.5)), ("ABC", (0.1, 0.3, 0.5, 0.7, 0.9))], 100


def ratio(job):
    (models, shares), seed = job
    kept, critical = [], draws.critical
    draws.critical = lambda t, live: kept.append((t, live)) or critical(t, live)
    compare(example(5000, seed), "w", "y", {m: f"{m.lower()}0" for m in models}, replicates=400, seed=seed, primary="V3", top=shares)
    draws.critical = critical
    t, live = kept[-1]
    return float(np.mean(np.divide(critical(t, live)[0], critical(t[:, :-1], live[:-1])[0])))


def main(path):
    with multiprocessing.get_context("fork").Pool(4) as pool:
        ratios = np.reshape(pool.map(ratio, [(table, seed) for table in TABLES for seed in range(TESTS)]), (len(TABLES), TESTS))
    record = {"software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]},
              "tests": TESTS, "tables": [{"models": len(models), "shares": shares, "rows": 2 * len(models) * len(shares) + 1,
                                          "critical values with the row over those without": float(np.mean(r))} for (models, shares), r in zip(TABLES, ratios)]}
    Path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["tables"]))


if __name__ == "__main__":
    main(sys.argv[1])
