"""The simulation of DECISIONS.md D016: how often a pair of models that do not differ is separated under some
version when all eight are read, against each version read alone.

    python simulation/versions.py RECORD.json

The trials are those of D005 (a) in check.py: 400 trials of 4,000 rows, four models that score independent noise,
500 replicates. The record gives, for each version, the share of trials in which at least one of the six pairs is
separated, the share of trials in which some pair is separated under at least one of the eight versions, and for
each such trial the versions that separate a pair.
"""

import json
import multiprocessing
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from check import REPLICATES, TRIALS, trial

from uplift_compare.metrics import OWN


def main(path):
    with multiprocessing.get_context("fork").Pool(4) as pool:
        records = pool.map(trial, [("null", s) for s in range(TRIALS)], chunksize=1)
    separating = {r["trial"]: [v for v in OWN if any(r["separated"][v])] for r in records}
    record = {
        "software": {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__,
                     "python": sys.version.split()[0]},
        "trials": len(records), "replicates": REPLICATES["null"],
        "share with a separated pair, by version": {v: sum(v in s for s in separating.values()) / len(records) for v in OWN},
        "share with a separated pair under any version": sum(map(bool, separating.values())) / len(records),
        "versions with a separated pair, by trial": {t: s for t, s in separating.items() if s},
    }
    Path(path).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
