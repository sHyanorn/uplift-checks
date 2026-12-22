"""Time of one replicate before and after --primary computes only the version named.

    git archive 9e118ce compare/src | tar x -C BEFORE
    python timing/primary.py BEFORE/compare/src RECORD.json

1,000,000 rows, the first two models of timing.py's data, every row its own group, one process, one thread. Each of the
ROUNDS replicates is drawn and evaluated in turn by the package at 9e118ce, which computes the eight versions whichever
is named, and by the installed one, with every version, with each version named, and with V3 and five top shares, whose
differences from treating nobody and everybody come with them; the record gives the medians.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from timing import frame, machine
from uplift_compare import resample
from uplift_compare.metrics import OWN

ROWS, ROUNDS = 1_000_000, 25


def package(src):
    """The package at `src` under another name."""
    spec = importlib.util.spec_from_file_location("before", Path(src, "uplift_compare", "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["before"] = module
    spec.loader.exec_module(module)
    return importlib.import_module("before.resample")


def main(src, out):
    before = package(src)
    data = frame(ROWS)
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    perm, group = np.random.default_rng([20261115, 4, 0]).permutation(ROWS), np.arange(ROWS)
    models = lambda module, **kw: [module.Ranked(data[m].to_numpy(), w, y, mu0, mu1, perm, **kw) for m in ("m0", "m1")]
    required = (w == 1, w == 0, y == 1)
    runs = {"before": (before, models(before), (group, 0)), "after, every version": (resample, models(resample), (group, required, 0))}
    runs |= {f"after, {v}": (resample, models(resample, versions=(v,)), (group, required, 0)) for v in OWN}
    runs["after, V3 and five top shares"] = (resample, models(resample, versions=("V3",), top=(0.1, 0.3, 0.5, 0.7, 0.9)),
                                             (group, required, 0))
    seconds = {name: [] for name in runs}
    for r in range(ROUNDS):
        for name, (module, ranked, job) in runs.items():
            start = time.perf_counter()
            module._replicates(ranked, (*job, r, r + 1))
            seconds[name].append(time.perf_counter() - start)
    record = {"machine": machine(), "rows": ROWS, "models": 2, "rounds": ROUNDS,
              "median ms per replicate, two models": {k: round(1000 * float(np.median(s)), 1) for k, s in seconds.items()},
              "smallest and largest ms": {k: [round(1000 * min(s), 1), round(1000 * max(s), 1)] for k, s in seconds.items()}}
    Path(out).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
