"""V1, V2, V7, V8, V12 and V13 (Section 5.2), point values only, from the `libraries` extra.

Copied from ranking/src/uplift_ranking/metrics.py at 2c8dcb0. Imported with the package and not at
the first call: shap, which causalml imports, keeps a caught ImportError, and its traceback would
hold the calling frames, with their arrays, for the rest of the process.
"""

import logging
from importlib.metadata import version

import numpy as np
import pandas as pd
from causalml.metrics import auuc_score, qini_score, rate_score
from sklift.metrics import qini_auc_score, uplift_auc_score

from .metrics import LIBRARY, permuted_order

VERSIONS = {name: version(name) for name in ("causalml", "scikit-uplift")}


def library_versions(score, w, y, perm, versions=LIBRARY):
    """V1, V2, V7, V8, V12, V13 (Section 5.2), or those of them in `versions`.

    causalml uses the score only through pandas' default sort, which is not stable and orders tied
    rows differently on different CPU instruction sets. It gets a score column without ties instead:
    in V4's ranking the first row gets n and the last 1, so V1, V7, V12 and V13 order tied scores as
    V4 does on every machine. scikit-uplift groups ties and gets the score itself, with the rows in
    file order; the frame given to causalml has the columns y, w and score.
    """
    rank = np.empty(len(score))
    rank[permuted_order(score, perm)] = np.arange(len(score), 0, -1)
    frame = pd.DataFrame({"y": y, "w": w, "score": rank})
    functions = {
        "V1": lambda: qini_score(frame, normalize=True)["score"],
        "V2": lambda: qini_auc_score(y, score, w, negative_effect=True),
        "V7": lambda: auuc_score(frame, normalize=True)["score"],
        "V8": lambda: uplift_auc_score(y, score, w),
        "V12": lambda: rate(frame, "autoc"),
        "V13": lambda: rate(frame, "qini"),
    }
    return {v: float(functions[v]()) for v in versions}


def rate(frame, weighting):
    """causalml's `rate_score`, with its logger at ERROR during the call: for every model it warns that the TOC is 0
    at the cuts whose first rows hold one arm, which docs/reference.md states."""
    log = logging.getLogger("causalml")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        return rate_score(frame, weighting=weighting)["score"]
    finally:
        log.setLevel(level)
