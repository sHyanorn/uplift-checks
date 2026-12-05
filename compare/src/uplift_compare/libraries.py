"""V1, V2, V7, V8, V12 and V13 (Section 5.2), point values only, from the `libraries` extra.

Copied from ranking/src/uplift_ranking/metrics.py at 2c8dcb0. Imported with the package and not at
the first call: shap, which causalml imports, keeps a caught ImportError, and its traceback would
hold the calling frames, with their arrays, for the rest of the process.
"""

from importlib.metadata import version

import numpy as np
import pandas as pd
from causalml.metrics import auuc_score, qini_score, rate_score
from sklift.metrics import qini_auc_score, uplift_auc_score

from .metrics import permuted_order

VERSIONS = {name: version(name) for name in ("causalml", "scikit-uplift")}


def library_versions(score, w, y, perm):
    """V1, V2, V7, V8, V12, V13 (Section 5.2).

    causalml uses the score only through pandas' default sort, which is not stable and orders tied
    rows differently on different CPU instruction sets. It gets a score column without ties instead:
    in V4's ranking the first row gets n and the last 1, so V1, V7, V12 and V13 order tied scores as
    V4 does on every machine. scikit-uplift groups ties and gets the score itself, with the rows in
    file order; the frame given to causalml has the columns y, w and score.
    """
    rank = np.empty(len(score))
    rank[permuted_order(score, perm)] = np.arange(len(score), 0, -1)
    frame = pd.DataFrame({"y": y, "w": w, "score": rank})
    return {
        "V1": float(qini_score(frame, normalize=True)["score"]),
        "V2": float(qini_auc_score(y, score, w, negative_effect=True)),
        "V7": float(auuc_score(frame, normalize=True)["score"]),
        "V8": float(uplift_auc_score(y, score, w)),
        "V12": float(rate_score(frame, weighting="autoc")["score"]),
        "V13": float(rate_score(frame, weighting="qini")["score"]),
    }
