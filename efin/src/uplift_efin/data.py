"""The data step (Section 2): the file's checks, the rows P of the first study's training and validation roles,
the repeats within P dropped, the split, the counts and the resampling groups.

Rows of the first study's test role enter only the file checks and the computation of roles, and are dropped
before anything else."""

import json

import numpy as np
import pandas as pd
from uplift_ranking import data as first
from uplift_ranking import roles

from . import common

COLUMNS = [f"f{j}" for j in range(12)] + ["treatment", "conversion", "visit", "exposure"]
KEPT = 12_720_047  # rows of the whole file after drop_duplicates() with pandas' default dtypes (amendment 1)
SPLIT_SEED = 0
CUTS = (0.7, 0.8)
PARTS = ("training", "validation", "test")


def check_file(path, expected=first.EXPECTED["criteo"]):
    """First registration Section 2's checks and the roles of Section 2.1, computed as the first study's code
    computes them: features read as float32 by read_criteo's call. Returns the features and roles."""
    first.verify(first.SOURCES["criteo"], path)
    frame = pd.read_csv(path, engine="c", usecols=first.CRITEO_FEATURES + ["treatment", "visit", "conversion"],
                        dtype={c: np.float32 for c in first.CRITEO_FEATURES})
    first.check_common(frame, frame.columns, "criteo")
    first.require(len(frame) == expected["rows"], f"criteo: {len(frame)} rows")
    first.require(int(frame["treatment"].sum()) == expected["treated"], f"criteo: {int(frame['treatment'].sum())} treated")
    for column, mean in expected["means"].items():
        first.require(round(float(frame[column].mean()), 6) == mean, f"criteo: mean of {column} {frame[column].mean():.8f}")
    x = frame[first.CRITEO_FEATURES].to_numpy(np.float32)
    role = roles.roles(x, "criteo")
    first.check_role_counts("criteo", role, expected["roles"])
    return x, role


def kept(frame, role, kept_rows=KEPT):
    """File indices of the rows of P that repeat no earlier row of P in all 16 columns.

    Stops unless the whole file keeps `kept_rows` rows after drop_duplicates() and the rows of P kept here are
    those of P that the whole file's drop_duplicates() keeps."""
    first.require(list(frame.columns) == COLUMNS, f"criteo: columns {list(frame.columns)}")
    in_p = role != roles.TEST
    whole = ~frame.duplicated(keep="first").to_numpy()
    first.require(int(whole.sum()) == kept_rows, f"criteo: {int(whole.sum())} rows after drop_duplicates(), registered {kept_rows}")
    own = ~frame[in_p].duplicated(keep="first").to_numpy()
    first.require(np.array_equal(own, whole[in_p]), "criteo: the rows of P kept differ from those the whole file's drop_duplicates() keeps")
    return np.flatnonzero(in_p)[own]


def split(n, seed=SPLIT_SEED):
    """Positions 0 to n - 1 of the kept rows in each part, as the authors' utils/split.py permutes: numpy.random.seed,
    numpy.random.shuffle; the first 70% train, the next 10% validate, the last 20% test; each part in file order."""
    perm = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(perm)
    a, b = (int(cut * n) for cut in CUTS)
    return dict(zip(PARTS, (np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:]))))


def parts(frame, x, role, kept_rows=KEPT):
    """(x, w, y) of each part and the counts, from the file read with default dtypes (`frame`), its features as
    float32 (`x`) and its roles. The counts hold each part's size and SHA-256, which tie the parts of the fits and
    the test part of the read to this step."""
    rows = kept(frame, role, kept_rows)
    w, y = frame["treatment"].to_numpy(np.int64), frame["visit"].to_numpy(np.int64)
    out = {}
    for name, at in split(len(rows)).items():
        chosen = rows[at]
        out[name] = (x[chosen], w[chosen], y[chosen])
    counts = {"P": int((role != roles.TEST).sum()), "n": len(rows), **{name: len(out[name][0]) for name in PARTS},
              "sha256": {name: common.digest(out[name]) for name in PARTS}}
    return out, counts


def check_counts(counts, path=common.COUNTS):
    """The first run writes the counts, for the operator to commit before any fit; a later run whose counts
    differ stops."""
    if path.exists():
        first.require(json.loads(path.read_text()) == counts, f"counts {counts} differ from {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(counts) + "\n")


def read(path):
    """The file's checks, then the parts and counts of Section 2."""
    x, role = check_file(path)
    frame = pd.read_csv(path)
    first.check_common(frame, COLUMNS, "criteo")
    first.require(len(frame) == len(x), f"criteo: {len(frame)} rows read with default dtypes")
    return parts(frame, x, role)


def groups(x):
    """Resampling groups: identical float32 feature bits, numbered by their first row in file order."""
    return roles.groups(x)
