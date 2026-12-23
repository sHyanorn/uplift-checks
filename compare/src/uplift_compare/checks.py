"""Checks of a file's rows before its models are compared: rows that belong to one customer, rows that repeat others, and a treated share
that differs between the parts of the test (DECISIONS.md D033 and D034)."""

import numpy as np
import pandas as pd

from .resample import f_tail

LEVEL = 1e-6  # the chance at which rows treated one by one look like rows of one customer, or a constant treated share like one that drifts
CUSTOMERS = 0.1  # the part of the rows that have another row's scores from which on the call stops
DRIFT = 0.1  # the smallest range of treated shares between the values of a column that is named
VALUES, ROWS = range(3, 101), 100  # how many values a column of parts has, and the rows of a value from which on its share counts


def _codes(columns, rows):
    """A number for each distinct row of `columns`, without those that hold values such as lists."""
    keys = np.zeros(rows, dtype=np.uint64)
    for column in columns:
        try:
            keys = keys * np.uint64(1_000_003) + pd.util.hash_pandas_object(pd.Series(column).reset_index(drop=True), index=False).to_numpy()
        except TypeError:
            continue
    return pd.factorize(keys)[0]


def sets(columns, w, e):
    """The sets of at least two rows that have the same values in `columns`: how many rows they hold, how many sets there are, how many have
    both treated and control rows, and how many would if each row were treated on its own with its probability `e`."""
    code = _codes(columns, len(w))
    size, treated = np.bincount(code), np.bincount(code, w)
    several = size > 1
    alike = np.exp(np.bincount(code, np.log(e))) + np.exp(np.bincount(code, np.log1p(-e)))
    return {"rows": int(size[several].sum()), "sets": int(several.sum()), "mixed": int(((treated > 0) & (treated < size))[several].sum()),
            "expected": float((1 - alike)[several].sum())}


def treated_as_one(s):
    """Whether at most half as many sets are mixed as rows treated one by one would give, a count that they reach with a chance below LEVEL,
    by Chernoff's bound for a sum of independent events."""
    x = s["mixed"] / s["expected"] if s["expected"] else 1.0
    return x <= 0.5 and s["expected"] * (1 - x + (x * np.log(x) if x else 0)) > -np.log(LEVEL)


def repeated(data, scores, w, e):
    """What to ask about rows that repeat the scores of others and were treated as these were, or None, and whether they are so many that the
    call stops. `scores`: every column of scores and predictions. Rows whose scores are equal by chance, as scores of few values are,
    were treated apart as often as chance says, and are not named."""
    s = sets(scores, w, e)
    if treated_as_one(s):
        return (f"{s['rows']:,} of the {len(w):,} rows have the same scores as another row, and rows with the same scores were nearly always "
                f"treated alike: of {s['sets']:,} such sets {s['mixed']:,} have both treated and control rows, where rows treated one by one "
                f"would give about {s['expected']:,.0f}. Does one customer have several rows, such as visits or orders? Then name the column that "
                "holds the customer as the group (--group). Does the file hold copies of rows? Then delete them"), s["rows"] >= CUSTOMERS * len(w)
    if s["sets"] and s["mixed"] <= s["expected"] / 2 and (copies := len(w) - 1 - _codes([data[c] for c in data.columns], len(w)).max()):
        return (f"{copies:,} row{' repeats' if copies == 1 else 's repeat'} an earlier row in every column. If they are copies, delete them, as each "
                "counts as another person"), False
    return None, False


def drifts(data, named, w, e, groups):
    """In words, each column outside `named` between whose values the treated share, less the rows' probabilities `e`, differs by more than
    chance and by at least DRIFT. A column that only tells the treated rows from the others, such as the name of the group, is left out."""
    found, own, alone = [], w - e, groups.max() + 1 == len(w)
    for column in data.columns:
        if column in named:
            continue
        try:
            code, values = pd.factorize(data[column])
        except TypeError:
            continue
        if len(values) not in VALUES:
            continue
        size = np.bincount(code[code >= 0], minlength=len(values))
        of = np.flatnonzero(size >= ROWS)
        inside = np.isin(code, of)
        treated = np.bincount(code[inside], w[inside], len(values))[of] / size[of]
        if len(of) < 2 or np.isin(treated, (0, 1)).all():
            continue
        apart = np.bincount(code[inside], own[inside], len(values))[of] / size[of]
        if np.ptp(apart) < DRIFT:
            continue
        # the sums of w - e over the groups in each part, whose squares give the variance of the part's sum
        part, sums, count = code[inside], own[inside], int(inside.sum())
        if not alone:
            cell, cells = np.unique(part.astype(np.int64) * len(w) + groups[inside], return_inverse=True)
            part, sums, count = cell // len(w), np.bincount(cells, sums), len(np.unique(groups[inside]))
        variance = np.bincount(part, sums**2, len(values))[of]
        x = np.divide((apart * size[of]) ** 2, variance, out=np.zeros(len(of)), where=variance > 0).sum()
        if count > len(of) and f_tail(x / (len(of) - 1), len(of) - 1, count - len(of)) < LEVEL:
            low, high = (int(of[k]) for k in (np.argmin(treated), np.argmax(treated)))
            found.append(f"the treated share differs between the values of column {column!r}, from {100 * treated.min():.0f}% ({values[low]}) to "
                         f"{100 * treated.max():.0f}% ({values[high]})")
    return found
