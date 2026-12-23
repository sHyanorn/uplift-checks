"""The check of a file's rows before its models are compared: rows that belong to one customer, and rows that repeat others (DECISIONS.md
D033)."""

import numpy as np
import pandas as pd

LEVEL = 1e-6  # the chance at which rows treated one by one look like rows of one customer
CUSTOMERS = 0.1  # the part of the rows that have another row's scores from which on the call stops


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
