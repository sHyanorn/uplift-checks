"""Checks of a file's rows before its models are compared: rows that belong to one customer, rows that repeat others, a treated share that
differs between the parts of the test, probabilities that do not belong to the treatments, and largest customers of whom none was treated
(DECISIONS.md D033, D036, D040, D056 and D057)."""

import numpy as np
import pandas as pd

from .draws import alike
from .resample import f_tail

LEVEL = 1e-6  # the chance at which a check speaks although the rows are as they should be
CUSTOMERS = 0.1  # the part of the rows that have another row's scores from which on the call stops
DRIFT = 0.1  # the smallest range of treated shares between the values of a column that is named
VALUES, ROWS = range(3, 101), 100  # how many values a column of parts has, and the rows of a value from which on its share counts
TWO = range(2, 3)  # the number of values of a column that the test itself often made, such as a visit
UNLIKE = 0.1  # how far the treated rows are from the sum of their probabilities, as a part of the smaller arm's sum, when the call stops
EXPECTED = 5  # the treated and the control people expected in a part from which on its share counts
LARGEST = 10  # the people who bring half of the total from which on it is not said that none of them was treated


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


def unlike(w, e, groups, cuts):
    """The first rows whose number of treated ones lies at least UNLIKE from the sum of their probabilities `e`, and further than chance brings
    any of those looked at once in 1 / LEVEL files: in words, with that number and that sum, or None. Looked at are all rows and each part of
    each of the `cuts`, a dict of the part of each row by what they were cut. The chance is bounded by Bernstein's inequality for a sum of
    independent groups. A group's rows may have been treated in any way together: the spread of their number is at most the sum of the
    rows' own."""
    looks = sum(int(part.max()) + 1 for part in cuts.values()) + 1
    for by, part in ({"": np.zeros(len(w), dtype=np.int64)} | cuts).items():
        for k in range(parts := int(part.max()) + 1):
            rows = part == k
            p, treated = e[rows], w[rows].sum()
            spread, size = np.bincount(groups[rows], np.sqrt(p * (1 - p))), np.bincount(groups[rows])
            away = abs(treated - p.sum())
            if (away >= UNLIKE * min(p.sum(), (1 - p).sum())
                    and 2 * np.exp(-(away**2) / 2 / ((spread**2).sum() + size.max() * away / 3)) < LEVEL / looks):
                return f"in part {k + 1} of {parts} of the rows by {by}, the highest first, " if by else "", treated, p.sum()
    return None


def uneven(data, named, w, e, groups, many):
    """Each column outside `named` with as many values as `many` holds, between which the treated share, less the rows' probabilities `e`, differs
    by more than chance and by at least DRIFT, with the treated share of each value that counts. The variance of a part's treated rows is the
    one that `e` gives, as in the chi-squared test of a table of counts, a customer treated as a whole being one draw. A part of few rows, or in
    which `e` gives fewer than EXPECTED treated or control people, is left out, and so is a column that only tells the treated rows from the
    others, such as the name of the group. Empty cells do not count, except as the second value of a column that has one."""
    found, whole = {}, (alike(w, groups) & alike(e, groups))[groups]
    for column in data.columns:
        if column in named:
            continue
        try:
            code, values = pd.factorize(data[column])
        except TypeError:
            continue
        if len(values) == 1 and (code < 0).any():  # a flag that is written as yes or left empty
            code, values = np.where(code < 0, 1, code), [values[0], ""]
        if len(values) not in many:
            continue
        inside, k = code >= 0, len(values)
        total = lambda x, part=code[inside], k=k: np.bincount(part, x, k)
        size, treated, expected = total(np.ones(inside.sum())), total(w[inside]), total(e[inside])
        apart, share = (np.divide(x, size, out=np.zeros(k), where=size > 0) for x in (treated - expected, treated))
        if (size >= ROWS).sum() < 2 or np.ptp(apart[size >= ROWS]) < DRIFT:
            continue
        # the people of each part: a customer treated as a whole, with all its rows there, or a row
        unit = np.where(whole, code.astype(np.int64) * len(w) + groups, -1 - np.arange(len(w)))[inside]
        _, first, rows = np.unique(unit, return_index=True, return_counts=True)
        part, p = code[inside][first], e[inside][first]
        of = np.flatnonzero((size >= ROWS) & (total(p, part) >= EXPECTED) & (total(1 - p, part) >= EXPECTED))
        if len(of) < 2 or np.isin(share[of], (0, 1)).all() or np.ptp(apart[of]) < DRIFT:
            continue
        x, count = ((treated - expected)[of] ** 2 / total(rows**2 * p * (1 - p), part)[of]).sum(), int(np.isin(part, of).sum())
        if count > len(of) and f_tail(x / (len(of) - 1), len(of) - 1, count - len(of)) < LEVEL:
            found[column] = {values[i]: float(share[i]) for i in of}
    return found


def words(found):
    """Each column that uneven() found, with its smallest and its largest treated share."""
    said = []
    for column, share in found.items():
        low, high = min(share, key=share.get), max(share, key=share.get)
        said.append(f"the treated share differs between the values of column {column!r}, from {100 * share[low]:.0f}% ({str(low) or 'empty'}) to "
                    f"{100 * share[high]:.0f}% ({str(high) or 'empty'})")
    return said


def drifts(data, named, w, e, groups):
    """In words, the columns of parts, such as the week, between whose values the treated share differs."""
    return words(uneven(data, named, w, e, groups, VALUES))


def untreated(y, w, groups):
    """In words, that none of the people who bring half of the total was treated, if they are fewer than LARGEST, or None. The rows of a group are
    added up and its sum counts if it is above 0. The largest come first, up to the one who reaches the half and all who bring as much as that one."""
    total = np.maximum(np.bincount(groups, y), 0)
    largest = np.sort(total)[::-1]
    reached = np.cumsum(largest)
    of = total >= largest[np.searchsorted(reached, reached[-1] / 2)]
    if not reached[-1] or (n := of.sum()) >= LARGEST or np.bincount(groups, w)[of].any():
        return None
    one, several = ("person who brings", "people who bring") if len(total) == len(y) else ("group that brings", "groups that bring")
    return ((f"the {one} half of the total was not treated" if n == 1 else f"none of the {n} {several} half of the total was treated")
            + ". The test has no conclusion on a share or on everybody: chance can do this, and so can a treatment that drives them away. Run a larger test")
