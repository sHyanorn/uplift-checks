"""compare(): the own versions of each model and, per version, every paired difference with its standard
error, simultaneous 95% interval, seed rule and detectable differences (registration Sections 5.2 and 5.5);
on request, the same for the value of treating each model's top share of rows (H5 of Section 8), between models and
against treating nobody and treating everybody."""

import functools
import itertools
import math
import multiprocessing
import os
import sys
from importlib import metadata

import numpy as np
import pandas as pd

from . import resample
from .metrics import LIBRARY, OWN, tie_blocks

try:
    from . import libraries
except ModuleNotFoundError as error:  # the `libraries` extra is not installed
    if error.name not in ("causalml", "sklift"):
        raise
    libraries = None

REPLICATES = resample.REPLICATES
SHARE_LEVEL = 0.005  # of the share test, over all models of a call (DECISIONS.md D014)
FEW_OUTCOMES = 20  # in the arm with fewer: with fewer that decide it, a difference gets no verdict (DECISIONS.md D025)
LEFT_OUT = {  # versions left out for an outcome with values other than 0 and 1, and why (DECISIONS.md D020)
    "V2*": "its perfect ranking needs an outcome of 0 or 1",
    "V5": "it divides by q(1), which such an outcome can put near or below 0",
    "V2": "scikit-uplift needs an outcome of 0 or 1",
    "V8": "scikit-uplift needs an outcome of 0 or 1",
}


def _column(data, name, role):
    if name not in data.columns:
        raise ValueError(f"{role} column {name!r} is not in the data")
    return data[name]


def _first_bad(values, bad, role, name, expected):
    i = int(np.argmax(bad))
    value = values.iloc[i]
    shown = repr(value) if isinstance(value, str) else str(value)
    raise ValueError(f"{role} column {name!r} has value {shown} at row {i}; expected {expected}")


def _binary(data, name, role):
    values = _column(data, name, role)
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    bad = ~np.isin(x, (0.0, 1.0))
    if bad.any():
        _first_bad(values, bad, role, name, "0 or 1")
    return x.astype(np.int64)


def _finite(data, name, role):
    values = _column(data, name, role)
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(x)
    if bad.any():
        _first_bad(values, bad, role, name, "a finite number")
    return x


def _outcome(data, name):
    """The outcome and, if it is real-valued, the row and value of its first value other than 0 and 1. An outcome is
    binary when every value is 0 or 1, and real-valued, every value a finite number, otherwise."""
    x = pd.to_numeric(_column(data, name, "outcome"), errors="coerce").to_numpy(dtype=float)
    other = np.isfinite(x) & ~np.isin(x, (0.0, 1.0))
    if not other.any():
        return _binary(data, name, "outcome"), None
    i = int(np.argmax(other))
    return _finite(data, name, "outcome"), {"row": i, "value": float(x[i])}


def _first_other(first):
    """In words, the row and value of a real-valued outcome's first value other than 0 and 1, the value as `:g` writes
    it when that is exact, such as 2 for 2.0, and in full otherwise."""
    x = first["value"]
    value = f"{x:g}" if float(f"{x:g}") == x else repr(x)
    return f"the first is {value} at row {first['row']}"


def _probability(data, name):
    values = _column(data, name, "propensity")
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    bad = ~((x > 0) & (x < 1))
    if bad.any():
        _first_bad(values, bad, "propensity", name, "a number above 0 and below 1")
    return x


def _groups(data, name):
    """Resampling groups numbered by their first row, as the study numbers groups of identical rows."""
    if name is None:
        return np.arange(len(data))
    values = _column(data, name, "group")
    codes = pd.factorize(values)[0]
    if (codes < 0).any():
        _first_bad(values, codes < 0, "group", name, "a group label")
    return codes.astype(np.int64)


def _outcomes(y, w):
    """For each arm, the rows whose outcome differs from the arm's most common one, such as those with a purchase."""
    out = []
    for arm in (0, 1):
        rows = np.flatnonzero(w == arm)
        values, counts = np.unique(y[rows], return_counts=True)
        out.append(rows[y[rows] != values[np.argmax(counts)]])
    return out


def _deciding(one, other, outcomes):
    """For two sides, each the part of every row that it treats: the rows of `outcomes` that decide their difference, those
    of which they treat different parts, in the arm with fewer, and whether they treat the same part of every row."""
    return min(int(np.count_nonzero(one[rows] != other[rows])) for rows in outcomes), bool(np.array_equal(one, other))


def _same_ranking(one, other):
    """Whether two scores rank the rows alike, with the same ties."""
    return all(map(np.array_equal, tie_blocks(one), tie_blocks(other)))


def _whole(value, name, least):
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}; got {value!r}")
    return int(value)


def _share(value):
    if isinstance(value, bool) or not 0 < value <= 1:
        raise ValueError(f"a top share must be above 0 and at most 1; got {value!r}")
    return float(value)


def compare(data, treatment, outcome, models, mu0=None, mu1=None, group=None, sizes=(), replicates=REPLICATES,
            seed=0, processes=1, propensity=None, primary=None, top=(), cost=0):
    """Compare uplift models on one randomised test set.

    `data`: a pandas DataFrame, one row per test row. `treatment`: name of a 0/1 column. `outcome`: name of a 0/1
    column or of a real-valued one, such as each row's margin, for which V2* and V5, and the library versions V2 and V8,
    are not defined; the output's `left out` gives them with the reason, and `first value other than 0 and 1` the row
    and the value of the outcome's first such value (DECISIONS.md D020).
    `models`: model name -> its score columns (a name, or a list of names, seed 0 first); every model
    has the same number of columns, and with two or more the seed rule applies. `mu0`, `mu1`: optional
    outcome predictions under control and treatment; without them V6 and V11 use IPW scores. `group`:
    optional column of resampling-group labels (rows that must be drawn together); by default every
    row is its own group. `sizes`: planned test sizes for the detectable differences, counted in groups
(rows, when every row is its own group). `seed` takes the
    unit's place in the study's random keys. `processes` > 1 starts workers from a fork server (Linux and macOS),
    which imports the calling script, so a script calls compare() under `if __name__ == "__main__":`; the
    workers map the ranked scores from files in a temporary directory of the call, which is removed when the call
    returns or raises and left behind when the process is killed by a signal. `propensity`:
    optional column of each row's probability of treatment, which weights the rows in the eight own versions; the
    library versions, which take no weights, are then left out. Without it every row is taken to have had the same
    probability, and compare() stops when the treated share differs between the deciles of a model's score
    (`resample.share_test`, p below SHARE_LEVEL over the number of models) or there are fewer groups than deciles.
    `primary`: optional name of one of the eight own versions, chosen before the results are seen; the output then
    holds only its values and its family. `top`: optional shares of the rows, above 0 and at most 1; for each, every
    model's value of treating that share of the rows with its highest scores, per row of the test set and less `cost`
    for each treated row (in units of the outcome), the family of every pair at every share, and the family of each model's
    differences from treating nobody and from treating everybody at every share. A difference that fewer than FEW_OUTCOMES
    outcomes decide in the treated or in the control group gets no verdict, `few` in place of a separation, and its family a
    `note` (DECISIONS.md D025).
    """
    names = list(models)
    if len(names) < 2:
        raise ValueError(f"compare needs at least two models; got {len(names)}; to test a model against ranking at random, "
                         "give a column of one constant value, such as 0 in every row, as the second model")
    columns = {m: [c] if isinstance(c, str) else list(c) for m, c in models.items()}
    counts = {m: len(c) for m, c in columns.items()}
    if not all(isinstance(m, str) for m in names):
        raise ValueError(f"model names must be strings; got {names!r}")
    if min(counts.values()) == 0 or len(set(counts.values())) > 1:
        raise ValueError(f"every model needs the same number of score columns, at least one; got {counts}")
    if (mu0 is None) != (mu1 is None):
        raise ValueError("give both mu0 and mu1, or neither")
    if primary is not None and primary not in OWN:
        raise ValueError(f"primary must be one of {', '.join(OWN)}; got {primary!r}")
    replicates, seed, processes = _whole(replicates, "replicates", 2), _whole(seed, "seed", 0), _whole(processes, "processes", 1)
    sizes = [_whole(s, "a planned test size", 1) for s in sizes]
    if np.ndim(top) != 1:
        raise TypeError(f"top takes a list of shares, such as [0.1]; got {top!r}")
    top = [_share(k) for k in top]
    if isinstance(cost, bool) or not 0 <= cost < math.inf:
        raise ValueError(f"cost must be a finite number of at least 0; got {cost!r}")
    if cost and not top:
        raise ValueError(f"cost {cost!r} needs at least one top share to apply to")
    cost = float(cost)
    if processes > 1 and "forkserver" not in multiprocessing.get_all_start_methods():
        raise ValueError(f"processes={processes} needs the forkserver start method, which this platform lacks; use 1")
    main = sys.modules["__main__"]
    script = getattr(main, "__file__", None)
    if processes > 1 and getattr(main, "__spec__", None) is None and script is not None and not os.path.isfile(script):
        raise ValueError(f"processes={processes} starts workers from a fork server, which imports the calling script "
                         f"from its file, and {script!r} is not a file; run the script from a file or use processes=1")

    w = _binary(data, treatment, "treatment")
    if w.min() == w.max():
        raise ValueError(f"treatment column {treatment!r} has only the value {w[0]}; both arms are needed")
    y, first = _outcome(data, outcome)
    binary = first is None
    if y.min() == y.max():
        raise ValueError(f"outcome column {outcome!r} has only the value {y[0]}; "
                         + ("both outcomes are needed" if binary else "two values are needed"))
    left_out = {} if binary else LEFT_OUT
    if primary in left_out:
        raise ValueError(f"version {primary} is not defined for outcome column {outcome!r}, which has values other than "
                         f"0 and 1 ({_first_other(first)}): {left_out[primary]}")
    own = [v for v in OWN if v not in left_out]
    scores = {m: [_finite(data, c, f"score of model {m}:") for c in columns[m]] for m in names}
    if mu0 is None:
        m0 = m1 = np.zeros(len(w))
    else:
        m0, m1 = _finite(data, mu0, "mu0"), _finite(data, mu1, "mu1")
    e = None if propensity is None else _probability(data, propensity)
    groups = _groups(data, group)
    n_groups = int(groups.max()) + 1
    if n_groups < 2:
        raise ValueError(f"at least two resampling groups are needed; got {n_groups}")
    level = SHARE_LEVEL / len(names)
    for m in names if e is None else []:
        shares, p = resample.share_test(scores[m][0], w, groups)
        if np.isnan(p):
            raise ValueError(f"model {m}'s score falls in {len(shares)} deciles and the rows in {n_groups} resampling groups, "
                             "too few to test whether the treated share is the same in every decile, which needs at least "
                             "as many groups as deciles; every version assumes that each row had the same probability of "
                             "treatment, so give each row's probability as the propensity column")
        if p < level:
            raise ValueError(f"the treated share differs between deciles of model {m}'s score (p = {p:.2g} < {level:.2g}): "
                             f"{', '.join(f'{x:.3f}' for x in shares)} from the highest scores to the lowest; every version "
                             "assumes that each row had the same probability of treatment, so give each row's probability "
                             "as the propensity column")

    k = counts[names[0]]
    reported = [v for v in own if primary in (None, v)]
    perm = np.random.default_rng([20261115, 4, seed]).permutation(len(w))
    ranked = lambda s: (resample.Ranked(scores[m][s], w, y, m0, m1, perm, e, top, reported) for m in names)
    seed0 = list(ranked(0))
    point = resample.point_values(seed0)
    pairs = list(itertools.combinations(range(len(names)), 2))
    outcomes, decided_pairs, decided_references = _outcomes(y, w), [], []  # by share, then by pair or by model and reference
    for share in top:
        parts = [model.treated_part(share) for model in seed0]
        decided_pairs.append([_deciding(parts[a], parts[b], outcomes) for a, b in pairs])
        decided_references.append([[_deciding(part, np.full(len(w), all_or_none), outcomes) for all_or_none in (0.0, 1.0)]
                                   for part in parts])
    required = [w == 1, w == 0] + ([y == 1] if binary else [])
    with np.errstate(divide="ignore", invalid="ignore"):
        replicated = resample.replicate_values(seed0, groups, seed, replicates, processes, required)
    computed = [OWN.index(v) for v in reported] + list(range(len(OWN), replicated.shape[-1]))
    if not np.isfinite(replicated[..., computed]).all():
        lacks = "treated rows, control rows or outcomes of 1" if binary else "treated rows or control rows"
        raise ValueError(f"a half-sample of {n_groups // 2} of the {n_groups} groups lacks {lacks}, so a statistic is "
                         "undefined on it; the test set is too small")
    del seed0
    seeds = np.array([point] + [resample.point_values(ranked(s)) for s in range(1, k)])

    software = {"uplift-compare": metadata.version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__}
    library_versions = libraries and e is None and primary is None  # they take no weights; a named version stands alone
    out = {"rows": len(w), "treated": int(w.sum()), "groups": n_groups, "models": names, "seed columns": k,
           "replicates": replicates, "seed": seed, "outcome predictions": mu0 is not None,
           "treatment probabilities": e is not None,
           "software": software | (libraries.VERSIONS if library_versions else {}),
           "values": {v: {m: float(point[a, s]) for a, m in enumerate(names)} for s, v in enumerate(OWN)
                      if v in reported}}
    library = [v for v in LIBRARY if v not in left_out]
    if library_versions:
        lib = {m: libraries.library_versions(scores[m][0], w, y, perm, library) for m in names}
        out["values"] |= {v: {m: lib[m][v] for m in names} for v in library}
    if left_out:
        out["left out"] = {v: reason for v, reason in left_out.items() if v in OWN or library_versions}
        out["first value other than 0 and 1"] = first

    def family(difference, labels, same):
        """c*, a record per difference, `difference` taking an array (..., model, statistic) to (..., difference) in the
        order of `labels`, and a note on those that too few outcomes decide for a verdict. `same(p)`: whether the two sides
        of difference p treat the same rows, without which a difference of 0 with SE 0 is not identical."""
        d, by_seed = difference(point), difference(seeds)
        f = resample.family(d, difference(replicated), by_seed)
        rows = []
        for p, label in enumerate(labels):
            mdd, mdd_sim = resample.mdd(f["se"][p]), resample.mdd(f["se"][p], f["c"])
            identical = bool(f["identical"][p]) and same(p)
            few = label["outcomes"] < FEW_OUTCOMES and not identical
            rows.append(label | {"difference": float(d[p]), "se": float(f["se"][p]),
                                 "low": float(f["low"][p]), "high": float(f["high"][p]),
                                 "separated": 0 if few else int(f["separated"][p]), "few": few,
                                 "identical": identical, "seed values": [float(x) for x in by_seed[:, p]],
                                 "seed rule": bool(f["seed_rule"][p]) if k > 1 else None,
                                 "MDD": float(mdd), "MDD_sim": float(mdd_sim),
                                 "at sizes": [{"size": n, "MDD": float(resample.at_size(mdd, n_groups, n)),
                                               "MDD_sim": float(resample.at_size(mdd_sim, n_groups, n))} for n in sizes]})
        few = [f"{r['a']} - {r['b']}" + (f" at {r['share']:g}" if "share" in r else "") + f" ({r['outcomes']})"
               for r in rows if r["few"]]
        note = (f"few: fewer than {FEW_OUTCOMES} outcomes in the treated or in the control group decide these differences, so "
                f"they get no verdict, and their intervals can be too narrow: {', '.join(few)}")
        return {"c": f["c"], "pairs": rows} | ({"note": note} if few else {})

    i, j = [a for a, _ in pairs], [b for _, b in pairs]
    labels = [{"a": names[a], "b": names[b], "outcomes": min(map(len, outcomes))} for a, b in pairs]
    same_ranking = functools.cache(lambda p: _same_ranking(*(scores[names[m]][0] for m in pairs[p])))
    out["families"] = {v: family(lambda x, s=s: x[..., i, s] - x[..., j, s], labels, same_ranking)
                       for s, v in enumerate(OWN) if v in reported}
    if top:
        first_share, shares = len(OWN), np.array(top)

        def between(x):
            """Every pair of models at the first share, then at the next, and so on."""
            return np.concatenate([x[..., i, s] - x[..., j, s] for s in range(first_share, first_share + len(top))], axis=-1)

        def against(x):
            """Each model's shares against treating nobody, then against treating everybody, less the cost, which enters the
            second after the difference of the two sums, so that a difference no replicate changes stays constant."""
            value, everybody = x[..., first_share:-1], x[..., -1:]
            both = np.stack([value - cost * shares, value - everybody + cost * (1 - shares)], axis=-2)
            return both.reshape(*x.shape[:-2], -1)

        out["top"] = {"shares": top, "cost": cost,
                      "values": {m: [float(point[a, first_share + c] - cost * share) for c, share in enumerate(top)]
                                 for a, m in enumerate(names)},
                      "everybody": float(point[0, -1] - cost)}

        def top_family(difference, sides):
            """`sides`: the names of both, the share and what _deciding() gives for them, a tuple per difference."""
            labels = [{"a": a, "b": b, "share": share, "outcomes": number} for a, b, share, (number, _) in sides]
            return family(difference, labels, lambda p: sides[p][3][1])

        out["top"] |= top_family(between, [(names[a], names[b], share, decided) for share, of_share in zip(top, decided_pairs)
                                           for (a, b), decided in zip(pairs, of_share)])
        out["top"]["against"] = top_family(against, [
            (m, b, share, decided_references[c][a][side]) for a, m in enumerate(names)
            for side, b in enumerate(("nobody", "everybody")) for c, share in enumerate(top)])
    return out
