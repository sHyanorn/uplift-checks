"""compare(): the own versions of each model and, per version, every paired difference with its standard
error, simultaneous 95% interval, seed rule and detectable differences (registration Sections 5.2 and 5.5);
on request, the same for the value of treating each model's top share of rows (H5 of Section 8), between models and
against treating nobody and treating everybody."""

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
MISSES = 2  # the largest `misses` at which a difference gets a verdict (DECISIONS.md D028)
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


def _position(score):
    """Each row's place in the ranking from 0 to 1, that of the middle row for a tie block: the average over all shares of
    the part of the row that lies outside the top share."""
    order, ends = tie_blocks(score)
    first = np.r_[0, ends[:-1] + 1]
    place = np.empty(len(score))
    place[order] = np.repeat((first + ends + 1) / (2 * len(score)), ends + 1 - first)
    return place


def _terms(y, w, e):
    """For _skewness(): each row's outcome less its arm's median, over the standard deviation of its treatment, and the
    same times the mean and the standard deviation of the cube that a new draw of its treatment gives."""
    v = e * (1 - e)
    outcome = (y - np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))) / np.sqrt(v)
    return outcome, outcome * (1 - 2 * e) / np.sqrt(v), outcome * (1 - 3 * v) / v


def _skewness(one, other, terms, groups):
    """For two sides, each the part of every row that it treats: the skewness of their difference over the square root of
    the number of groups, as the root mean square over new draws of the treatments, the outcomes as they are (DECISIONS.md
    D028); None if no outcome decides the difference."""
    u, mean, spread = (np.bincount(groups, (one - other) * term) for term in terms)
    second = np.sum(u**2)
    return float(np.sqrt((np.sum(u**2 * mean)**2 + np.sum((u**2 * spread)**2)) / second**3)) if second else None


def _misses(skewness, c):
    """How many times as often as it says an interval of c standard errors misses on one side, for a difference with this
    skewness: 1 plus the first term of the Edgeworth expansion of the studentised mean (Hall 1992) over the normal tail."""
    # the normal density at c over the tail beyond it, near c where both are too small for a float
    hazard = math.sqrt(2 / math.pi) * math.exp(-c**2 / 2) / math.erfc(c / math.sqrt(2)) if c < 30 else c
    return 1 + skewness * (2 * c**2 + 1) / 6 * hazard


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
    differences from treating nobody and from treating everybody at every share. A difference whose outcomes are so few or so
    skewed that its interval misses on one side more than MISSES times as often as it says gets no verdict, `few` in place of
    a separation, and its family a `note` (DECISIONS.md D028).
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
    terms = _terms(y, w, np.full(len(w), w.mean()) if e is None else e)
    decide = lambda one, other: (_skewness(one, other, terms, groups), np.array_equal(one, other))
    places = [_position(scores[m][0]) for m in names]
    ranked_pairs = [decide(places[a], places[b]) for a, b in pairs]
    top_pairs, references = [], []  # by share, then by pair or by model and reference
    for share in top:
        parts = [model.treated_part(share) for model in seed0]
        top_pairs.append([decide(parts[a], parts[b]) for a, b in pairs])
        references.append([[decide(part, np.full(len(w), all_or_none)) for all_or_none in (0.0, 1.0)] for part in parts])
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

    def family(difference, labels, decided):
        """c*, a record per difference, `difference` taking an array (..., model, statistic) to (..., difference) in the
        order of `labels`, and a note on those that get no verdict. `decided`: for each, its _skewness() and whether its two
        sides treat the same rows, without which a difference of 0 with SE 0 is not identical."""
        d, by_seed = difference(point), difference(seeds)
        f = resample.family(d, difference(replicated), by_seed)
        c, rows = f["c"], []
        for p, (label, (skewness, same)) in enumerate(zip(labels, decided, strict=True)):
            mdd, mdd_sim = resample.mdd(f["se"][p]), resample.mdd(f["se"][p], c)
            identical = bool(f["identical"][p]) and same
            misses = None if skewness is None or c == 0 else _misses(skewness, c)
            few = not identical and (misses is None or misses > MISSES)
            rows.append(label | {"misses": misses, "difference": float(d[p]), "se": float(f["se"][p]),
                                 "low": float(f["low"][p]), "high": float(f["high"][p]),
                                 "separated": 0 if few else int(f["separated"][p]), "few": few,
                                 "identical": identical, "seed values": [float(x) for x in by_seed[:, p]],
                                 "seed rule": bool(f["seed_rule"][p]) if k > 1 else None,
                                 "MDD": float(mdd), "MDD_sim": float(mdd_sim),
                                 "at sizes": [{"size": n, "MDD": float(resample.at_size(mdd, n_groups, n)),
                                               "MDD_sim": float(resample.at_size(mdd_sim, n_groups, n))} for n in sizes]})
        few = [f"{r['a']} - {r['b']}" + (f" at {r['share']:g}" if "share" in r else "")
               + (" (no outcome)" if r["misses"] is None else f" ({r['misses']:.1f})") for r in rows if r["few"]]
        note = ("few: the outcomes that decide these differences are too few or too skewed for a verdict, as the interval misses on "
                f"one side more than {MISSES:g} times as often as it says: {', '.join(few)}")
        return {"c": c, "pairs": rows} | ({"note": note} if few else {})

    i, j = [a for a, _ in pairs], [b for _, b in pairs]
    labels = [{"a": names[a], "b": names[b]} for a, b in pairs]
    out["families"] = {v: family(lambda x, s=s: x[..., i, s] - x[..., j, s], labels, ranked_pairs)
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

        out["top"] |= family(between, [label | {"share": share} for share in top for label in labels],
                             list(itertools.chain(*top_pairs)))
        sides = [(a, side, c) for a in range(len(names)) for side in range(2) for c in range(len(top))]
        out["top"]["against"] = family(
            against, [{"a": names[a], "b": ("nobody", "everybody")[side], "share": top[c]} for a, side, c in sides],
            [references[c][a][side] for a, side, c in sides])
    return out
