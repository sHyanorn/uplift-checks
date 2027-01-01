"""compare(): the own versions of each model and, per version, every paired difference with its standard
error, simultaneous 95% interval, seed rule and detectable differences (registration Sections 5.2 and 5.5);
on request, the same for the value of treating each model's top share of rows (H5 of Section 8), between models and
against treating nobody and treating everybody; and the answer that these rows give, in words."""

import itertools
import math
import multiprocessing
import os
import sys
from importlib import metadata

import numpy as np
import pandas as pd

from . import checks, draws, resample
from .answer import answer
from .metrics import LIBRARY, OWN

try:
    from . import libraries
except ModuleNotFoundError as error:  # the `libraries` extra is not installed
    if error.name not in ("causalml", "sklift"):
        raise
    libraries = None

REPLICATES = resample.REPLICATES
SHARE_LEVEL = 0.005  # of the share test, over all models of a call (DECISIONS.md D014)
REFERENCES = ("nobody", "everybody")  # what each model's top shares are set against, so no name for a model
LEFT_OUT = {  # versions left out for an outcome with values other than 0 and 1, and why (DECISIONS.md D020)
    "V2*": "its perfect ranking needs an outcome of 0 or 1",
    "V5": "it divides by q(1), which such an outcome can put near or below 0",
    "V2": "scikit-uplift needs an outcome of 0 or 1",
    "V8": "scikit-uplift needs an outcome of 0 or 1",
}


def _names(columns, most=40):
    """The names of columns, for a message."""
    names = [str(c) for c in columns]
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _column(data, name, role):
    if name not in data.columns:
        raise ValueError(f"{role} column {name!r} is not in the data, which has {_names(data.columns)}")
    return data[name]


def _shown(value):
    return repr(value) if isinstance(value, str) else str(value)


def _refuse(values, bad, role, name, expected):
    """The cells without a value and the other values that are not `expected`, each counted, with the row of the first by its label in the
    data. pandas reads marks such as #N/A as it does an empty cell."""
    empty, said = values.isna().to_numpy(), []
    for of, one, many in ((bad & empty, "cell that is empty or marked as missing, such as #N/A", "cells that are empty or marked as missing, such as #N/A"),
                          (bad & ~empty, f"value that is not {expected}", f"values that are not {expected}")):
        if of.any():
            i = int(np.argmax(of))
            shown = "" if empty[i] else f"{_shown(values.iloc[i])} "
            said.append(f"{of.sum():,} {one if of.sum() == 1 else many}, the first {shown}in row {values.index[i]}")
    raise ValueError(f"{role} column {name!r} has {' and '.join(said)}; every row needs {expected}")


def _number(data, name, role, expected="a number", fits=np.isfinite):
    values = _column(data, name, role)
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        bad = ~fits(x)
    if bad.any():
        _refuse(values, bad, role, name, expected)
    return x


def _treatment(data, name):
    """The treatment, 0 or 1 in every row. A column that names the groups gets a message that says how to write them."""
    values = _column(data, name, "treatment")
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if np.isin(x, (0.0, 1.0)).all():
        return x.astype(np.int64)
    counts = values.value_counts()
    said = ", ".join(f"{_shown(v)} ({n:,} rows)" for v, n in counts.iloc[:5].items()) + (", ..." if len(counts) > 5 else "")
    if len(counts) > 2:
        raise ValueError(f"treatment column {name!r} has {len(counts):,} different values: {said}. A comparison takes two groups: for each two "
                         "of them keep their rows only, and write 0 for the group without the treatment, or with the usual one, and 1 for the other")
    if len(counts) == 2 and not set(x[np.isfinite(x)]) & {0.0, 1.0}:
        raise ValueError(f"treatment column {name!r} has the values {said}; write 0 for the group without the treatment and 1 for the other")
    return _refuse(values, ~np.isin(x, (0.0, 1.0)), "treatment", name, "0 or 1")


def _outcome(data, name):
    """The outcome and, if it is real-valued, the row and value of its first value other than 0 and 1. An outcome is
    binary when every value is 0 or 1, and real-valued, every value a finite number, otherwise."""
    x = _number(data, name, "outcome")
    other = ~np.isin(x, (0.0, 1.0))
    if not other.any():
        return x.astype(np.int64), None
    i = int(np.argmax(other))
    return x, {"row": i, "value": float(x[i])}


def _exact(x):
    """A number as `:g` writes it when that is exact, such as 2 for 2.0, and in full otherwise."""
    return f"{x:g}" if float(f"{x:g}") == x else repr(float(x))


def _first_other(first, index):
    """In words, the value of a real-valued outcome's first value other than 0 and 1, and the label of its row."""
    return f"the first is {_exact(first['value'])} in row {index[first['row']]}"


def _strata(data, name, w):
    """The treated share of the part of the test that each row lies in, and that of each part by its value of the column."""
    values = _column(data, name, "strata")
    code, parts = pd.factorize(values)
    if (code < 0).any():
        _refuse(values, code < 0, "strata", name, "a value")
    share = np.bincount(code, w) / np.bincount(code)
    if (one := np.isin(share, (0, 1))).any():
        k = int(np.argmax(one))
        raise ValueError(f"{one.sum():,} of the {len(parts):,} values of strata column {name!r} have rows of one group only, such as {_shown(parts[k])} with "
                         f"{'treated' if share[k] else 'control'} rows only, so nothing there can be compared: leave out these rows, or name "
                         "a column with larger parts")
    return share[code], {str(v): float(x) for v, x in zip(parts, share)}


def _groups(data, name):
    """Resampling groups numbered by their first row, as the study numbers groups of identical rows."""
    if name is None:
        return np.arange(len(data))
    values = _column(data, name, "group")
    codes = pd.factorize(values)[0]
    if (codes < 0).any():
        _refuse(values, codes < 0, "group", name, "a group label")
    return codes.astype(np.int64)


def _whole(value, name, least):
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}; got {value!r}")
    return int(value)


def _share(value):
    if isinstance(value, bool) or not 0 < value <= 1:
        percent = f"; for {value:g}% give {value / 100:g}" if 1 < value <= 100 else ""
        raise ValueError(f"a top share must be above 0 and at most 1; got {value!r}{percent}")
    return float(value)


def compare(data, treatment, outcome, models, mu0=None, mu1=None, group=None, sizes=(), replicates=REPLICATES,
            seed=0, processes=1, propensity=None, primary=None, top=(), cost=0, strata=None):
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
    library versions, which take no weights, are then left out. If every group lies in one arm, the groups are taken to have
    been treated as a whole, and the rows of each need one probability. Without the column every row is taken to have had the same
    probability, and compare() stops when the treated share differs between the deciles of a model's score
    (`resample.share_test`, p below SHARE_LEVEL over the number of models) or there are fewer groups than deciles.
    `primary`: optional name of one of the eight own versions, chosen before the results are seen; the output then
    holds only its values and its family. `top`: optional shares of the rows, above 0 and at most 1; for each, every
    model's value of treating that share of the rows with its highest scores, per row of the test set and less `cost`
    for each treated row (in units of the outcome), the family of every pair at every share, and the family of each model's
    differences from treating nobody and from treating everybody at every share, whose last is everybody less nobody. The two critical values of a family, `c`, one for
    the lower ends of its intervals and one for the upper ends, come from new draws of the treatments (DECISIONS.md D029). A
    difference that no outcome decides or whose standard error is 0 is `few`: it gets no verdict and no interval, and its family a
    `note`. Those from nobody and everybody have wider standard errors where few people decide them, and draws in which a treatment earns `cost` (D049). `strata`: optional column of the parts of the test, such as
    the week or the country, that each had a treated share of its own, which then is the probability of treatment of its rows (D034).
    The output's `answer` says in words what the rows say (D031), and its `notes` what in the data can make them wrong; `columns of two values`
    names those between whose values the treated share differs, which the test itself may have made (D057). compare() stops when
    rows with the same scores were treated alike, as those of one customer are, and `group` is not given (D033).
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
        one, most = min(counts, key=counts.get), max(counts.values())
        raise ValueError(f"every model needs the same number of score columns, at least one: {', '.join(f'{m} has {n}' for m, n in counts.items())}"
                         + (f". If {one} has no training seeds, as a rule has none, give its column {most} times: --model {one}={','.join(map(str, columns[one] * most))}"
                            if counts[one] == 1 else ""))
    if (mu0 is None) != (mu1 is None):
        raise ValueError("give both mu0 and mu1, or neither")
    if primary is not None and primary not in OWN:
        raise ValueError(f"primary must be one of {', '.join(OWN)}; got {primary!r}")
    replicates, seed, processes = _whole(replicates, "replicates", 2), _whole(seed, "seed", 0), _whole(processes, "processes", 1)
    if propensity is not None and strata is not None:
        raise ValueError("give the propensity or the strata, not both: with strata the probability of a row is the treated share of its part")
    for role, of in {"the outcome": [outcome], "the treatment": [treatment], **{f"a score of model {m}": c for m, c in columns.items()}}.items():
        if strata in of:
            raise ValueError(f"strata column {strata!r} is {role}; name a column that was set before anybody was treated, such as the week or the country")
    sizes = [_whole(s, "a planned test size", 1) for s in sizes]
    if np.ndim(top) != 1:
        raise TypeError(f"top takes a list of shares, such as [0.1]; got {top!r}")
    top = [_share(k) for k in top]
    if isinstance(cost, bool) or not 0 <= cost < math.inf:
        raise ValueError(f"cost must be a finite number of at least 0; got {cost!r}")
    if cost and not top:
        raise ValueError(f"cost {cost!r} needs at least one top share to apply to")
    cost = float(cost)
    if top and (taken := set(names) & set(REFERENCES)):
        raise ValueError(f"with top shares {min(taken)!r} is a row of their table; give that model another name")
    if processes > 1 and "forkserver" not in multiprocessing.get_all_start_methods():
        raise ValueError(f"processes={processes} needs the forkserver start method, which this platform lacks; use 1")
    main = sys.modules["__main__"]
    script = getattr(main, "__file__", None)
    if processes > 1 and getattr(main, "__spec__", None) is None and script is not None and not os.path.isfile(script):
        raise ValueError(f"processes={processes} starts workers from a fork server, which imports the calling script "
                         f"from its file, and {script!r} is not a file; run the script from a file or use processes=1")

    w = _treatment(data, treatment)
    if w.min() == w.max():
        raise ValueError(f"treatment column {treatment!r} has only the value {w[0]}; both arms are needed")
    y, first = _outcome(data, outcome)
    binary = first is None
    if y.min() == y.max():
        raise ValueError(f"outcome column {outcome!r} has only the value {y[0]}; "
                         + ("both outcomes are needed" if binary else "two values are needed"))
    if binary and cost >= 1:
        raise ValueError(f"cost {cost:g} can never pay, as treating a person brings at most 1 {outcome!r}, which is 0 or 1; give the cost (--cost) in units "
                         f"of {outcome!r}: what treating a person costs, divided by what a 1 in {outcome!r} is worth")
    left_out = {} if binary else LEFT_OUT
    if primary in left_out:
        raise ValueError(f"version {primary} is not defined for outcome column {outcome!r}, which has values other than "
                         f"0 and 1 ({_first_other(first, data.index)}): {left_out[primary]}")
    own = [v for v in OWN if v not in left_out]
    scores = {m: [_number(data, c, f"score of model {m}:") for c in columns[m]] for m in names}
    if mu0 is None:
        m0 = m1 = np.zeros(len(w))
    else:
        m0, m1 = _number(data, mu0, "mu0"), _number(data, mu1, "mu1")
        if np.abs(y - np.where(w == 1, m1, m0)).max() <= 1e-9 * np.ptp(y):
            raise ValueError(f"the outcome predictions, mu0 column {mu0!r} and mu1 column {mu1!r}, equal outcome column {outcome!r} in every "
                             "row, so they were made from it and leave no error to judge a difference by; give the predictions of models "
                             "fitted on other data")
    e, by_part = None, None
    if propensity is not None:
        e = _number(data, propensity, "propensity", "a number above 0 and below 1", lambda x: (x > 0) & (x < 1))
    if strata is not None:
        e, by_part = _strata(data, strata, w)
    groups = _groups(data, group)
    n_groups = int(groups.max()) + 1
    if n_groups < 2:
        raise ValueError(f"at least two resampling groups are needed; got {n_groups}")
    if e is not None and draws.alike(w, groups).all() and not (one := draws.alike(e, groups)).all():
        of = groups == np.argmin(one)
        label = _shown(data[group].iloc[int(np.argmax(of))])
        if strata is not None:
            raise ValueError(f"group {label} of column {group!r} has rows in several parts of strata column {strata!r}, and no group has treated and "
                             "control rows, so the groups are taken to have been treated as a whole: name as strata a column with one value "
                             "for each group, such as the week in which it was assigned; if each row was treated on its own, leave out the group")
        raise ValueError(f"group {label} of column {group!r} needs one probability of treatment, "
                         f"and its rows have from {e[of].min()} to {e[of].max()} in propensity column {propensity!r}: no group has treated "
                         "and control rows, so the groups are taken to have been treated as a whole; if each row was treated on its own, "
                         "leave out the group")
    chance = np.full(len(w), w.mean()) if e is None else e
    named = {treatment, outcome, mu0, mu1, group, propensity, strata, *(c for cs in columns.values() for c in cs)}
    uneven, two = checks.drifts(data, named, w, chance, groups), checks.uneven(data, named, w, chance, groups, checks.TWO)
    differing = "".join(f"; {text}" for text in [*uneven, *checks.words(two)])
    it = "it" if strata is None else f"it and column {strata!r}, joined into one column,"
    notes = [f"{text}. Was this column set before anybody was treated? Then the verdicts can be wrong: run again with {it} as the strata (--strata). "
             "If it was filled in later, as the number of orders is, do not name it, and ignore this line" for text in uneven]
    if len(uneven) > 1:
        notes.append("the strata take one column: if several of these were set before anybody was treated, join them into one, such as week and country")
    if group is None:
        same, stop = checks.repeated(data, [x for of in scores.values() for x in of] + ([] if mu0 is None else [m0, m1]), w, chance)
        if stop:
            raise ValueError(f"{same}. If each row was treated on its own, give as the group a column with another label in every row")
        notes += [same] if same else []
    hidden = checks.untreated(y, w, groups) if top and not binary else None
    notes += [hidden] if hidden else []
    swapped = f"Do columns {treatment!r} and {outcome!r} hold the treatment and the outcome, or the other way round? " if binary else ""
    customers = "" if group else "Does one customer have several rows? Then name the column that holds the customer as the group (--group). "
    cuts = {} if propensity is None else {f"propensity column {propensity!r}": resample.deciles(e)} | {
        f"model {m}'s score": resample.deciles(scores[m][0]) for m in names}
    if cuts and (found := checks.unlike(w, e, groups, cuts)):
        where, treated, expected = found
        raise ValueError(f"{where}treatment column {treatment!r} has {treated:,.0f} treated rows, and the probabilities in propensity column {propensity!r} "
                         f"add up to {expected:,.0f}, further apart than chance brings them{differing}. {swapped}"
                         f"Is {propensity!r} the probability of being treated, or that of being left out? {customers}Are all the people of the test "
                         "in the file, treated or not? "
                         + ("If the probability" if np.ptp(e) == 0 else "If everybody had the same probability, leave the propensity out. If it") + " differed between "
                         "weeks, campaigns or countries that were set before anybody was treated, name that column as the strata (--strata) instead")
    level = SHARE_LEVEL / len(names)
    for m in names if propensity is None else []:
        shares, p = resample.share_test(scores[m][0], w, groups, *([] if e is None else [e]))
        if np.isnan(p) and e is None:
            raise ValueError(f"model {m}'s score falls in {len(shares)} deciles and the rows in {n_groups} resampling groups, "
                             "too few to test whether the treated share is the same in every decile, which needs at least "
                             "as many groups as deciles; every version assumes that each row had the same probability of "
                             "treatment, so give each row's probability as the propensity column, but only if each row was really drawn with it")
        if p < level:
            raise ValueError(f"the treated share differs between deciles of model {m}'s score (p = {p:.2g} < {level:.2g}): "
                             f"{', '.join(f'{x:.3f}' for x in shares)} from the highest scores to the lowest. "
                             + swapped + customers
                             + "Did the share differ between weeks, campaigns or countries that were set before anybody was treated? Then name "
                             + ("that column" if strata is None else f"a column that joins it with {strata!r}")
                             + f" as the strata (--strata){differing}. "
                             + ("Such a column is the likeliest cause, unless the test made it, such as a visit. " if differing else "")
                             + ("If none of this holds, the probability of being treated changes with the score in this file, by more than chance brings. Then give the "
                                "probability with which each row was really drawn as the propensity (--propensity)" + (" and leave out the strata" if e is not None else "")
                                + ". One probability for every row does not fit. Without the real ones and without the column by which people were split, this file "
                                "cannot compare the models"
                                if p < checks.LEVEL else
                                f"If none of this holds, it can be chance, which stops about 1 in {1 / SHARE_LEVEL:.0f} sound files: give the probability with which each row was treated"
                                + (", such as 0.5 in every row, as the propensity (--propensity)" if e is None else " as the propensity (--propensity) and leave out the strata")
                                + ", but only if each row was really drawn with it"))

    k = counts[names[0]]
    reported = [v for v in own if primary in (None, v)]
    perm = np.random.default_rng([20261115, 4, seed]).permutation(len(w))
    ranked = lambda s: (resample.Ranked(scores[m][s], w, y, m0, m1, perm, e, reported) for m in names)
    seed0 = list(ranked(0))
    point = resample.point_values(seed0)
    pairs = list(itertools.combinations(range(len(names)), 2))
    required = [w == 1, w == 0] + ([y == 1] if binary else [])
    with np.errstate(divide="ignore", invalid="ignore"):
        replicated = resample.replicate_values(seed0, groups, seed, replicates, processes, required)
    computed = [OWN.index(v) for v in reported]
    if not np.isfinite(replicated[..., computed]).all():
        lacks = "treated rows, control rows or outcomes of 1" if binary else "treated rows or control rows"
        raise ValueError(f"a half-sample of {n_groups // 2} of the {n_groups} groups lacks {lacks}, so a statistic is "
                         "undefined on it; the test set is too small")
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
    if by_part:
        out["strata"] = by_part
    if left_out:
        out["left out"] = {v: reason for v, reason in left_out.items() if v in OWN or library_versions}
        out["first value other than 0 and 1"] = first

    def family(d, by_seed, se, same, decided, t, labels):
        """The critical values, a record per difference `d` in the order of `labels`, and a note on those that are `few`.
        `by_seed`: their values for each score column; the others as draws.draw() gives them."""
        c, alone = draws.critical(t, se > 0)
        f, rows = resample.family(d, se, c, by_seed), []
        given = lambda x, few: None if few else float(x)  # a difference that is `few` has no interval and no detectable difference
        for p, label in enumerate(labels):
            mdd, mdd_sim = ((x + 0.84) * se[p] for x in (alone[p], max(c)))
            few = not (same[p] or decided[p] and se[p] > 0)
            rows.append(label | {"difference": float(d[p]), "se": float(se[p]),
                                 "low": given(f["low"][p], few), "high": given(f["high"][p], few),
                                 "separated": 0 if few else int(f["separated"][p]), "few": few,
                                 "identical": bool(same[p]), "seed values": [float(x) for x in by_seed[:, p]],
                                 "seed rule": bool(f["seed_rule"][p]) if k > 1 else None,
                                 "MDD": given(mdd, few), "MDD_sim": given(mdd_sim, few),
                                 "at sizes": [{"size": n, "MDD": given(resample.at_size(mdd, n_groups, n), few),
                                               "MDD_sim": given(resample.at_size(mdd_sim, n_groups, n), few)} for n in sizes]})
        few = [f"{r['a']} - {r['b']}" + (f" at {r['share']:g}" if "share" in r else "") for r in rows if r["few"]]
        note = f"few: no outcome decides these differences, or their SE is 0: {', '.join(few)}"
        return {"c": c, "pairs": rows} | ({"note": note} if few else {})

    i, j = np.array(pairs).T
    labels = [{"a": names[a], "b": names[b]} for a, b in pairs]
    placed = [[draws.Placed(scores[m][s]) for m in names] for s in range(k if top else 1)]
    drawn = lambda weights, count, rest, gain, **options: draws.draw(weights, count, y, rest, gain, w, chance, groups,
                                                                     draws.DRAWS * replicates, seed, **options)
    predicted, gain = np.where(w == 1, m1, m0), m1 - m0
    arm_mean = np.where(w == 1, *(np.average(y[arm], weights=1 / p[arm]) for arm, p in ((w == 1, chance), (w == 0, 1 - chance))))
    out["families"], forms = {}, {}
    for s, v in enumerate(OWN):
        if v not in reported:
            continue
        form = draws.FORM[v]
        if form not in forms:
            def weights(rows, form=form):
                of = np.array([model.weight(form, rows) for model in placed[0]])
                return of[i] - of[j]
            forms[form] = drawn(weights, len(pairs), *((y - arm_mean, 0 * y) if form == "places" else (y - predicted, gain)))[1:]
        d, by_seed, by_replicate = (x[..., i, s] - x[..., j, s] for x in (point, seeds, replicated))
        out["families"][v] = family(d, by_seed, resample.standard_error(by_replicate), *forms[form], labels)
    if top:
        shares = np.array(top)

        def differences(x):
            """From values (..., model, share, row): every pair of models at the first share, then at the next, and so on; then each
            model's shares less nobody, then less everybody, whose value is the last share's; and last everybody less nobody."""
            between = (x[..., i, :-1, :] - x[..., j, :-1, :]).swapaxes(-3, -2)
            against = np.stack([x[..., :-1, :], x[..., :-1, :] - x[..., -1:, :]], axis=-3)
            return np.concatenate([part.reshape(*x.shape[:-3], -1, x.shape[-1]) for part in (between, against, x[..., :1, -1:, :])], axis=-2)

        parts = lambda rows: np.array([[model.part(share, rows) for share in (*top, 1)] for model in placed[0]])
        costs = differences(np.broadcast_to(cost * np.r_[shares, 1][:, None], (len(names), len(top) + 1, 1)))[:, 0]
        cut = len(top) * len(pairs)  # the pairs of models before those against nobody and everybody
        tables = [drawn(lambda rows, at=at: differences(parts(rows))[at], n, y - predicted, gain, **options)
                  for at, n, options in ((slice(cut), cut, {"beside": len(costs) - cut}), (slice(cut, None), len(costs) - cut, {"cost": cost}))]
        value = np.array([draws.share_values(of_seed, top, y, m0, m1, w, chance) for of_seed in placed])  # seed, model, share
        by_seed = differences(value[..., None])[..., 0] - costs
        out["top"] = {"shares": top, "cost": cost,
                      "values": {m: (value[0, a, :-1] - cost * shares).tolist() for a, m in enumerate(names)},
                      "everybody": float(value[0, 0, -1] - cost)}
        out["top"] |= family(by_seed[0, :cut], by_seed[:, :cut], *tables[0], [label | {"share": share} for share in top for label in labels])
        out["top"]["against"] = family(by_seed[0, cut:], by_seed[:, cut:], *tables[1], [
            {"a": m, "b": b, "share": share} for m in names for b in REFERENCES for share in top] + [{"a": "everybody", "b": "nobody", "share": 1.0}])
    out["notes"] = notes
    if two:
        out["columns of two values"] = {str(column): {str(v): x for v, x in share.items()} for column, share in two.items()}

    def cut(m, share):
        """How many people have the same score at the cut of a model's top share, how many of these are treated, and the score."""
        tied, treat = placed[0][names.index(m)].cut(share)
        return len(tied), treat, _exact(scores[m][0][tied[0]]) if len(tied) else None

    out["answer"] = answer(out, outcome, treatment, bool(uneven), bool(hidden), cut)
    return out
