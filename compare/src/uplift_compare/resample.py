"""Half-sample replicates, standard errors, simultaneous intervals and detectable differences (Section 5.5).

Copied from ranking/src/uplift_ranking/resample.py at 2c8dcb0, with the budget values of H5 at the shares
given (`top`) and the value of treating every row, from the scores of V6 and V11 only, without the unused
`interval` and `separated`, with `family` from propositions.py, with each call's models passed to its own
workers in place of a module variable, with row weights from a propensity when one is given, with V2* and V5
left as NaN for an outcome with values other than 0 and 1, with the test of the treated share that compare()
runs before the replicates (`share_test`), and with only the versions asked for computed. Each model is
ranked once on the full set of rows. A replicate keeps a subset of the rows in that ranking, and every
statistic is recomputed on it (including the treated share and the perfect curve of V2*) from cumulative sums
over the kept rows.
"""

import itertools
import logging
import math
import multiprocessing
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .metrics import OWN, area, permuted_order, ratio, tie_blocks

REPLICATES = 2000
log = logging.getLogger("uplift_compare")
STATISTICS = OWN
CURVES = ("V2*", "V3", "V5", "V9")  # the versions computed from the counts of rows and the sums of outcomes in a ranking
RATES = ("V6", "V11")  # those computed from the AIPW scores in a ranking
PERCENT = np.arange(1, 101) / 100


def replicate_rows(group, unit, r):
    """Rows of replicate r of unit u: the groups default_rng([20261115, 1, u, r]).choice(G, G // 2, replace=False)."""
    n_groups = int(group.max()) + 1
    chosen = np.zeros(n_groups, dtype=bool)
    chosen[np.random.default_rng([20261115, 1, unit, r]).choice(n_groups, n_groups // 2, replace=False)] = True
    return chosen[group]


def kept_ends(kept, ends):
    """For the blocks ending at `ends` that keep a row: the index in `kept` of their last kept row."""
    last = np.searchsorted(kept, ends, side="right") - 1
    return last[np.diff(last, prepend=-1) > 0]


class Ranked:
    """One model's score on a fixed set of rows, ranked once for evaluation on any subset of them.

    With `propensity`, each row's probability of treatment e, every count of rows and sum of outcomes is weighted:
    a treated row by s / e and a control row by (1 - s) / (1 - e), s the treated share of all rows. Positions in
    the ranking still count rows. `top`: shares of the rows; after STATISTICS, statistics() gives the value of
    treating each share of the rows with the highest scores (H5), then that of treating every row. `versions`: those of
    STATISTICS to compute; the others are NaN, and the arrays that only they use are left out. With an outcome other
    than 0 or 1, V2* and V5 are NaN (DECISIONS.md D020).
    """

    def __init__(self, score, w, y, mu0, mu1, perm, propensity=None, top=(), versions=STATISTICS):
        w, y = w.astype(float), y.astype(float)
        self.binary = bool(np.isin(y, (0.0, 1.0)).all())
        self.rows = len(w)
        self.top = np.array(top, dtype=float)
        self.versions = tuple(versions)
        self.weighted = propensity is not None
        weight = np.where(w == 1, w.mean() / propensity, (1 - w.mean()) / (1 - propensity)) if self.weighted else 1.0
        # N_T, Y_T, Y_C and, with weights, N_C, which is k - N_T without them; then the AIPW terms
        counts = {"n_t": lambda: weight * w, "y_t": lambda: weight * w * y, "y_c": lambda: weight * (1 - w) * y}
        if self.weighted:
            counts["n_c"] = lambda: weight * (1 - w)
        terms = {"n_t": counts["n_t"], "s_a": lambda: mu1 - mu0, "s_b": lambda: weight * w * (y - mu1),
                 "s_c": lambda: weight * (1 - w) * (y - mu0)}
        summed = (counts if self._wants(*CURVES) else {}) | (terms if self._wants(*RATES) else {})
        self.summed = list(summed)  # the columns whose cumulative sums the versions use
        self.columns = self.columns4 = self.arms = None
        if summed or len(self.top):
            self.order, self.ends = tie_blocks(score)
            self.columns = {name: column()[self.order] for name, column in
                            (summed | (terms if len(self.top) else {})).items()}
        if self._wants("V4"):
            self.order4 = permuted_order(score, perm)
            self.columns4 = {name: column()[self.order4] for name, column in counts.items()}
        if self._wants("V10"):
            self.arms = []
            for arm in (1, 0):
                rows = np.flatnonzero(w == arm)
                order, ends = tie_blocks(score[rows])
                rows = rows[order]
                self.arms.append((rows, ends, weight[rows] * y[rows], weight[rows]) if self.weighted
                                 else (rows, ends, y[rows], None))

    def _wants(self, *versions):
        return not set(versions).isdisjoint(self.versions)

    def statistics(self, rows):
        """The values of STATISTICS, NaN for those not in `versions`, then of the `top` shares and of everybody, on the
        rows where `rows` (boolean, file order) is True."""
        values, shares = dict.fromkeys(STATISTICS, math.nan), []
        if self.columns:
            kept = np.flatnonzero(rows[self.order])
            at = kept_ends(kept, self.ends)
            columns = {name: column[kept] for name, column in self.columns.items()}
            sums = {name: np.cumsum(columns[name])[at] for name in self.summed}
            if self._wants(*CURVES):
                values |= self._curves(at, sums)
            if self._wants(*RATES):
                values |= self._rates(at, sums)
            if len(self.top):
                shares = self._top_values(kept, at, columns)
        if self.columns4:
            values["V4"] = self._v4(rows)
        if self.arms:
            values["V10"] = self._v10(rows)
        return np.array([*values.values(), *shares])

    def _curves(self, at, sums):
        """V3, V2*, V5 and V9, those in `versions`."""
        k = at + 1.0
        n, values = k[-1], {}
        n_t, y_t, y_c = sums["n_t"], sums["y_t"], sums["y_c"]
        n_c, treated = sums["n_c"] if self.weighted else k - n_t, n_t[-1]
        if self._wants("V2*", "V3", "V5"):
            q = (y_t - y_c * ratio(n_t, n_c)) / n
            v3 = area(k / n, q)
            if self._wants("V3"):
                values["V3"] = v3
            if self.binary and self._wants("V2*"):
                # The perfect ranking: treated responders first, control responders last; its blocks are as wide as
                # their weight, which is their number of rows without a propensity.
                total = treated + n_c[-1]
                perfect_k = np.array([y_t[-1], total - y_c[-1], total])
                perfect_q = np.array([y_t[-1], y_t[-1], y_t[-1] - y_c[-1] * ratio(treated, n_c[-1])]) / total
                values["V2*"] = v3 / area(perfect_k / total, perfect_q)
            if self.binary and self._wants("V5"):
                values["V5"] = ratio(v3, q[-1])
        if self._wants("V9"):
            values["V9"] = area(k / n, (ratio(y_t, n_t) - ratio(y_c, n_c)) * k / n)
        return values

    def _rates(self, at, sums):
        """V6 and V11, those in `versions`: tie blocks at their mean gamma, summed row by row in closed form: block b
        holds rows before + 1, ..., before + size, where the cumulative sum is g_before + j * mean."""
        k = at + 1.0
        n, values = k[-1], {}
        e = sums["n_t"][-1] / n
        g = sums["s_a"] + sums["s_b"] / e - sums["s_c"] / (1 - e)
        size = np.diff(k, prepend=0)
        before, g_before = k - size, g - np.diff(g, prepend=0)
        mean, g_all = (g - g_before) / size, g[-1] / n
        if self._wants("V6"):
            triangle = size * (size + 1) / 2
            values["V6"] = np.sum(size * g_before + mean * triangle - g_all * (size * before + triangle)) / n**2
        if self._wants("V11"):
            harmonic = np.diff(np.cumsum(1.0 / np.arange(1, at[-1] + 2))[at], prepend=0)
            values["V11"] = np.sum(size * mean + (g_before - before * mean) * harmonic - size * g_all) / n
        return values

    def _v4(self, rows):
        kept = np.flatnonzero(rows[self.order4])
        sums = {name: np.cumsum(column[kept]) for name, column in self.columns4.items()}
        k = np.arange(1.0, len(kept) + 1)
        n_c = sums["n_c"] if self.weighted else k - sums["n_t"]
        return area(k / len(kept), (sums["y_t"] - sums["y_c"] * ratio(sums["n_t"], n_c)) / len(kept))

    def _v10(self, rows):
        v = np.zeros(100)
        for (arm_rows, ends, y_arm, weight), sign in zip(self.arms, (1.0, -1.0)):
            kept_arm = np.flatnonzero(rows[arm_rows])
            last = kept_ends(kept_arm, ends)
            responders = np.cumsum(y_arm[kept_arm])[last]
            # rows, or their weight, up to each block end
            size = np.r_[0.0, last + 1.0 if weight is None else np.cumsum(weight[kept_arm])[last]]
            v += sign * ratio(np.interp(PERCENT * size[-1], size, np.r_[0.0, responders]), size[-1])
        return np.mean(v - PERCENT * v[-1])

    def _top_values(self, kept, at, columns):
        """H5: (1/n) times the sum of the scores of V6 and V11 over the first share x n rows, the row or tie block at
        the cut in proportion. Each row's weight in the share times its score is summed in the order of the rows in the
        data, so models that treat the same rows have equal values. Then the value of treating every row, the mean score,
        summed in the same order, so that it equals the value of a share whose left-out rows all have a score of 0."""
        in_data = np.zeros(self.rows)  # a value per row in the order of the data, 0 for rows not kept
        rows = self.order[kept]
        in_data[rows] = columns["n_t"]
        n = len(kept)
        e = in_data.sum() / n
        gamma = columns["s_a"] + columns["s_b"] / e - columns["s_c"] / (1 - e)
        size = np.diff(at, prepend=-1)  # rows per tie block
        before = at + 1.0 - size
        values = []
        for share in self.top:
            in_data[rows] = np.repeat(np.clip((share * n - before) / size, 0, 1), size) * gamma
            values.append(in_data.sum() / n)
        in_data[rows] = gamma
        return [*values, in_data.sum() / n]

    def outcomes(self, y):
        """For each top share, the number of rows whose outcome `y` is not 0 inside the share and outside it, those of a
        tie block at the cut on both sides."""
        up_to = np.r_[0, self.ends + 1]  # rows, and those with an outcome other than 0, up to each block end
        outcomes = np.r_[0, np.cumsum(y[self.order] != 0)][up_to]
        cuts = self.top * self.rows
        inside = outcomes[np.searchsorted(up_to, cuts)]
        return inside, outcomes[-1] - outcomes[np.searchsorted(up_to, cuts, side="right") - 1]


def _replicates(models, job):
    """The replicates of `job`, NaN where a replicate has no row of a kind in `required`, and the seconds they took."""
    group, required, unit, start, stop = job
    began = time.perf_counter()
    shares = len(models[0].top)
    out = np.full((stop - start, len(models), len(STATISTICS) + shares + (shares > 0)), math.nan)
    for i, r in enumerate(range(start, stop)):
        rows = replicate_rows(group, unit, r)
        if all((rows & kind).any() for kind in required):
            out[i] = [model.statistics(rows) for model in models]
    return out, time.perf_counter() - began


def _gather(results, replicates, first, processes):
    """The replicates of every job in order, logging the time left once the first job is done. The first `processes`
    jobs hold the first `first` replicates and run at once."""
    out = []
    for values, seconds in results:
        if not out and first < replicates:
            left = seconds / len(values) * (replicates - first) / processes
            log.info(f"{replicates:,} replicates: about {f'{left:.0f} s' if left < 120 else f'{left / 60:.0f} min'} left, "
                     f"from the time of the first {first:,}")
        out.append(values)
    return np.concatenate(out)


_worker_models = None


def _save(value, directory, name):
    """`value` with each array in it, also inside dicts, lists and tuples, written to a .npy file in `directory`
    and replaced by the file's path."""
    if isinstance(value, np.ndarray):
        path = Path(directory, f"{name}.npy")
        np.save(path, value)
        return path
    if isinstance(value, dict):
        return {key: _save(v, directory, f"{name}-{key}") for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_save(v, directory, f"{name}-{i}") for i, v in enumerate(value))
    return value


def _load(value):
    """The inverse of _save, each array mapped read-only from its file."""
    if isinstance(value, Path):
        return np.load(value, mmap_mode="r")
    if isinstance(value, dict):
        return {key: _load(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_load(v) for v in value)
    return value


def _keep_models(saved):
    global _worker_models
    _worker_models = []
    for attributes in saved:
        model = Ranked.__new__(Ranked)
        vars(model).update(_load(attributes))
        _worker_models.append(model)


def _worker_replicates(job):
    return _replicates(_worker_models, _load(job))


def replicate_values(models, group, unit, replicates=REPLICATES, processes=1, required=()):
    """Array (replicate, model, statistic) for a list of Ranked models on the same rows. `required`: boolean arrays, one
    per kind of row, such as the treated ones; a replicate without a row of each kind is NaN.

    Workers start from a fork server, a process without threads, since a fork of the calling process
    can deadlock when it has threads (Python 3.12 and later warn of it) and on macOS. The models' arrays
    and the groups are written to .npy files in a temporary directory of this call, which each worker
    maps read-only, so the workers share their pages and calls in other threads do not touch them. The
    directory is removed when the call returns or raises, also when a worker fails; a process killed by a
    signal leaves it, under a name that starts with uplift-compare-. Workers run numpy only, and every
    replicate's value is fixed by its index, whatever the number of processes. When the first replicates are
    done, the time left goes to the logger `uplift_compare` at level INFO.
    """
    first = min(replicates, max(processes, replicates // 100))  # a short first batch, timed to tell the time left
    bounds = np.r_[np.linspace(0, first, processes + 1).astype(int), np.linspace(first, replicates, 4 * processes + 1)
                   .astype(int)[1:]]
    jobs = [(group, required, unit, a, b) for a, b in itertools.pairwise(bounds) if b > a]
    if processes == 1:
        return _gather((_replicates(models, job) for job in jobs), replicates, first, processes)
    directory = tempfile.mkdtemp(prefix="uplift-compare-")
    try:
        saved = [_save(vars(model), directory, f"model{m}") for m, model in enumerate(models)]
        shared = _save((group, tuple(required)), directory, "rows")
        jobs = [(*shared, *job[2:]) for job in jobs]
        try:
            with ProcessPoolExecutor(processes, multiprocessing.get_context("forkserver"), _keep_models, (saved,)) as pool:
                return _gather(pool.map(_worker_replicates, jobs), replicates, first, processes)
        except (EOFError, ConnectionError, BrokenProcessPool) as error:  # the fork server or a worker stopped
            raise RuntimeError("the worker processes did not start; the usual cause is the calling script's top level, "
                               "which the fork server runs again: put all of the script's work, such as reading data, "
                               'calling compare() and using its result, under `if __name__ == "__main__":`') from error
    finally:
        shutil.rmtree(directory)


def point_values(models):
    return np.array([model.statistics(np.ones(model.rows, dtype=bool)) for model in models])


def standard_error(values):
    """Standard deviation over replicates (ddof 1), without rescaling. It is 0 when all replicates are equal, where the
    rounding of their mean would leave a value near 1e-18."""
    return np.where(np.ptp(values, axis=0) > 0, np.std(values, axis=0, ddof=1), 0.0)


def critical_value(point, values):
    """c* of a family: 95th percentile over replicates of max_p |d*_rp - d_p| / SE_p, differences with SE 0 left out.

    `point` holds the family's values (P,), `values` their replicates (R, P). Returns c* and the SEs.
    """
    se = standard_error(values)
    live = se > 0
    if not live.any():
        return 0.0, se
    t = np.abs(values[:, live] - point[live]) / se[live]
    return float(np.percentile(t.max(axis=1), 95)), se


def identical(point, se):
    return (se == 0) & (point == 0)


def seed_rule(values):
    """K values of a difference (seed columns 0 to K - 1): all have the sign of the seed-0 value (Section 5.5).

    A seed-0 value of exactly 0 holds only if all are 0."""
    return bool(np.all(np.sign(values) == np.sign(values[0])))


def family(point, replicates, seeds):
    """Simultaneous 95% intervals over a family, its separated differences (-1, 0 or +1) and its identical
    ones (0 with SE 0, Section 5.5). Copied from propositions.py, without the marginal option, and with a
    difference of SE 0 not separated (DECISIONS.md D025).

    `point` (P,), `replicates` (R, P), `seeds` (K, P): the K seed values of each difference."""
    c, se = critical_value(point, replicates)
    low, high = point - c * se, point + c * se
    rule = np.array([seed_rule(seeds[:, p]) for p in range(len(point))])
    live = rule & (se > 0)
    direction = np.where(live & (low > 0), 1, np.where(live & (high < 0), -1, 0))
    return {"c": c, "se": se, "low": low, "high": high, "seed_rule": rule, "separated": direction,
            "identical": identical(point, se)}


def incomplete_beta(x, a, b):
    """The regularized incomplete beta function I_x(a, b), by its continued fraction (modified Lentz)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):  # where the fraction converges slowly, from I_x(a, b) = 1 - I_(1-x)(b, a)
        return 1 - incomplete_beta(1 - x, b, a)
    tiny = 1e-300
    d = 1 - (a + b) * x / (a + 1)
    c, d = 1.0, 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10_000):
        for step in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d, c = 1 + step * d, 1 + step / c
            d, c = 1 / (d if abs(d) > tiny else tiny), c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(a * math.log(x) + b * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)) * h / a


def f_tail(f, d1, d2):
    """P(F > f) for F with d1 and d2 degrees of freedom."""
    f, d1, d2 = float(f), int(d1), int(d2)
    return 1.0 if f <= 0 else 0.0 if f == math.inf else incomplete_beta(d2 / (d2 + d1 * f), d2 / 2, d1 / 2)


def share_test(score, w, group):
    """The treated share in each decile of the score, largest scores first, and the p-value of a test that they are equal.

    A tie block falls in the decile of its middle row; deciles left empty by ties are dropped. Wald test of
    equal shares whose covariance takes the resampling groups as independent units (cluster-robust), so that
    the rows of a group may share their treatment, referred to Hotelling's F with the number of groups; NaN
    when there are fewer groups than deciles."""
    n = len(w)
    order, ends = tie_blocks(score)
    first = np.r_[0, ends[:-1] + 1]
    decile = np.empty(n, dtype=np.int64)
    decile[order] = np.repeat(5 * (first + ends) // n, ends + 1 - first)
    used = np.bincount(decile, minlength=10) > 0
    decile, d = (np.cumsum(used) - 1)[decile], int(used.sum())
    rows = np.bincount(decile, minlength=d)
    shares = np.bincount(decile, weights=w, minlength=d) / rows
    groups = np.count_nonzero(np.bincount(group))
    if d == 1:
        return shares, 1.0
    if groups < d:
        return shares, math.nan
    r = w - w.mean()
    outer = np.empty((d, d))  # sum over groups of t t', t the group's sums of r in each decile
    for j in range(d):
        t = np.bincount(group, weights=np.where(decile == j, r, 0.0))
        outer[:, j] = np.bincount(decile, weights=r * t[group], minlength=d)
    centre = np.eye(d) - np.outer(rows / n, np.ones(d))  # each group's sums less its total times the decile shares
    cov, diff = centre @ outer @ centre.T, centre @ np.bincount(decile, weights=r, minlength=d)
    x = diff[:-1] @ np.linalg.lstsq(cov[:-1, :-1], diff[:-1], rcond=None)[0]
    # x is at most the number of groups G; Hotelling's T^2 = (G - 1) x / (G - x) of G group sums in d - 1 dimensions
    t2 = (groups - 1) * x / (groups - x) if x < groups else math.inf
    return shares, f_tail(t2 * (groups - d + 1) / ((groups - 1) * (d - 1)), d - 1, groups - d + 1)


def mdd(se, c=None):
    """2.80 SE, or (c* + 0.84) SE within a family."""
    return (2.80 if c is None else c + 0.84) * se


def at_size(value, groups, n):
    """A detectable difference of our test set (G resampling groups) at another test size n."""
    return value * np.sqrt(groups / n)
