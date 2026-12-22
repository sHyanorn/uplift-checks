# Reference

The options, the output, the definitions, the simulation checks and the run times of `uplift-compare`. The [README](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md) says how to use it and lists its limits. "Section" means a section of the study's registration, [`ranking/PREREGISTRATION.md`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking/PREREGISTRATION.md), and D001 to D028 are entries of [`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md).

## Options

| Option | Meaning |
|---|---|
| `--treatment` | a column of 0 and 1, with both present |
| `--outcome` | a column of 0 and 1 with both present, or of finite numbers ([Real-valued outcomes](#real-valued-outcomes)) |
| `--model NAME=COL[,COL...]` | the model's predicted uplift, one column per training seed, seed 0 first; every model has the same number of columns. Values and intervals use the first column, and the others only check that each difference keeps its sign |
| `--mu0`, `--mu1` | the outcome predicted under control and under treatment, from models fitted outside the test set, for the AIPW scores of V6, V11 and the top shares; without them these use IPW scores |
| `--group` | rows with the same label are kept or left out together in each replicate, as the study does with rows of identical features (Section 5.5); by default every row is its own group |
| `--propensity` | each row's probability of treatment, above 0 and below 1; weights the rows in the eight versions |
| `--primary` | the one version to compute and report, chosen before the results are seen (D016); the top shares and the test of the treated share stay |
| `--top` | a share of the rows, above 0 and at most 1; repeatable |
| `--cost` | the cost of treating one row in units of the outcome, taken off the values of `--top`; default 0. It moves every model's value at a share alike, so the differences between models do not depend on it |
| `--size` | a planned test size for the detectable differences, counted in groups, which are rows without `--group`; repeatable |
| `--replicates`, `--seed` | the number of half-samples, default 2,000, and the place in the random keys, default 0 |
| `--processes` | worker processes, default 1; more than 1 on Linux and macOS only, since Windows has no fork server |
| `--json`, `--version` | print the full result as JSON; print the package's version |

The file is a CSV in UTF-8 with a header row, columns separated by commas. A bad value stops the command with the column, the row (counted from 0, header excluded) and the value. The command also stops when a half-sample lacks treated rows, control rows or, for an outcome of 0 or 1, outcomes of 1, whichever version is named.

In `compare()` the options are `mu0`, `mu1`, `group`, `propensity`, `primary`, `top`, `cost`, `sizes`, `replicates`, `seed` and `processes`.

## From Python

`compare()` takes the columns of a pandas DataFrame and returns the dict that `--json` prints:

```python
import pandas as pd
from uplift_compare import compare

out = compare(pd.read_csv("example.csv"), "w", "y", {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"]},
              primary="V3", sizes=[1_000_000])
```

## Better than random

Add a column of one constant value, such as 0 in every row, as a second model: it ranks everybody alike, and its V3 is 0 with a standard error of 0. The example file has one, `constant`, so

```
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model C=c0,c1,c2 --model random=constant,constant,constant --primary V3
```

prints, in part,

```
...
model          V3
A          0.0103
C      -0.0009019
random          0

V3: simultaneous 95% intervals over 3 pairs, c* = 2.254
pair        difference         SE        low      high  separated  seed rule       MDD   MDD_sim
A - C           0.0112   0.001381   0.008091   0.01432      a > b      holds  0.003867  0.004273
A - random      0.0103  0.0009735   0.008107    0.0125      a > b      holds  0.002726  0.003012
C - random  -0.0009019  0.0009549  -0.003054  0.001251         no      holds  0.002674  0.002955
```

A is better than random and C is not shown to be. Read V3 for this question: V4 orders tied rows by a random permutation, so a constant column gets a value other than 0.

## In a pipeline

The command exits with 0 whenever it could make the comparison, also when the new model is worse (`a < b`), and with 2 on bad input. To fail a build when the new model is worse, test `separated` in Python:

```python
import sys
import pandas as pd
from uplift_compare import compare

models = {"old": ["b0", "b1", "b2"], "new": ["c0", "c1", "c2"]}
out = compare(pd.read_csv("example.csv"), "w", "y", models, primary="V3")
pair = out["families"]["V3"]["pairs"][0]
print(f"old - new: {pair['difference']:.4f} [{pair['low']:.4f}, {pair['high']:.4f}], MDD {pair['MDD']:.4f}")
sys.exit(1 if pair["separated"] == 1 or pair["few"] else 0)
```

With C as the new model this exits with 1, and with A it exits with 0. It also exits with 1 when the difference is [`few`](#few-outcomes). Read the MDD next to every pass: it is the loss that this check finds in 80% of test sets, and a smaller one often goes unfound. If the MDD is larger than the loss you would mind, the test set is too small for the check, and `sizes` gives the MDD at a larger one.

## The test of the treated share

Without `--propensity` every version assumes that each row had the same probability of treatment. A model that ranks rows treated with probability 0.8 above rows treated with probability 0.2 would otherwise be separated from one that scores noise, with no difference in effect between them. So the command first tests, for each model, whether the treated share is the same in every decile of its first score column, and stops with the model and the shares when it differs (D014).

The test is a Wald test of equal shares whose covariance counts each group as one unit, with a tie block counted in the decile of its middle row. Its statistic is referred to Hotelling's F with the number of groups, and the command stops at p below 0.005 divided by the number of models. With fewer groups than deciles there is no test, and the command asks for the propensity column. The test cannot see a probability that differs between rows without a relation to any model's score. The values of the top shares and their differences from nobody and everybody are then wrong, so give the column whenever the design used different probabilities. A propensity column that holds the treated share in every row gives exactly the results of a run without one.

## Output

`compare()` returns the dict that `--json` prints. Its top level gives the number of rows, treated rows and groups, the models, the number of score columns, replicates and seed, whether outcome predictions and treatment probabilities were given, and the versions of uplift-compare, numpy, pandas and, with the extra, causalml and scikit-uplift.

- `values`: each model's value of each version on its first score column, or of the version named with `--primary`.
- `families`: for each version, `c`, a record per pair of models in `pairs`, and a `note` when some of them are [`few`](#few-outcomes). The families of `top` have the same.
- `top`, with `--top`: the `shares`, the `cost`, each model's `values` at the shares, the value of treating `everybody`, one family of every pair of models at every share (`c` and `pairs`), and one family of each model's shares `against` treating nobody and treating everybody (its own `c` and `pairs`, with the model as `a` and `nobody` or `everybody` as `b`).
- `left out` and `first value other than 0 and 1`, for a real-valued outcome: each version left out with the reason, and the row and value of the first outcome that is neither 0 nor 1.

A record holds:

| Field | Meaning |
|---|---|
| `a`, `b`, `share` | what is compared, `a` minus `b`; the share only in `top` |
| `misses` | how many times as often as it says the interval [misses on one side](#few-outcomes), or `null` when no outcome decides the difference |
| `difference` | value of `a` minus value of `b` |
| `se` | standard deviation (ddof 1) of the difference over the replicates. Replicate `r` keeps half of the `G` groups, `default_rng([20261115, 1, seed, r]).choice(G, G // 2, replace=False)`, and recomputes every statistic on them, the treated share included, with the scores and row weights fixed (half-sample bootstrap, Section 5.5) |
| `c` | c*, one for the family: the 95th percentile over replicates of the largest `\|d*_r - d\| / SE` over its differences; those with SE 0 are left out |
| `low`, `high` | `d - c* SE` and `d + c* SE`: 95% intervals that hold for all differences of the family at once |
| `seed values`, `seed rule` | the difference on each score column; the rule holds when every value has the sign of the first. With one column per model it is `null` and not applied |
| `separated` | 1 or -1 (the sign of the difference) when the interval excludes 0, the seed rule holds, the SE is above 0 and `few` is false, otherwise 0; the command prints `a > b`, `a < b` and `no` |
| `few` | `misses` is above 2 or `null`, so the difference gets no verdict; the command prints `few` in place of one |
| `identical` | the two sides treat the same part of every row, or in the table of a version the two models rank the rows alike with the same ties, so that the difference is 0 with SE 0 |
| `MDD` | `2.80 SE`: the difference that a two-sided 5% test of this difference alone detects with 80% power |
| `MDD_sim` | `(c* + 0.84) SE`: the same within the family's simultaneous intervals |
| `at sizes` | `MDD` and `MDD_sim` at each planned test size `n'`, scaled by `sqrt(G / n')` |

### Top shares

The value at share `s` is `(1/n) Σ_i a_i Γ_i - cost × s`, the budget value of Section 8 (H5) less the cost: the outcome gained per row of the test set by treating those rows and no others. `Γ_i` are the scores of V6 and V11, and `a_i` is 1 for the first `s n` rows by the model's first score column and 0 for the others, the row or tie block at the cut entering in proportion. The value of treating nobody is 0 and that of everybody `(1/n) Σ_i Γ_i - cost`. Models that treat the same rows at a share, as all do at share 1, have the same value and their pair is identical; so is the difference between share 1 and everybody.

The pairs of models form one family over all shares (D017), and the differences from nobody and everybody another, over all models, shares and both comparisons (D025). Each family has a 5% error of its own.

### Few outcomes

`misses` says how many times as often as it claims the interval of a difference misses the truth on one side (D028). It is 1 when nothing makes the difference lopsided. A small group with few outcomes raises it, and so do very large amounts and very unequal probabilities. Above 2 the difference is `few`: it gets no verdict, and the family's `note` names it with the number. Four times the rows halve the part above 1.

Row `i` contributes `u_i = a_i (y_i - m) / sqrt(e_i (1 - e_i))`:

- `a_i` is the part of the row that one side treats less the part that the other treats. It is not 0 inside the share for the difference from nobody, outside it for the difference from everybody, and between the two cuts for two models at a share. For the versions it is the difference of the row's places in the two rankings.
- `m` is the median outcome of the row's arm, which is 0 for rare purchases.
- `e_i` is the row's probability of treatment, the treated share without `--propensity`.

If the treatments were drawn again and the outcomes stayed, the sum of the cubed contributions would have the mean `M = Σ u_i³ (1 - 2 e_i) / sqrt(e_i (1 - e_i))` and the variance `V = Σ u_i⁶ ((1 - 3 e_i (1 - e_i)) / (e_i (1 - e_i)))²`. With `g = sqrt(M² + V) / (Σ u_i²)^1.5`, the skewness over the square root of the number of rows, and `φ` and `Φ` the normal density and distribution,

`misses = 1 + g (2 c*² + 1) φ(c*) / (6 Φ(-c*))`.

With `--group` the sums run over the groups. Both arms' outcomes enter, so a small control group is judged also by the outcomes that it could have had. In groups of equal size `M` is 0, and even a small test set is seldom `few`: read the MDD for how little it can find.

A difference that no outcome decides has `misses` `null` and is `few`, as when no purchase lies outside a share: it says nothing on the people left out. Only an `identical` pair is exempt.

## Versions

The versions are those of Section 5.2. `n` is the number of rows, rows are ranked by score with tied rows as one block, `N_T(k)` and `N_C(k)` count treated and control rows among the first `k`, and `Y_T(k)` and `Y_C(k)` sum their outcomes. With `--propensity`, a treated row weighs `ê / e_i` and a control row `(1 - ê) / (1 - e_i)`, with `e_i` the row's probability of treatment and `ê` the treated share of all rows, and every count of rows and sum of outcomes is weighted; `k`, `n` and the positions in a ranking still count rows.

| Version | Definition | With `--propensity` |
|---|---|---|
| V3 | Qini curve `Q(k) = Y_T(k) - Y_C(k) N_T(k) / N_C(k)` (Radcliffe 2007); statistic `∫ q(φ) - φ q(1) dφ` over [0, 1], `q(φ) = Q(φn) / n` | `N_T`, `N_C`, `Y_T`, `Y_C` weighted |
| V2* | V3 divided by V3 of the perfect ranking; equal to scikit-uplift's `qini_auc_score(..., negative_effect=True)` | both V3 weighted; the perfect ranking's three blocks (treated rows with outcome 1, rows with outcome 0, control rows with outcome 1) are as wide as their weight |
| V4 | V3 with tied rows ordered by a fixed random permutation, `default_rng([20261115, 4, seed]).permutation(n)` | as V3 |
| V5 | V3 divided by `q(1)` (Singh) | as V3 |
| V6 | RATE with Qini weights, `(1/n) Σ_k (k/n) TOC(k)`; `TOC(k)` is the mean AIPW score of the first `k` rows minus the mean of all, tied rows at their block mean | the AIPW scores weighted as below |
| V9 | uplift curve `U(k) = (Y_T(k) / N_T(k) - Y_C(k) / N_C(k)) k`; statistic as V3 | as V3 |
| V10 | treated and control rows ranked separately, `V(p) = R_T(p) / \|T\| - R_C(p) / \|C\|` at p = 1%, ..., 100%, `R_T(p)` and `R_C(p)` the outcomes summed over the first `p` of each arm; statistic `(1/100) Σ [V(p) - p V(1)]` | the first `p` of an arm hold `p` of its weight; `R_T`, `R_C`, `\|T\|`, `\|C\|` weighted |
| V11 | RATE AUTOC, `(1/n) Σ_k TOC(k)` (Yadlowsky et al., α = 1) | as V6 |

AIPW scores are `μ1 - μ0 + W (Y - μ1) / e - (1 - W) (Y - μ0) / (1 - e)` with `e` the treated share; without `--mu0` and `--mu1`, `μ0 = μ1 = 0` and the scores are IPW scores. With `--propensity`, both terms are multiplied by the row's weight and `e` is the weighted count of treated rows divided by `n`: on all rows they are the terms with `e_i` in place of `e`, times `ê / e` and `(1 - ê) / (1 - e)`, both near 1.

### Versions of causalml and scikit-uplift

`pip install "uplift-compare[libraries] @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"` adds six versions to `values`, computed by causalml 0.18.0 and scikit-uplift 0.6.0 to 0.7.1 with scikit-learn below 1.10: V1 (causalml `qini_score`), V2 (scikit-uplift `qini_auc_score`), V7 (causalml `auuc_score`), V8 (scikit-uplift `uplift_auc_score`), V12 and V13 (causalml `rate_score`, `"autoc"` and `"qini"` weighting). They are point values on the first score column, without intervals. causalml gets the rows in V4's order, and its `rate_score` counts the TOC as 0 at each cut whose first rows hold only one arm. The six are left out with `--propensity`, as these functions take no weights, and with `--primary`. causalml 0.18.0 has wheels only for Python 3.11 and 3.12 on Linux x86-64, Windows and arm64 macOS; elsewhere pip builds it from source.

## Real-valued outcomes

An outcome with a value other than 0 and 1, such as each row's margin or spend, is real-valued, and every value must then be a finite number (D020). V3, V4, V6, V9, V10, V11 and the values of `--top` keep their definitions, with sums of the outcome in place of counts of responders. V2* is left out, as its perfect ranking needs an outcome of 0 or 1, and so is V5, which divides V3 by `q(1)`: a margin less the cost of treating can put `q(1)` below 0, where V5 reverses V3's order of the models, or near 0, where its value and its replicates become very large. With the `libraries` extra V2 and V8 are left out too, as scikit-uplift takes an outcome of 0 or 1 only; V12 stays, and on a skewed outcome its few highest-scored rows decide it.

The output names the versions left out and the first value other than 0 and 1 with its row, also with `--primary`, so a stray value in a column of 0 and 1 shows. Naming V2* or V5 stops the command with the reason. With the README's example,

```python
import numpy as np
import pandas as pd

data = pd.read_csv("example.csv")
g = 20 * np.exp(0.5)  # the mean of a lognormal with median 20 and log-SD 1
data["margin"] = data["y"] * (np.random.default_rng(0).lognormal(np.log(20), 1, len(data)) - 5 * data["w"])
data["m0"], data["m1"] = data["mu0"] * g, data["mu1"] * (g - 5)
data.to_csv("margin.csv", index=False)
```

gives each purchase a margin, lognormal with a median of 20, less a coupon of 5 when the row is treated, and writes the expected margins as `m0` and `m1`. Then

```
uplift-compare margin.csv --treatment w --outcome margin --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 m0 --mu1 m1
```

prints, in part (Linux, numpy 2.5.5):

```
20000 rows, 9972 treated, 20000 resampling groups, 2000 replicates, seed 0; V6 and V11 use AIPW scores
Outcome with values other than 0 and 1 (the first is 12.524982077928328 at row 1), so left out: V2* (its perfect ranking needs an outcome of 0 or 1); V5 (it divides by q(1), which such an outcome can put near or below 0)

model         V3         V4         V6         V9        V10        V11
A         0.3042     0.3042     0.6448     0.6135     0.6095      1.941
B         0.2683     0.2683     0.5578     0.5337     0.5347      1.768
C       -0.07821   -0.07821    -0.1264    -0.1605    -0.1353    -0.3077
...
V6: simultaneous 95% intervals over 3 pairs, c* = 2.324
pair   difference      SE     low    high  separated  seed rule     MDD  MDD_sim
A - B     0.08702  0.1029  -0.152  0.3261         no      holds   0.288   0.3255
A - C      0.7712   0.162  0.3948   1.148      a > b      holds  0.4536   0.5125
B - C      0.6842   0.169  0.2914   1.077      a > b      holds  0.4733   0.5348
```

The values are in units of the outcome. Under V6, A scores 0.77 above C, with the interval [0.39, 1.15], and is not separated from B.

## Worker processes

With `processes` above 1, the workers start from a fork server, which imports the script that runs `compare()`. A script therefore calls it under `if __name__ == "__main__":`, or Python stops with a RuntimeError that says so. The script's top level runs again in the fork server when it starts or, on Python versions whose fork server does not import the script (3.11.18 and 3.12.3 among those tried), in each worker as it starts, so the guard covers all of the script's work, such as reading data. A script read from standard input has no file to import, and `compare()` stops with a ValueError before any worker starts.

The ranked scores are written to files in Python's temporary directory (`TMPDIR`), 114 MiB per model per million rows (137 with a propensity, and less with `primary`), which the workers map and share. They are removed when the call returns or raises; a process killed by a signal leaves them, in a directory whose name starts with `uplift-compare-` (D019).

After the first 1% of the replicates, and at least one per process, the command prints to standard error the time the others are expected to take, such as `2,000 replicates: about 18 s left, from the time of the first 20`. `compare()` gives that line to the logger `uplift_compare` at level INFO (D022).

## Checks

Each band below was committed before its run, and `DECISIONS.md` reports every run.

- Equality with the study: [`study_tests/test_study.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/study_tests/test_study.py) requires `compare()` and the study's code to give equal values of the 14 versions, c*, standard errors, intervals and separations on three synthetic cases, and the top-share values to within rounding. CI runs it in the study's locked environment.
- Definitions: [`tests/test_definitions.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/tests/test_definitions.py) checks every statistic, on all rows and on half-samples, without and with a propensity, for both kinds of outcome, against the definitions written row by row.
- Method: Section 5.5 cites the half-sample bootstrap for RATE (Yadlowsky et al., Lemma 4). For the other versions it rests on analogy (Section 13) and on the simulations below.
- Separations by chance (D005, [`record.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/record.json)): in 400 trials of 4,000 rows with four models that score noise, some pair was separated in 5.25% of the trials under V3 and under V6, within the band of 2.2% to 7.8%, and in 3.0% (V5) to 7.5% (V11) under the others. Under at least one of the eight it was 10.5% (D016, [`versions.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/versions.json)).
- Standard errors (D005): in 400 trials with four models of different quality, the mean standard error divided by the standard deviation of the difference lay between 0.96 and 1.08 for every pair and version, within the band of 0.85 to 1.15.
- Models at the top shares (D017, [`top.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/top.json)): in 1,000 trials of 4,000 rows with three models at three shares, an outcome of 0 or 1 and the true outcome predictions, the simultaneous intervals covered all nine true differences in 94.6% of the trials, within the band of 93% to 97%, and each difference's interval covered it in 98.6% to 99.7%.
- Real-valued outcomes (D020, [`margin-rerun.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/margin-rerun.json)): in 1,000 trials of 10,000 rows with a skewed margin, 0 in about 64% of the rows, the intervals covered every true difference in 92.9% of the trials under V6 and 92.7% under V10, below the band of 93% to 97%, and in 93.2% to 94.9% under the other versions and at the top shares. In 2,000 more trials, half of them with a heavier tail, they covered 93.7% to 95.6% in each of 14 families (D023, [`heavy.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/heavy.json)).
- Few outcomes (D025, [`few.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/few.json)): 300 trials in each of ten cells, with two models at the share 0.9 and treating everybody best. With about 1, 3, 5, 10 and 20 purchases below the cut, the intervals covered all four true differences in 61.7%, 90.3%, 88.0%, 93.3% and 93.7% of the trials, and with skewed amounts as the outcome in 58.7%, 71.3%, 74.7%, 86.0% and 91.7%. With about 20, purchases reach 93% and skewed amounts do not.
- Wrong verdicts (D025, [`arms.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/arms.json)): 128 cells with 50% to 95% of the rows treated, with and without an effect, where 5 to 30 outcomes of the control group are expected to decide. Without an effect and with purchases as the outcome, some verdict against nobody was wrong in up to 8.6% of 1,000 trials, against everybody in 33.7%, between models at a share in 8.2% and under V3 in 11.2%. With verdicts from 20 outcomes on, these shares are at most 4.3%, 3.4%, 6.6% and 6.5%, within the bound of 7.1%, and 20 is the smallest of 5, 10, 15, 20 and 30 that meets it. With skewed amounts as the outcome they are at most 11.5%, 11.5%, 9.5% and 9.0% of 200 trials. The rule also withholds right verdicts: with an effect and 30 outcomes of the control group expected in the whole file it turned 8% of those under V3 into `few`, with 20 expected 70%, and with 10 all of them.
- Two cases the count of outcomes misses, from a second reader's check (D025), whose files are not in the repository: trials without an effect at the shares 0.2 and 0.8. With half of the rows treated with probability 0.5 and half with 0.95, given with `--propensity`, and 5% purchases, a verdict against nobody was wrong in 10.8% and against everybody in 10.2% of 400 trials of 8,000 rows, and in 8.5% and 9.5% of 200 trials of 24,000. With 90% of the rows treated and an outcome without a common value, normal with SD 0.5 rounded to cents plus a skewed amount in 5% of the rows, they were wrong in 17.0% and 17.8% of 400 trials of 8,000 rows and in 9.3% and 10.7% of 150 trials of 40,000, and in about 3% with half of the rows treated. None of these differences was `few`.
- Test of the treated share (D014, [`shares.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.json)): in 1,680 runs on six kinds of data in which every row had the same probability of treatment, it stopped 10.
- Shares against treating nobody and everybody (D025, [`treat.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/treat.json)): 1,000 trials of 20,000 rows in each of four worlds, with three models at five shares and no outcome predictions. The simultaneous intervals covered all 30 true differences in 94.8% of the trials with a visit as the outcome, 93.4% with a visit that the treatment did not change, 94.5% with revenue, 0 in 97% of the rows, and 95.1% with revenue that the treatment did not change, all within the band of 93% to 97%. The intervals of the pairs of models covered all 15 in 94.2% to 96.1%. Where the treatment changed nothing and each treated row had a cost, the largest value of a share was above 0 in 20.8% of the trials for a visit and 70.0% for revenue, and some difference was separated on the wrong side of 0 in 0.0% and 0.6%.

## Run time

Seconds per replicate at 1,000,000 rows and two models, in one process on an Intel Xeon at 2.80 GHz with Python 3.14.6 and numpy 2.5.5 ([`timing/primary.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/primary.json)): 0.57 with all eight versions, and with one named 0.20 under V3 and V2*, 0.21 under V5 and V9, 0.08 under V4, 0.26 under V6, 0.15 under V10 and 0.27 under V11. V3 with five top shares takes 0.46.

At other sizes, with all eight versions, five models, 200 replicates and one score column each, with the code of version 0.2.0 (Intel Core Ultra 7 256V, Python 3.14.6, numpy 2.5.5; [`timing/record.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/record.json)):

| Rows | Processes | Seconds per replicate per model per million rows | Whole run (s) | Outside the replicates (s) | Peak memory of the largest process (MiB) |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 1 | 0.083 | 8.8 | 0.26 | 174 |
| 100,000 | 4 | 0.026 | 3.0 | 0.23 | 174 |
| 1,000,000 | 1 | 0.120 | 123 | 3.2 | 1,047 |
| 1,000,000 | 4 | 0.054 | 57 | 3.0 | 1,047 |
| 4,200,000 | 1 | 0.146 | 630 | 16.3 | 4,118 |
| 4,200,000 | 4 | 0.071 | 319 | 17.6 | 4,118 |

The default 2,000 replicates take ten times as long as these 200: at 4,200,000 rows about 102 minutes in one process and 50 in four. Worker processes add their own memory to that of the largest process.

## Where the code comes from

The code is a copy of the study's in [`ranking/`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking), so a later change there is not carried over. numpy's random generator does not promise the same stream across its versions, so c*, the standard errors, and V4 and the causalml versions on tied scores can differ between numpy versions by Monte Carlo error.
