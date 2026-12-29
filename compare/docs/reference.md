# Reference

The options, the output, the definitions, the simulation checks and the run times of `uplift-compare`. The [README](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md) says how to use it and lists its limits. "Section" means a section of the study's registration, [`ranking/PREREGISTRATION.md`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking/PREREGISTRATION.md), and D001 to D047 are entries of [`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md).

## Options

| Option | Meaning |
|---|---|
| `--treatment` | a column of 0 and 1, with both present |
| `--outcome` | a column of 0 and 1 with both present, or of finite numbers ([Real-valued outcomes](#real-valued-outcomes)) |
| `--model NAME=COL[,COL...]` | the model's predicted uplift, one column per training seed, seed 0 first; every model has the same number of columns. Values and intervals use the first column, and the others only check that each difference keeps its sign |
| `--mu0`, `--mu1` | the outcome predicted under control and under treatment, from models fitted outside the test set, for the AIPW scores of V6, V11 and the top shares; without them these use IPW scores. Predictions equal to the outcome in every row were made from it and stop the command |
| `--group` | the customer, or another label that rows share which depend on each other. Rows with the same label are kept or left out together in each replicate, as the study does with rows of identical features (Section 5.5); by default every row is its own group. A group with one treatment and one probability of treatment gets a new treatment as a whole, and the rows of any other group one by one (D029) |
| `--propensity` | each row's probability of treatment, above 0 and below 1; weights the rows in the eight versions and at the top shares. If no group has rows in both arms, the rows of a group need one probability, or the command stops |
| `--strata` | a column of the parts of the test that had treated shares of their own, such as the week, the campaign or the country, set before anybody was treated: the outcome, the treatment and the scores are refused, and a column that the treatment changed under another name gives wrong verdicts. The probability of treatment of a row is then the treated share of its part, and all else is as with `--propensity`, which it excludes. A part with rows of one arm only stops the command, and so does a group that was treated as a whole and has rows in several parts (D034). It takes one column: if both the week and the country had shares of their own, join them into one |
| `--primary` | the one version to compute and report, chosen before the results are seen (D016); the top shares and the test of the treated share stay |
| `--top` | a share of the rows, above 0 and at most 1; repeatable |
| `--cost` | the cost of treating one row in units of the outcome, taken off the values of `--top`; default 0. It moves every model's value at a share alike, so the differences between models do not depend on it |
| `--size` | a planned test size, counted in groups, which are rows without `--group`; repeatable. The tables print `MDD_sim` at this size, in the units of the row, and with `--details` `MDD` |
| `--replicates`, `--seed` | the number of half-samples, default 2,000, each with five new draws of the treatments, and the place in the random keys, default 0 |
| `--processes` | worker processes, default 1; more than 1 on Linux and macOS only, since Windows has no fork server |
| `--details` | print every row with its standard error, seed rule and detectable differences, per person and not per 1,000, and the models' values, as version 0.4.0 did |
| `--json`, `--version` | print the full result as JSON; print the package's version |

The file is a CSV in UTF-8 with a header row, columns separated by commas. Cells that are empty or marked as missing, such as `#N/A`, and other bad values stop the command with the column, their number, and the row and the value of the first, the header being row 1 of the file. In `compare()` a row is named by its label in the DataFrame's index. The command also stops when a half-sample lacks treated rows, control rows or, for an outcome of 0 or 1, outcomes of 1, whichever version is named.

In `compare()` the options are `mu0`, `mu1`, `group`, `propensity`, `strata`, `primary`, `top`, `cost`, `sizes`, `replicates`, `seed` and `processes`.

## From Python

`compare()` takes the columns of a pandas DataFrame and returns the dict that `--json` prints:

```python
import pandas as pd
from uplift_compare import compare

out = compare(pd.read_csv("example.csv"), "w", "y", {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"]},
              primary="V3", top=[0.3, 0.5], cost=0.1)
print(out["answer"])
```

## Better than random

Add a column of one constant value, such as 0 in every row, as a second model: it ranks everybody alike, and its V3 is 0 with a standard error of 0. The example file has one, `constant`, so

```
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model C=c0,c1,c2 --model random=constant,constant,constant --primary V3
```

prints, in part,

```
...
Models by V3: 95% intervals that hold for all 3 differences at once
pair        difference       low     high  separated
A - C           0.0112   0.00799   0.0144      a > b
A - random      0.0103   0.00804   0.0126      a > b
C - random   -0.000902  -0.00312  0.00134         no

Model: A ranks people better than C and random (V3).
How many to treat: name shares with --top and the cost of treating a person with --cost.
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
if pair["few"]:
    sys.exit("old - new: the outcomes say nothing")
print(f"old - new: {pair['difference']:.4f} [{pair['low']:.4f}, {pair['high']:.4f}], MDD {pair['MDD']:.4f}")
sys.exit(1 if pair["separated"] == 1 or pair["MDD"] > 0.005 else 0)
```

With C as the new model this exits with 1, and with A it exits with 0. It also exits with 1 when no outcome decides the difference ([`few`](#few-outcomes)) and when the test set is too small. The MDD is the loss that this check finds in 80% of test sets, and a smaller one often goes unfound: put the smallest loss you would mind in place of 0.005. If the MDD is larger, `sizes` gives it at a larger test.

## The checks of the rows

Without `--propensity` every version assumes that each row had the same probability of treatment. A model that ranks rows treated with probability 0.8 above rows treated with probability 0.2 would otherwise be separated from one that scores noise, with no difference in effect between them. So the command tests, for each model, whether the treated share is the same in every decile of its first score column, and stops with the model and the shares when it differs (D014). The message asks whether the columns of the treatment and the outcome are the wrong way round, whether customers have several rows (`--group`), whether weeks, campaigns or countries had treated shares of their own (`--strata`), and then says that it can be chance, which stops about 1 in 200 sound files. If you know the probability with which each row was treated, also one and the same for all, give it as `--propensity`: then the rows are held against it, as below.

The test is a Wald test of equal shares whose covariance counts each group as one unit, with a tie block counted in the decile of its middle row. Its statistic is referred to Hotelling's F with the number of groups, and the command stops at p below 0.005 divided by the number of models. With fewer groups than deciles there is no test, and the command asks for the propensity column. The test cannot see a probability that differs between rows without a relation to any model's score, and the note below sees it only where a column of the file shows it. The values of the top shares and their differences from nobody and everybody are then wrong, so give the column whenever the design used different probabilities. With `--strata` the test runs within the parts. A propensity column that holds the treated share in every row gives exactly the results of a run without one.

Without `--group` the command looks at rows with the same values in every column of scores and predictions. If each was treated on its own, a set of such rows holds both treated and control rows with a known probability. If at most half as many sets do as these probabilities add up to, and chance would give so few less than once in 1,000,000 files, the rows were treated together, as those of one customer are. The command then stops if such sets hold a tenth of the rows, and otherwise prints a note (D033). It cannot see customers whose scores change from row to row. If the rows were treated one by one after all, a column with another label in every row as `--group` lets the command run. Rows that repeat an earlier one in every column get a note, unless equal scores are common by chance.

With `--propensity` the command compares the number of treated rows with the sum of the probabilities: in all rows, in each decile of the probabilities, and in each decile of the first score column of each model. It stops when they lie apart by a tenth or more of the rows that the probabilities expect in the smaller arm, and by more than chance gives once in 1,000,000 files, whichever rows of a group were treated together (D040). The message asks whether the treatment and the outcome are the wrong way round and whether the probability is that of being left out. The check cannot see columns the wrong way round where about as many people bought as were treated and no score has a decile whose share of buyers is a tenth away from that, nor much in a file where one group holds 5% of the rows or more, such as one label for all guests. A smaller difference runs. Where the probability is the same in every row, the gain of a share does not depend on it, and its interval little. If only a part `k` of the control rows was kept, the probability of a kept row is `e / (e + (1 - e) k)`.

The command also looks at each column that no option names and that has 3 to 100 values, such as the week or the country. A note names the column if the treated shares of its values differ by 10 points or more, and by more than chance gives once in 1,000,000 files, and asks whether it was set before anybody was treated (D036). Values with fewer than 100 rows, or in which fewer than 5 treated or 5 control people are expected, do not count, and a column that only tells the treated rows from the others is not named. It is a note and no stop, as a column that the treatment changed, such as the number of orders, looks the same. Name the column as the strata only if it was set before anybody was treated. People with equal numbers of orders spend much the same, so with that number as the strata the gain disappears and treating everybody can seem to lose. The answer begins with the note and says of each verdict that it is in doubt (D038).

## Output

`compare()` returns the dict that `--json` prints. Its top level gives the number of rows, treated rows and groups, the models, the number of score columns, replicates and seed, whether outcome predictions and treatment probabilities were given, and the versions of uplift-compare, numpy, pandas and, with the extra, causalml and scikit-uplift.

- `answer`: the answer in words, the last lines that the command prints (D031). It is made from the rows: gains are the differences of `against` times 1,000, the interval first and then the estimate (D037). It is text to read; a program takes the numbers from the rows.
- `notes`: what in the rows of the file can make the verdicts wrong ([The checks of the rows](#the-checks-of-the-rows)); the answer begins with them, each after `Check first:`.
- `strata`, with `--strata`: the treated share of each part.
- `values`: each model's value of each version on its first score column, or of the version named with `--primary`.
- `families`: for each version, `c`, a record per pair of models in `pairs`, and a `note` when some of them are [`few`](#few-outcomes). The families of `top` have the same.
- `top`, with `--top`: the `shares`, the `cost`, each model's `values` at the shares, the value of treating `everybody`, one family of every pair of models at every share (`c` and `pairs`), and one family of each model's shares `against` treating nobody and treating everybody (its own `c` and `pairs`, with the model as `a` and `nobody` or `everybody` as `b`). Its last record is that of `everybody` against `nobody`, with the share 1 (D030).
- `left out` and `first value other than 0 and 1`, for a real-valued outcome: each version left out with the reason, and the row and value of the first outcome that is neither 0 nor 1.

A record holds:

| Field | Meaning |
|---|---|
| `a`, `b`, `share` | what is compared, `a` minus `b`; the share only in `top` |
| `difference` | value of `a` minus value of `b` |
| `se` | standard deviation (ddof 1) of the difference over the replicates. Replicate `r` keeps half of the `G` groups, `default_rng([20261115, 1, seed, r]).choice(G, G // 2, replace=False)`, and recomputes every statistic on them, the treated share included, with the scores and row weights fixed (half-sample bootstrap, Section 5.5). In `top` it is that of two weighted means, by group (D029) |
| `c` | the two critical values of the family, for the lower and for the upper ends of its intervals. The treatments are drawn again, five times for each replicate, and the outcomes stay. The first is the 97.5th percentile over the draws of the largest difference over its SE, and the second that of the largest of the negatives (D029) |
| `low`, `high` | `d - c[0] SE` and `d + c[1] SE`: 95% intervals that hold for all differences of the family at once |
| `seed values`, `seed rule` | the difference on each score column; the rule holds when every value has the sign of the first. With one column per model it is `null` and not applied |
| `separated` | 1 or -1 (the sign of the difference) when the interval excludes 0, the seed rule holds, the SE is above 0 and `few` is false, otherwise 0; the command prints `a > b`, `a < b` and `no`, or `no (seeds)` when only the seed rule stands against a verdict |
| `few` | [no outcome decides](#few-outcomes) the difference, against nobody or everybody fewer than 3 treated people do, or its SE is 0. It gets no verdict, and `low`, `high`, `MDD` and `MDD_sim` are `null`; the command prints `few` and leaves them blank |
| `identical` | the two sides treat the same part of every row, or in the table of a version the two models rank the rows alike with the same ties, so that the difference is 0 with SE 0 |
| `MDD` | `(c' + 0.84) SE`, `c'` the larger critical value of this difference alone, near 1.96: the difference that a two-sided 5% test of this difference alone detects with 80% power |
| `MDD_sim` | `(c + 0.84) SE`, `c` the larger of the family's two: the same within its simultaneous intervals |
| `at sizes` | `MDD` and `MDD_sim` at each planned test size `n'`, scaled by `sqrt(G / n')`. The critical values stay those of this test |

The command prints V3, or the version named with `--primary`, and the shares against nobody and everybody with their intervals, the shares per 1,000 people, and of the other versions and of two models at a share the verdicts alone. `--details` prints all the numbers.

V3 and its detectable difference grow with the treated share, as `N_T(k)` counts treated rows. Divide both by the share before you compare two tests with different ones: the quotient is the gain per person over a random order, averaged over the shares.

### The answer

The words follow the rows of `against`, which hold together, and leave out the shares of a model that another beats, unless only they are shown to pay (D031):

| The rows say | The answer |
|---|---|
| a share is `a > b` against nobody | treat it; of several, the one with the largest estimate |
| the same, and `no` against everybody | treat it; the test does not say whether the people left out pay too |
| the same, and `a < b` against everybody | treat everybody, which then pays too |
| every row against nobody is `a < b` | treat nobody |
| anything else | the test does not say: run a larger test, and until then keep what you do or, if everybody is `a < b`, stop treating everybody; or treat the share with the largest estimate, or nobody if none is above 0 |

If only a model that another beats has a share that is shown to pay, that share is named, and the line adds that this model ranks people worse over the whole test and that none of the shares of the better one is shown to pay.

The named share has the largest estimate of those shown to pay, so that estimate is too high on average, most of all where a test of this size seldom shows that a share pays ([Checks](#checks)). Plan with the interval.

What the largest estimate earned and lost in tests as undecided comes from simulated ones of 3,000, 6,000, 10,000 and 20,000 people ([Checks](#checks)). A test gets the numbers of the largest of these sizes that is not above its own, one of 8,000 people those of 6,000, as the largest estimate of a smaller test earns less at worst and loses more. Below 3,000 people the answer says that this was not measured. Harm was not simulated with 20,000 people, so the sentence for them does not name it. The losses are parts of the cost of treating everybody, so without `--cost` the answer leaves them out. An estimate whose row is [`few`](#few-outcomes) stands without an interval, and the answer says so.

### Top shares

The value at share `s` is `(1/n) Σ_i a_i Γ_i - cost × s`, the budget value of Section 8 (H5) less the cost: the outcome gained per row of the test set by treating those rows and no others. `Γ_i` are the scores of V6 and V11, and `a_i` is 1 for the first `s n` rows by the model's first score column and 0 for the others, the row or tie block at the cut entering in proportion. The value of treating nobody is 0 and that of everybody `(1/n) Σ_i Γ_i - cost`. Models that treat the same rows at a share, as all do at share 1, have the same value and their pair is identical; so is the difference between share 1 and everybody.

The pairs of models form one family over all shares (D017), and the differences from nobody and everybody another, over all models, shares and both comparisons and the row of everybody against nobody (D025, D030). Each family has a 5% error of its own.

### A cost that differs by person

If some people cost more to treat than others, give the mean cost of the treated people as `--cost`. The value of a share is then too high where its people cost more than the mean, and too low where they cost less.

Do not take a cost that each treated person had, such as a shipment, off their outcome before. Every treated person then has an outcome of their own, and the command no longer sees that no purchase decides a difference ([`few`](#few-outcomes)). In simulated tests with rare purchases the table of the shares was then wrong in 39.3% of those of 2,300 people and in 5.4% of those of 6,900, and with the mean cost in 0.6% and 0.5% (D043, [`own.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/own.json)). A coupon taken off the purchase that it was used for, as in [Real-valued outcomes](#real-valued-outcomes), leaves those who bought nothing at 0.

### Few outcomes

An outcome decides a difference when it is not the median of its arm, which is 0 for rare purchases, and the two sides treat its row differently, or in the table of a version give it another place. A difference is `few` when no outcome decides it, as when no purchase lies outside a share, or when its standard error is 0, in the data or in every new draw of the treatments (D029). In the first case the test says nothing on the people left out. Only an `identical` pair is exempt.

A difference from nobody or everybody is also `few` when fewer than 3 treated people decide it, and with `--group` a customer counts once (D046). Where most people of an arm have an outcome of 1, as with customers who stay, the people who decide are those with a 0. When only control people buy among those whom a share leaves out, the test takes the treatment to earn nothing with them, and without this rule it says too often that the share earns more than everybody. The [checks](#checks) say how often, and how many right verdicts the rule takes.

Every other difference that a few outcomes decide has an interval. In the draws the outcomes of a small control group fall into either arm, so the interval is wider on the side where a few outcomes could have fallen by chance. Read the MDD for how little a small test set can find, and [Checks](#checks) for how often a verdict was wrong.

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

AIPW scores are `μ1 - μ0 + W (Y - μ1) / e - (1 - W) (Y - μ0) / (1 - e)` with `e` the treated share; without `--mu0` and `--mu1`, `μ0 = μ1 = 0` and the scores are IPW scores. With `--propensity`, both terms are multiplied by the row's weight and `e` is the weighted count of treated rows divided by `n`: on all rows they are the terms with `e_i` in place of `e`, times `ê / e` and `(1 - ê) / (1 - e)`, both near 1. At the top shares each term is weighted by `1 / e_i` or `1 / (1 - e_i)` and divided by the mean of its weights over all rows, so a constant added to every outcome changes nothing.

### Versions of causalml and scikit-uplift

`pip install "uplift-compare[libraries]"` adds six versions to `values`, computed by causalml 0.18.0 and scikit-uplift 0.6.0 to 0.7.1 with scikit-learn below 1.10: V1 (causalml `qini_score`), V2 (scikit-uplift `qini_auc_score`), V7 (causalml `auuc_score`), V8 (scikit-uplift `uplift_auc_score`), V12 and V13 (causalml `rate_score`, `"autoc"` and `"qini"` weighting). They are point values on the first score column, without intervals. causalml gets the rows in V4's order, and its `rate_score` counts the TOC as 0 at each cut whose first rows hold only one arm. The six are left out with `--propensity`, as these functions take no weights, and with `--primary`. causalml 0.18.0 has wheels only for Python 3.11 and 3.12 on Linux x86-64, Windows and arm64 macOS; elsewhere pip builds it from source.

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
Outcome with values other than 0 and 1 (the first is 12.524982077928328 in row 3), so left out: V2*; V5

Models by V3: 95% intervals that hold for all 3 differences at once
pair   difference      low   high  separated
A - B       0.036  -0.0893  0.158         no
A - C       0.382    0.185  0.575      a > b
B - C       0.346     0.14  0.547      a > b

The same pairs by the other versions, each with intervals of its own
pair      V4     V6     V9    V10    V11
A - B     no     no     no     no     no
A - C  a > b  a > b  a > b  a > b  a > b
B - C  a > b  a > b  a > b  a > b  a > b

Model: the test does not tell A and B apart (V3), and C ranks people worse. Between A and B this test finds a difference of 0.169 in about 80% of cases, and in fewer when a few customers make most of the amount.
How many to treat: name shares with --top and the cost of treating a person with --cost.
```

The values are in units of the outcome. Under V3, A scores 0.38 above C, with the interval [0.19, 0.57], and is not separated from B.

## Worker processes

With `processes` above 1, the workers start from a fork server, which imports the script that runs `compare()`. A script therefore calls it under `if __name__ == "__main__":`, or Python stops with a RuntimeError that says so. The script's top level runs again in the fork server when it starts or, on Python versions whose fork server does not import the script (3.11.18 and 3.12.3 among those tried), in each worker as it starts, so the guard covers all of the script's work, such as reading data. A script read from standard input has no file to import, and `compare()` stops with a ValueError before any worker starts.

The ranked scores are written to files in Python's temporary directory (`TMPDIR`), 114 MiB per model per million rows (137 with a propensity, and less with `primary`), which the workers map and share. They are removed when the call returns or raises; a process killed by a signal leaves them, in a directory whose name starts with `uplift-compare-` (D019).

After the first 1% of the replicates, and at least one per process, the command prints to standard error the time the others are expected to take, such as `2,000 replicates: about 18 s left, from the time of the first 20`. `compare()` gives that line to the logger `uplift_compare` at level INFO (D022). The new draws of the treatments come after that in the calling process, whatever `processes` is, and the line leaves their time out.

## Checks

Each band below was committed before its run, and `DECISIONS.md` reports every run. The entries of D005 to D025 measured the intervals up to version 0.3.0, which had one critical value for both ends from the half-samples. This version has other intervals, whose separations and coverages are in the entries of D029. The standard errors of the versions are the same.

- Equality with the study: [`study_tests/test_study.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/study_tests/test_study.py) requires `compare()` and the study's code to give equal values of the 14 versions, standard errors and seed values on three synthetic cases, and the top-share values to within rounding. The critical values, and with them the intervals, are `compare()`'s own (D029). CI runs it in the study's locked environment.
- Definitions: [`tests/test_definitions.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/tests/test_definitions.py) checks every statistic, on all rows and on half-samples, without and with a propensity, for both kinds of outcome, against the definitions written row by row.
- Method: the standard errors of the versions come from half-samples, which Section 5.5 cites for RATE (Yadlowsky et al., Lemma 4). For the other versions they rest on analogy (Section 13) and on the simulations below. The critical values come from new draws of the treatments. If the treatment changes nothing and costs nothing, there are no outcome predictions and the draws treat the rows or groups the way the test did, a table at the top shares is wrong in 5% of the cases whatever the outcome. Otherwise this holds as the sample grows (D029).
- Separations by chance (D005, [`record.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/record.json)): in 400 trials of 4,000 rows with four models that score noise, some pair was separated in 5.25% of the trials under V3 and under V6, within the band of 2.2% to 7.8%, and in 3.0% (V5) to 7.5% (V11) under the others. Under at least one of the eight it was 10.5% (D016, [`versions.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/versions.json)).
- Standard errors (D005): in 400 trials with four models of different quality, the mean standard error divided by the standard deviation of the difference lay between 0.96 and 1.08 for every pair and version, within the band of 0.85 to 1.15.
- Models at the top shares (D017, [`top.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/top.json)): in 1,000 trials of 4,000 rows with three models at three shares, an outcome of 0 or 1 and the true outcome predictions, the simultaneous intervals covered all nine true differences in 94.6% of the trials, within the band of 93% to 97%, and each difference's interval covered it in 98.6% to 99.7%.
- Real-valued outcomes (D020, [`margin-rerun.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/margin-rerun.json)): in 1,000 trials of 10,000 rows with a skewed margin, 0 in about 64% of the rows, the intervals covered every true difference in 92.9% of the trials under V6 and 92.7% under V10, below the band of 93% to 97%, and in 93.2% to 94.9% under the other versions and at the top shares. In 2,000 more trials, half of them with a heavier tail, they covered 93.7% to 95.6% in each of 14 families (D023, [`heavy.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/heavy.json)).
- Few outcomes (D025, [`few.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/few.json)): 300 trials in each of ten cells, with two models at the share 0.9 and treating everybody best. With about 1, 3, 5, 10 and 20 purchases below the cut, the intervals covered all four true differences in 61.7%, 90.3%, 88.0%, 93.3% and 93.7% of the trials, and with skewed amounts as the outcome in 58.7%, 71.3%, 74.7%, 86.0% and 91.7%. With about 20, purchases reach 93% and skewed amounts do not.
- Wrong verdicts (D029, [`draws.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/draws.json), before the rule of 3 treated people): 1,500 trials in each of 96 cells, and in 93 of them every true difference is 0. The outcome is a purchase, a skewed amount, a number of orders, a profit that differs in every row or a value that is large in every row. Of the rows 5% to 95% are treated, or each row has a probability of its own, and in eight cells the rows come in groups. Some verdict of a table was wrong in up to 7.2% of the trials, within the bound of 8.3%, and in half of the tables in at most 4.5%. The tables are those of the top shares and of V3. The largest share is with skewed amounts, 6,900 rows and half of them treated, where 3 purchases on average lie beyond the cut. The next, 6.7%, is V3 with purchases, 6,000 rows and 90% treated. Of the other versions V10 was wrong in 7.3% there, and no other in more than 6.8%. In 80 of the cells, with other seeds ([`misses.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/misses.json)), version 0.3.0 was wrong in up to 34.8%, for the profit with 90% treated.
- Coverage (same record): 1,000 trials in each of nine cells, the four worlds of the entry on shares against nobody and everybody below with 50% and with 90% of the rows treated, and that of the real-valued outcomes above. The intervals of a table covered every true difference in 94.1% to 96.7% of the trials at the top shares, above the bound of 91.4%. For the margin it was 94.8% under V3, and 94.3% (V9) to 95.1% (V11) under the other versions.
- Right verdicts (same records): with an effect, 200 trials in each of 49 cells. This version, before the rule of 3 treated people, gave 70% as many right verdicts as version 0.3.0 did with other seeds. For purchases these are 113% with 50% of the rows treated, 83% with 80% to 95% treated and 46% where half of the rows have a probability of 0.5 and half of 0.95. For skewed amounts they are 99%, 55% and 40%. Version 0.3.0 was wrong in up to 13.0% of the trials with skewed amounts and 80% to 95% treated, in up to 21.7% with the two probabilities, and this one in up to 5.7% and 5.3%.
- A known weakness, amounts whose shape the treatment changes (same record): half of the rows treated, amounts with one mean in both arms, 1,500 trials each. With a log-SD of 1.5 in the treated arm and 0.5 in the other, and 8,000 rows, some verdict against nobody or everybody was wrong in 23.8% of the trials and between two models at a share in 8.4%. With 1.25 against 0.5 and 20,000 rows it was 11.2% and 5.9%, and with half the purchases at twice the amount and 8,000 rows 6.7% and 5.2%.
- A known weakness, groups treated as a whole of which some have a row in the other arm (D029, same record): with 20 stores and one such row, the two tables at the shares were wrong in 2.5% and 3.9% of 1,500 trials. With more such stores they are wrong more often.
- Test of the treated share (D014, [`shares.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.json)): in 1,680 runs on six kinds of data in which every row had the same probability of treatment, it stopped 10.
- Shares against treating nobody and everybody (D025, [`treat.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/treat.json)): 1,000 trials of 20,000 rows in each of four worlds, with three models at five shares and no outcome predictions. The simultaneous intervals covered all 30 true differences in 94.8% of the trials with a visit as the outcome, 93.4% with a visit that the treatment did not change, 94.5% with revenue, 0 in 97% of the rows, and 95.1% with revenue that the treatment did not change, all within the band of 93% to 97%. The intervals of the pairs of models covered all 15 in 94.2% to 96.1%. Where the treatment changed nothing and each treated row had a cost, the largest value of a share was above 0 in 20.8% of the trials for a visit and 70.0% for revenue, and some difference was separated on the wrong side of 0 in 0.0% and 0.6%.
- The answer (D030, D031, [`answers.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/answers.json)): 1,000 tests of 20,000 people in each of twelve cells, the four worlds of the entry on shares against nobody and everybody above with 10%, 50% and 90% treated. Some verdict of the table of the shares was wrong in up to 1.3% of the tests of a cell, some of V3 in up to 5.5%, and the advice, to treat what earns nothing or nobody where a plan earns something, in up to 1.3%, within the bound of 8.6%. With an effect, the share that the rows name earned 51%, 96% and 86% of the best plan's gain for visits with 10%, 50% and 90% treated, and 0%, 19% and 12% for revenue; the plan with the largest estimate 92%, 96% and 93%, and 77%, 85% and 81%. Where the test did not say, it earned 77% to 91%, over the cells with at least 100 such tests. Without an effect it lost 2% to 23% of the cost of treating everybody, and up to 23% where the test did not say; the rows lost up to 0.2%.
- The largest estimate in smaller tests (D042, [`sizes.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/sizes.json)): 1,000 tests in each of 54 cells, with 3,000, 6,000 and 10,000 people, 10%, 50% and 90% treated, the four worlds of the entry above and two in which the treatment does harm. Where the test did not say, the largest estimate earned 63% to 86%, 69% to 90% and 73% to 88% of the best plan's gain with an effect, by the number of people. Without one it lost up to 38%, 33% and 29% of the cost of treating everybody, never more than its own treatments cost, and with harm up to 85%, 64% and 44%. It lost anything in 56% to 86%, 44% to 84% and 35% to 82% of these tests without an effect, and in up to 67%, 55% and 43% with harm. Over all tests with an effect, as parts of the best plan's gain and with the range over the treated shares:

    | People | Outcome | The answer, and the largest estimate where it does not say | Only what the test shows to pay | Treating everybody |
    |---|---|---|---|---|
    | 3,000 | visit | 80% to 86% | 0% to 40% | 72% |
    | 3,000 | revenue | 63% to 77% | 0% to 5% | 78% |
    | 6,000 | visit | 84% to 90% | 0% to 72% | 72% |
    | 6,000 | revenue | 69% to 78% | 0% to 6% | 78% |
    | 10,000 | visit | 86% to 93% | 0% to 90% | 72% |
    | 10,000 | revenue | 73% to 81% | 0% to 10% | 78% |

    With revenue everybody was worth nearly as much as the best share, and in tests of 3,000 and 6,000 people the largest estimate earned no more than that on average.
- The estimate of a named share (D037, [`named.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/named.json)): in the tests of the entry above that said to treat a share, in the five cells with at least 100 of them. For visits with 10%, 50% and 90% treated the mean estimate was 38%, 7% and 20% above the mean true gain of the shares named, and for revenue with 50% and 90% treated 2.3 and 3.0 times it. The interval held the true gain in 99.8%, 99.6% and 99.3% of these tests, and in 98.2% and 91.5%.
- A verdict on a share with few treated people behind it (D044 to D046, [`rule.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/rule.json)): 1,000 tests in each of 18 cells, the people, outcomes and models of the entries above, in which treating a person earns just what it costs and raises the rate of visits by 25% or that of purchases by 28%, so that every verdict is wrong. Some verdict of the table of the shares was wrong in 0.8% to 7.4% of the tests of a cell. Without the rule of 3 treated people it was 3.0% to 40.8%, on other tests of the same cells ([`buyers.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/buyers.json)).
- Verdicts on a share where the treatment makes more people buy (D047, [`rise.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/rise.json)): 1,000 tests in each of 24 cells, the people, models and shares of the entry above, with a revenue as the outcome. Treating a person earns just what it costs, so that every verdict is wrong. No line was set. The logarithm of the amounts has a standard deviation of 0.9, 1.1 or 1.5, which makes that of the amounts 1.1, 1.5 or 2.9 times their mean. Some verdict of the table of the shares was wrong in:

    | People | Treated | Purchases raised from, to | Standard deviation of the logarithm | With the rule of 3 | Without it |
    |---|---|---|---|---|---|
    | 21,000 | 50% | 0.57% to 1.25% | 0.9 | 15.5% | 16.4% |
    | 6,000 | 50% | 3% to 6% | 1.1 | 14.5% | 14.5% |
    | 20,000 | 50% | 3% to 4.5% | 1.1 | 6.6% | 6.6% |
    | 6,000 | 50% | 3% to 6% | 0.9 | 11.3% | 11.4% |
    | 6,000 | 50% | 3% to 6% | 1.5 | 24.8% | 25.0% |
    | 20,000 | 50% | 3% to 6% | 0.9 | 6.8% | 6.8% |
    | 20,000 | 50% | 3% to 6% | 1.5 | 13.5% | 13.5% |
    | 6,000 | 50% | 3% to 9% | 0.9 | 10.4% | 10.4% |
    | 6,000 | 50% | 3% to 9% | 1.5 | 25.8% | 25.8% |
    | 20,000 | 50% | 3% to 9% | 0.9 | 7.1% | 7.1% |
    | 20,000 | 50% | 3% to 9% | 1.5 | 14.5% | 14.5% |
    | 6,000 | 10% | 3% to 6% | 0.9 | 7.2% | 29.3% |
    | 6,000 | 10% | 3% to 6% | 1.5 | 27.5% | 50.3% |
    | 20,000 | 10% | 3% to 6% | 0.9 | 5.6% | 6.6% |
    | 20,000 | 10% | 3% to 6% | 1.5 | 20.6% | 22.1% |
    | 6,000 | 50% | 3% to 4.5% | 0.9 | 9.0% | 10.9% |
    | 6,000 | 50% | 3% to 4.5% | 1.5 | 19.2% | 20.1% |
    | 20,000 | 50% | 3% to 4.5% | 0.9 | 5.2% | 5.2% |
    | 20,000 | 50% | 3% to 4.5% | 1.5 | 10.6% | 10.6% |
    | 6,000 | 50% | 3% to 3.6% | 0.9 | 4.4% | 6.7% |
    | 6,000 | 50% | 3% to 3.6% | 1.5 | 8.2% | 16.6% |
    | 20,000 | 50% | 3% to 3.6% | 0.9 | 5.5% | 5.5% |
    | 20,000 | 50% | 3% to 3.6% | 1.5 | 7.9% | 7.9% |
    | 20,000 | 10% | 0.57% to 1.25% | 0.9 | 8.5% | 42.2% |

    With the rule, a verdict that a share earns more than everybody was wrong in 2.3% to 23.4% of the tests of a cell and one that a share earns less than nobody in 0.9% to 7.2%. One that a share earns more than nobody was wrong in at most 1.2%, and one that a share earns less than everybody in at most 1.3%. The table of two models was wrong in 4.1% to 7.3%, that of V3 in 3.5% to 6.7%, and the answer named a share or everybody in at most 1.2%.
- Verdicts on a share where few people buy for much (D052, [`large.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/large.json)): 1,000 tests in each of 12 cells of 10,000 people with a revenue as the outcome. 40% buy for little, few buy for much, the treatment makes 1.5 to 3 times as many buy for much, and treating a person earns just what it costs. Some verdict of the table of the shares was wrong in 37.8% to 90.5% of the tests with 5 to 20 treated people who buy for much, and in 7.7% to 14.6% with 37.5 to 100 of them. In the tests in which fewer than 50 people, the largest outcomes first, brought half of the revenue it was wrong in 38.5%, in the others in 11.6%, so that 50 people or more are no promise either.
- Verdicts on a share where people spend more each (D054, [`each.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/each.json)): 1,000 tests in each of 8 cells of 6,000 or 20,000 people with a revenue as the outcome. 3% buy with treatment and without it, a treated buyer spends 1.5 or 2 times as much, and treating a person earns just what it costs. Some verdict of the table of the shares was wrong in 9.0% to 17.9% of the tests of a cell with 6,000 people and in 7.5% to 13.5% with 20,000.
- What that rule takes (D046, [`right.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/right.json), [`taken.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/taken.json)): in the 66 cells of the entries on the answer and on smaller tests it takes more than a tenth of the right verdicts of that table in 30 of the 62 cells that have at least 100 of them. A line set before the run allowed this in none, so that check is not met. The rule was added all the same, since without it the table is wrong far more often when few treated people buy (the entry on few treated people above). With 10% treated and an effect on revenue it takes 99.0%, 93.5%, 88.9% and 72.9% of them in tests of 3,000, 6,000, 10,000 and 20,000 people, and without an effect 90.4%, 60.2%, 53.3% and 45.7%. The plan that the answer names is the same in all 65,575 tests that did not stop. In 112 of them, all with harm, the answer says that the test does not show it, and no longer that nobody should be treated. The right verdicts taken, over all cells, by the treated people who bought and by what the treatment does:

    | Treated people who bought | It works | It does nothing | It does harm |
    |---|---|---|---|
    | 0 to 9 | 99.5% | 81.3% | 68.1% |
    | 10 to 19 | 93.9% | 55.2% | 21.8% |
    | 20 to 29 | 93.1% | 48.5% | 16.7% |
    | 30 to 49 | 88.7% | 59.4% | 5.4% |
    | 50 to 74 | 64.8% | 23.7% | 2.6% |
    | 75 to 99 | 60.2% | 29.0% | 2.4% |
    | 100 to 199 | 26.1% | 5.9% | 1.8% |
    | 200 to 499 | 1.0% | 0.9% | 0.2% |
    | 500 or more | 0.0% | 0.0% | 0.0% |
- The cells of the entry on wrong verdicts that the rule reaches (D046, [`reach.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/reach.json), [`draws-rule.jsonl`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/draws-rule.jsonl)): in 36 of the 157 cells of D029 some test has a row that the rule makes `few`. They were run again from the same seeds, now with the row of everybody against nobody. In the judged ones the table of the shares was wrong in at most 5.3% of the trials, and in the cell that had 7.2% in 0.2%, so the most over all tables is the 6.7% of V3. With half the purchases at twice the amount it was wrong in 6.2%. A `few` row has no interval and counts as one that misses its true difference. So in the three coverage cells reached, revenue with an effect, without one, and without one at 90% treated, that table covered every true difference in 92.1%, 78.4% and 93.2% of the trials, the second below the bound of 91.4%. In the trials without a `few` row it was 94.7%, 94.8% and 94.1%.
- The detectable difference (D032, [`detect.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/detect.json)): in twelve rows of these worlds a first test of 20,000 people gave the number of people at which `MDD_sim` is the row's true difference, and a new test of that size was drawn, 300 times each and 100 times for revenue with 90% treated. In eleven rows it found the difference in 75.3% to 88.0% of the tests, and in the twelfth, the top 30% against nobody for revenue with half of the people treated, in 68.0%, below its band around 75% to 85%. A few large amounts carry most of that variance, and the first test measured it badly: the sizes ran from 46,499 to 513,738 people. An option `--detect` that printed the size was therefore left out of version 0.5.0. `MDD_sim` and `--size` rest on the same arithmetic.
- Customers and copies (D033, [`rows.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/rows.json)): 2,000 files of 3,000 to 20,000 rows of each kind. Nothing was said in any of the 22,000 files whose rows were treated one by one, among them files with scores of few values, with several rows a customer, with pairs of which one is treated and with 5% or 95% treated. The command would have stopped on all 18,000 files with customers treated as a whole, and printed a note for all 2,000 files with 2% of second rows. In 1,000 tests of customers with four rows, 90% of them treated and no effect, some verdict of the shares or of V3 was wrong in 24.2% with a label for each row and in 10.1% with the customer as `--group`; three tables of 5% each give up to 15%.
- The note on a column in which the treated share differs (D036, [`drift.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/drift.json)): 2,000 files of 3,000 to 20,000 rows of each kind. No column was named in the 6,000 files with one treated share, nor in 4,000 with 200 parts of about 20 rows, nor in 4,000 with 90 parts of about 100 rows. In the files in which a column set the share, by 20 points over four weeks or 40 points over 30 countries, that column alone was named in 8,000 of 8,000. This was the third check, with a rule of 99% of the files of each kind. The first, of a form with another variance, failed because a column was named in 1 of 6,000 files with one treated share (D034, [`rows.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/rows.json)). The second, of the form in use, named the column in 7,999 of 8,000 files and failed, as its rule asked for all (D035, [`columns.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/columns.json)).
- Parts with treated shares of their own (D034, [`strata.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/strata.json)): 1,500 tests without an effect in each of seven cells: purchases and amounts in four weeks treated 20%, 40%, 60% and 80%, in 15 countries and in 60 days, and customers with four rows. With `--strata` some verdict of a table was wrong in up to 6.1% of the tests, within the bound of 8.3%, and in that of the shares against nobody and everybody in up to 4.9%. Without it, 300 tests a cell in the weeks and the countries, that table was wrong in 13.0% to 56.3%. With an effect the strata gave 99% as many right verdicts as the true probabilities.

## Run time

A run computes the half-samples and then the new draws of the treatments (D029). Versions 0.3.0 and 0.4.0 beside each other on one machine, one run after the other (Intel Xeon at 2.10 GHz, four processors, Python 3.14.6, numpy 2.5.5; [`timing/versions.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/versions.json)):

| Run | Rows | Processes | 0.3.0 (s) | 0.4.0 (s) | Of these the draws (s) | Peak memory of the largest process, 0.3.0 (MiB) | 0.4.0 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| two models, V3, 2,000 replicates | 1,000,000 | 1 | 310 | 426 | 66 | 412 | 443 |
| the same with five top shares | 1,000,000 | 1 | 663 | 574 | 228 | 481 | 445 |
| five models, all eight versions, 200 replicates | 100,000 | 1 | 18.6 | 23 | 4.0 | 171 | 179 |
| five models, all eight versions, 200 replicates | 100,000 | 4 | 7.3 | 9.8 | 3.1 | 171 | 180 |
| five models, all eight versions, 200 replicates | 1,000,000 | 1 | 234 | 264 | 44 | 1,004 | 1,019 |
| five models, all eight versions, 200 replicates | 1,000,000 | 4 | 80 | 126 | 45 | 1,004 | 1,020 |
| five models, all eight versions, 200 replicates | 4,200,000 | 1 | 1,468 | 1,734 | 290 | 4,023 | 4,055 |
| five models, all eight versions, 200 replicates | 4,200,000 | 4 | 363 | 860 | 452 | 4,023 | 4,055 |

The half-samples of the first row are the same work in both versions and took 309 and 358 seconds, so a smaller difference than that may be chance. With top shares 0.4.0 needs fewer sums in each half-sample, as their standard errors come from a formula. Worker processes share the half-samples, and the draws run in one process. At 4,200,000 rows the draws took longer in the run with four processes. Workers add their own memory to that of the largest process. The default 2,000 replicates take ten times as long as these 200: at 4,200,000 rows about 282 minutes in one process and 137 in four.

After the first half-samples the command says on standard error how long the others take. The new draws come after them, and in the table they took from about a fifth of the time of the half-samples to more than that time. Other work on the machine makes both longer.

When you run several commands at once, set the environment variable `OPENBLAS_NUM_THREADS` to 1. By itself each run gives its matrix products to all processors, and the runs then wait for each other. On four processors a run with 60,000 rows took 5.0 to 5.7 seconds alone, and two at once took 52.4 to 61.2 seconds. With the variable set they took 5.4 to 6.0 and 5.8 to 5.9 seconds ([`timing/together.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/together.json)).

Seconds per half-sample at 1,000,000 rows and two models, in one process on an Intel Xeon at 2.80 GHz with the same software ([`timing/primary.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/primary.json)): 0.57 with all eight versions, and with one named 0.20 under V3 and V2*, 0.21 under V5 and V9, 0.08 under V4, 0.26 under V6, 0.15 under V10 and 0.27 under V11.

## Where the code comes from

The code is a copy of the study's in [`ranking/`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking), so a later change there is not carried over. The package was added after the study's test sets were read and enters none of its results. The second study, on EFIN, computes its statistics with version 0.2.0 ([Section 6](https://github.com/sHyanorn/uplift-checks/blob/main/efin/PREREGISTRATION.md) of its registration). numpy's random generator does not promise the same stream across its versions, so the critical values, the standard errors, and V4 and the causalml versions on tied scores can differ between numpy versions by Monte Carlo error.
