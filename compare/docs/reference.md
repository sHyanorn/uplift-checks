# Reference

The options, the output, the definitions, the simulation checks and the run times of `uplift-compare`. The [README](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md) says how to use it and lists its limits. "Section" means a section of the study's registration, [`ranking/PREREGISTRATION.md`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking/PREREGISTRATION.md), and D001 to D060 are entries of [`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md).

## Options

| Option | Meaning |
|---|---|
| `--treatment` | a column of 0 and 1, with both present: 1 for everybody drawn for treatment, reached or not, and 0 for the control group |
| `--outcome` | a column of 0 and 1 with both present, or of finite numbers ([Real-valued outcomes](#real-valued-outcomes)). Larger has to be better: for churn, give 1 to those who stayed. Both groups must be able to have it, so do not take the use of the coupon |
| `--model NAME=COL[,COL...]` | the model's predicted uplift, one column per training seed, seed 0 first; every model has the same number of columns, so a rule beside models with three seeds is named three times, as in `--model recent=recent,recent,recent`. Values and intervals use the first column, and the others only check that each difference keeps its sign. Score only people from whom the model did not learn |
| `--mu0`, `--mu1` | the outcome predicted under control and under treatment, from models fitted outside the test set, for the AIPW scores of V6, V11 and the top shares; without them these use IPW scores. Predictions equal to the outcome in every row were made from it and stop the command |
| `--group` | the customer, or another label that rows share which depend on each other. Rows with the same label are kept or left out together in each replicate, as the study does with rows of identical features (Section 5.5); by default every row is its own group. A group with one treatment and one probability of treatment gets a new treatment as a whole, and the rows of any other group one by one (D029) |
| `--propensity` | the probability with which each row was drawn for treatment, above 0 and below 1; weights the rows in the eight versions and at the top shares. If no group has rows in both arms, the rows of a group need one probability, or the command stops |
| `--strata` | a column of the parts of the test that had treated shares of their own, such as the week, the campaign or the country, set before anybody was treated: the outcome, the treatment and the scores are refused, and a column that the treatment changed under another name gives wrong verdicts. The probability of treatment of a row is then the treated share of its part, and all else is as with `--propensity`, which it excludes. A part with rows of one arm only stops the command, and so does a group that was treated as a whole and has rows in several parts (D034). It takes one column: if both the week and the country had shares of their own, join them into one |
| `--primary` | the one version to compute and report, chosen before the results are seen (D016); the top shares and the test of the treated share stay |
| `--top` | a share of the rows, above 0 and at most 1; repeatable |
| `--cost` | the cost of treating one row in units of the outcome, taken off the values of `--top`; default 0. It moves every model's value at a share alike, so the differences between models do not depend on it. The width of the intervals against nobody and everybody does (D050). With an outcome of 0 and 1 a cost of 1 or more can never pay and is refused (D061) |
| `--size` | a planned test size, counted in groups, which are rows without `--group`; repeatable. The tables print `MDD_sim` at this size, in the units of the row, and with `--details` `MDD` |
| `--replicates`, `--seed` | the number of half-samples, default 2,000 and at least 20 (D061), each with five new draws of the treatments, and the place in the random keys, default 0 |
| `--processes` | worker processes, default 1; more than 1 on Linux and macOS only, since Windows has no fork server |
| `--details` | print every row with its standard error, seed rule and detectable differences, per person and not per 1,000, and the models' values, as version 0.4.0 did |
| `--json`, `--version` | print the full result as JSON; print the package's version |

The file is a CSV in UTF-8 with a header row, columns separated by commas. Cells that are empty or marked as missing, such as `#N/A`, and other bad values stop the command with the column, their number, and the row and the value of the first, the header being row 1 of the file. The command also stops when a row has more cells than the header row, when a column that you name stands twice in the header row, and when the file is compressed (D061). In `compare()` a row is named by its label in the DataFrame's index. The command also stops when a half-sample lacks treated rows, control rows or, for an outcome of 0 or 1, outcomes of 1, whichever version is named.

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

Without `--propensity` every version assumes that each row had the same probability of treatment. A model that ranks rows treated with probability 0.8 above rows treated with probability 0.2 would otherwise be separated from one that scores noise, with no difference in effect between them. So the command tests, for each model, whether the treated share is the same in every decile of its first score column, and stops with the model and the shares when it differs (D014). The message asks whether the columns of the treatment and the outcome are the wrong way round, whether customers have several rows (`--group`), whether weeks, campaigns or countries had treated shares of their own (`--strata`), and then says that it can be chance, which stops about 1 in 200 sound files. At a chance below 1 in 1,000,000 it no longer says so: in that file the probability of treatment changes with the score, no fixed probability fits, and without the real ones or the column by which people were split it cannot compare the models (D060). The message names each column of 2 to 100 values in which the share differs, by the rules below. Such a column is the likeliest cause, unless the test made it (D058). If each row was really drawn with a known probability, also one and the same for all, always give it as `--propensity`: then the rows are held against it, as below, which also shows when some are missing, such as the control people who did not visit. A probability that you only suppose does not help: with 0.5 in every row the command can run and the verdicts can still be wrong ([Checks](#checks)).

The test is a Wald test of equal shares whose covariance counts each group as one unit, with a tie block counted in the decile of its middle row. Its statistic is referred to Hotelling's F with the number of groups, and the command stops at p below 0.005 divided by the number of models. With fewer groups than deciles there is no test, and the command asks for the propensity column. The test cannot see a probability that differs between rows without a relation to any model's score, and the note below sees it only where a column of the file shows it. The values of the top shares and their differences from nobody and everybody are then wrong, so give the column whenever the design used different probabilities. With `--strata` the test runs within the parts. A propensity column that holds the treated share in every row gives exactly the results of a run without one.

Without `--group` the command looks at rows with the same values in every column of scores and predictions. If each was treated on its own, a set of such rows holds both treated and control rows with a known probability. If at most half as many sets do as these probabilities add up to, and chance would give so few less than once in 1,000,000 files, the rows were treated together, as those of one customer are. The command then stops if such sets hold a tenth of the rows, and otherwise prints a note (D033). It cannot see customers whose scores change from row to row. If the rows were treated one by one after all, a column with another label in every row as `--group` lets the command run. Rows that repeat an earlier one in every column get a note, unless equal scores are common by chance.

With `--propensity` the command compares the number of treated rows with the sum of the probabilities: in all rows, in each decile of the probabilities, and in each decile of the first score column of each model. It stops when they lie apart by a tenth or more of the rows that the probabilities expect in the smaller arm, and by more than chance gives once in 1,000,000 files, whichever rows of a group were treated together (D040). The message asks whether the treatment and the outcome are the wrong way round and whether the probability is that of being left out. The check cannot see columns the wrong way round where about as many people bought as were treated and no score has a decile whose share of buyers is a tenth away from that, nor much in a file where one group holds 5% of the rows or more, such as one label for all guests. A smaller difference runs. Where the probability is the same in every row, the gain of a share does not depend on it, and its interval little. If only a part `k` of the control rows was kept, the probability of a kept row is `e / (e + (1 - e) k)`.

The command also looks at each column that no option names and that has 3 to 100 values, such as the week or the country. A note names the column if the treated shares of its values differ by 10 points or more, and by more than chance gives once in 1,000,000 files, and asks whether it was set before anybody was treated (D036). Values with fewer than 100 rows, or in which fewer than 5 treated or 5 control people are expected, do not count, and a column that only tells the treated rows from the others is not named. It is a note and no stop, as a column that the treatment changed, such as the number of orders, looks the same. Name the column as the strata only if it was set before anybody was treated. People with equal numbers of orders spend much the same, so with that number as the strata the gain disappears and treating everybody can seem to lose. The answer begins with the note and says of each verdict that it is in doubt (D038).

A column of two values, such as VIP, new customer or a visit, is held to the same rules and is named in the last line of the answer, which begins with "Also:" (D057). The line puts no verdict in doubt, as the test itself makes many of these columns: where the mail works, the treated share is higher among the people who visited. What to do is the same. If the column was set before anybody was treated, name it as the strata, and if the test made it, ignore the line. A flag that is written as yes or left empty has two values, the second one empty. `--strata` takes no empty cell, so write a value there first, such as no. In every other column the empty cells do not count.

With `--top` and an outcome other than 0 and 1 a note says when the people who bring half of the total are fewer than 10 and none of them was treated (D056). The largest come first, up to the one with whom the half is reached, and all who bring as much as that one count too. The rows of a customer named with `--group` are added up, returns are taken off, and a customer whose sum is below 0 counts as 0. The verdicts on everybody and on a share are then in doubt, as chance can do this and so can a treatment that drives such customers away: the file does not tell the two apart. With half of the people treated chance leaves out all of 7 or more such customers in fewer than 1% of the tests, so there the treatment is the likelier cause. The price is a verdict in doubt that is right. Where the treatment does harm this was so in 8.2% of simulated tests of 3,000 people with 10% treated, in 2.8% with 50% treated and in 1.9% of those of 4,500 people with 20% treated. Where it did nothing for its cost it was 1.1% with 3,000 people and 10% treated. In every other kind of test it was at most 0.3%, and none where the treatment worked ([`untreated.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/untreated.json)).

Where everybody seems to lose, an answer in doubt says to keep what you do now and run a larger test (D056).

## Output

`compare()` returns the dict that `--json` prints. Its top level gives the number of rows, treated rows and groups, the models, the number of score columns, replicates and seed, whether outcome predictions and treatment probabilities were given, and the versions of uplift-compare, numpy, pandas and, with the extra, causalml and scikit-uplift.

- `answer`: the answer in words, the last lines that the command prints (D031). It is made from the rows: gains are the differences of `against` times 1,000, the interval first and then the estimate (D037). It is text to read; a program takes the numbers from the rows.
- `notes`: what in the rows of the file can make the verdicts wrong ([The checks of the rows](#the-checks-of-the-rows)); the answer begins with them, each after `Check first:`.
- `columns of two values`, only when the treated share differs between the two values of a column: for each such column the share at each value, with `""` for the empty cells. The last line of the answer names them. They put no verdict in doubt, so they are not in `notes`.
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
| `se` | standard deviation (ddof 1) of the difference over the replicates. Replicate `r` keeps half of the `G` groups, `default_rng([20261115, 1, seed, r]).choice(G, G // 2, replace=False)`, and recomputes every statistic on them, the treated share included, with the scores and row weights fixed (half-sample bootstrap, Section 5.5). In `top` it is that of two weighted means, by group (D029), and against nobody and everybody it grows where few people with an outcome decide the difference (D050, D055) |
| `c` | the two critical values of the family, for the lower and for the upper ends of its intervals. The treatments are drawn again, five times for each replicate, and the outcomes stay. The first is the 97.5th percentile over the draws of the largest difference over its SE, and the second that of the largest of the negatives (D029). Against nobody and everybody the draws come from a test in which treating a person earns what it costs, so there the two depend on `--cost` (D050) |
| `low`, `high` | `d - c[0] SE` and `d + c[1] SE`: 95% intervals that hold for all differences of the family at once |
| `seed values`, `seed rule` | the difference on each score column; the rule holds when every value has the sign of the first. With one column per model it is `null` and not applied |
| `separated` | 1 or -1 (the sign of the difference) when the interval excludes 0, the seed rule holds, the SE is above 0 and `few` is false, otherwise 0; the command prints `a > b`, `a < b` and `no`, or `no (seeds)` when only the seed rule stands against a verdict |
| `few` | [no outcome decides](#few-outcomes) the difference, or its SE is 0. It gets no verdict, and `low`, `high`, `MDD` and `MDD_sim` are `null`; the command prints `few` and leaves them blank |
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
| anything else | the test does not say: run a larger test, and until then keep what you do or, if everybody is `a < b` and no note puts that in doubt, stop treating everybody; or treat the share with the largest estimate, or nobody if none is above 0 |

Where the line speaks of the largest estimate and a share that is left out has a larger one, it names the model that it leaves out (D061). If only a model that another beats has a share that is shown to pay, that share is named, and the line adds that this model ranks people worse over the whole test and that none of the shares of the better one is shown to pay.

The named share has the largest estimate of those shown to pay, so that estimate is too high on average, most of all where a test of this size seldom shows that a share pays ([Checks](#checks)). Plan with the interval.

Where treating everybody is shown to lose, the line asks to check that a 1 in the column of the treatment means treated and that a larger outcome is better. With half of the people treated nothing in the file shows a column the wrong way round, and a gain then looks like a loss (D060, D061).

A share can end among people with the same score, as those of a rule of few values. If they are 1% of the people or more, the line that names the share says how many they are and how many of them to treat, drawn by lot. The estimate counts each of them in that proportion, which is the mean over all such draws (D060).

What the largest estimate earned and lost in tests as undecided comes from simulated ones of 3,000, 6,000, 10,000 and 20,000 people ([Checks](#checks)). A test gets the numbers of the largest of these sizes that is not above its own, one of 8,000 people those of 6,000, as the largest estimate of a smaller test earns less at worst and loses more. Below 3,000 people the answer says that this was not measured, and above 20,000 that it was not simulated for a test as large. Harm was not simulated with 20,000 people, so the sentence for them does not name it. The losses are parts of the cost of treating everybody, so without `--cost` the answer leaves them out. An estimate whose row is [`few`](#few-outcomes) stands without an interval, and the answer says so.

### Top shares

The value at share `s` is `(1/n) Σ_i a_i Γ_i - cost × s`, the budget value of Section 8 (H5) less the cost: the outcome gained per row of the test set by treating those rows and no others. `Γ_i` are the scores of V6 and V11, and `a_i` is 1 for the first `s n` rows by the model's first score column and 0 for the others, the row or tie block at the cut entering in proportion. The value of treating nobody is 0 and that of everybody `(1/n) Σ_i Γ_i - cost`. Models that treat the same rows at a share, as all do at share 1, have the same value and their pair is identical; so is the difference between share 1 and everybody.

The pairs of models form one family over all shares (D017), and the differences from nobody and everybody another, over all models, shares and both comparisons and the row of everybody against nobody (D025, D030). Each family has a 5% error of its own.

### A cost that differs by person

If some people cost more to treat than others, give the mean cost of the treated people as `--cost`. The value of a share is then too high where its people cost more than the mean, and too low where they cost less.

Give the mean also where you know what each treated person cost, such as a shipment. With each cost taken off the outcome before, every treated person has an outcome of their own, and the command no longer sees that no purchase decides a difference ([`few`](#few-outcomes)). That way was tested in two kinds of tests alone, both with rare purchases. The table of the shares was wrong in 0.8% of those of 2,300 people and in 0.4% of those of 6,900 (D053, [`carry.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/carry.json)), and with the mean cost in 0.2% and 0.3% (D043 and D051, [`0.6.0/rare.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/rare.json)). A coupon taken off the purchase that it was used for, as in [Real-valued outcomes](#real-valued-outcomes), leaves those who bought nothing at 0.

### Few outcomes

An outcome decides a difference when it is not the median of its arm, which is 0 for rare purchases, and the two sides treat its row differently, or in the table of a version give it another place. A difference is `few` when no outcome decides it, as when no purchase lies outside a share, or when its standard error is 0, in the data or in every new draw of the treatments (D029). In the first case the test says nothing on the people left out. Only an `identical` pair is exempt.

A difference that a few outcomes decide has an interval. In the draws the outcomes of a small control group fall into either arm, so the interval is wider on the side where a few outcomes could have fallen by chance.

Against nobody and everybody it is wider still (D050, D055). A share of 90% is compared with everybody through the last tenth of the people, and if these happen to hold no large amount, their mean and its standard error both come out too low. So the standard error takes their mean square as if more people of the arm with an outcome were among them. If in the other arm the same people have smaller amounts than the rest, so have these. They are 20 if all amounts are alike, as with an outcome of 0 or 1. If few people hold most of the total they are more, so that about 20 of those few are among them: 20 times the mean of the squared amounts over the square of their mean, each amount less the median of its arm and without its sign, over the rows in which it is not 0.

Read the MDD for how little a small test set can find, and [Checks](#checks) for how often a verdict was wrong.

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
Also: the treated share differs between the two values of 'y' (46% at 0, 57% at 1). Was one set before anybody was treated, such as VIP or new customer? Then the verdicts can be wrong: run again with it as the strata (--strata), joined into one column with any other such one. Did the test make it, such as a visit or a purchase? Then ignore it.
```

The values are in units of the outcome. Under V3, A scores 0.38 above C, with the interval [0.19, 0.57], and is not separated from B. The last line names the purchases, which the treatment changed, so it is to be ignored ([The checks of the rows](#the-checks-of-the-rows)).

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
- Wrong verdicts (D029 and D055, [`0.6.0/carriers/draws.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/draws.json)): 1,500 trials in each of 96 cells, and in 93 of them every true difference is 0. The outcome is a purchase, a skewed amount, a number of orders, a profit that differs in every row or a value that is large in every row. Of the rows 5% to 95% are treated, or each row has a probability of its own, and in eight cells the rows come in groups. Some verdict of a table was wrong in up to 6.7% of the trials, within the bound of 8.3%, and in half of the tables in at most 4.5%. The tables are those of the top shares and of V3. The largest share is V3 with purchases, 6,000 rows and 90% treated. Of the other versions V10 was wrong in 7.3% there, and no other in more than 6.8%. The table of the shares against nobody and everybody was wrong in at most 6.2%, with visits treated one by one. In 80 of the cells, with other seeds ([`misses.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/misses.json)), version 0.3.0 was wrong in up to 34.8%, for the profit with 90% treated.
- Coverage (same record): 1,000 trials in each of nine cells, the four worlds of the entry on shares against nobody and everybody below with 50% and with 90% of the rows treated, and that of the real-valued outcomes above. The intervals of a table covered every true difference in 94.1% to 96.7% of the trials at the top shares, above the bound of 91.4%. For the margin it was 94.8% under V3, and 94.3% (V9) to 95.1% (V11) under the other versions.
- Right verdicts (same records): with an effect, 200 trials in each of 49 cells. This version gave 89% as many right verdicts as version 0.3.0 did with other seeds. For purchases these are 127% with 50% of the rows treated, 101% with 80% to 95% treated and 69% where half of the rows have a probability of 0.5 and half of 0.95. For skewed amounts they are 101%, 82% and 54%. Version 0.3.0 was wrong in up to 13.0% of the trials with skewed amounts and 80% to 95% treated, in up to 21.7% with the two probabilities, and this one in up to 5.5% and 5.3%.
- A known weakness, amounts whose shape the treatment changes (same record): half of the rows treated, amounts with one mean in both arms, 1,500 trials each. With a log-SD of 1.5 in the treated arm and 0.5 in the other, and 8,000 rows, some verdict against nobody or everybody was wrong in 13.3% of the trials and between two models at a share in 8.4%. With 1.25 against 0.5 and 20,000 rows it was 8.0% and 5.9%, and with half the purchases at twice the amount and 8,000 rows 4.7% and 5.2%. The entry on every design below has the first two with other seeds.
- A known weakness, groups treated as a whole of which some have a row in the other arm (D029, same record): with 20 stores and one such row, the two tables at the shares were wrong in 2.7% and 3.9% of 1,500 trials. With more such stores they are wrong more often.
- Test of the treated share (D014, [`shares.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.json)): in 1,680 runs on six kinds of data in which every row had the same probability of treatment, it stopped 10.
- Shares against treating nobody and everybody (D025, [`treat.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/treat.json)): 1,000 trials of 20,000 rows in each of four worlds, with three models at five shares and no outcome predictions. The simultaneous intervals covered all 30 true differences in 94.8% of the trials with a visit as the outcome, 93.4% with a visit that the treatment did not change, 94.5% with revenue, 0 in 97% of the rows, and 95.1% with revenue that the treatment did not change, all within the band of 93% to 97%. The intervals of the pairs of models covered all 15 in 94.2% to 96.1%. Where the treatment changed nothing and each treated row had a cost, the largest value of a share was above 0 in 20.8% of the trials for a visit and 70.0% for revenue, and some difference was separated on the wrong side of 0 in 0.0% and 0.6%.
- The answer (D030, D031 and D055, [`0.6.0/carriers/answers.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/answers.json)): 1,000 tests of 20,000 people in each of twelve cells, the four worlds of the entry on shares against nobody and everybody above with 10%, 50% and 90% treated. Some verdict of the table of the shares was wrong in up to 0.8% of the tests of a cell, some of V3 in up to 5.5%, and the advice, to treat what earns nothing or nobody where a plan earns something, in up to 0.7%, within the bound of 8.6%. With an effect, the share that the rows name earned 66%, 96% and 86% of the best plan's gain for visits with 10%, 50% and 90% treated, and 0%, 19% and 13% for revenue; the plan with the largest estimate 92%, 96% and 93%, and 77%, 85% and 81%. Where the test did not say, it earned 77% to 91%, over the cells with at least 100 such tests. Without an effect it lost 2% to 23% of the cost of treating everybody, and up to 23% where the test did not say; the rows lost up to 0.3%.
- The largest estimate in smaller tests (D042 and D055, [`0.6.0/carriers/sizes.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/sizes.json)): 1,000 tests in each of 54 cells, with 3,000, 6,000 and 10,000 people, 10%, 50% and 90% treated, the four worlds of the entry above and two in which the treatment does harm. Where the test did not say, the largest estimate earned 63% to 86%, 69% to 91% and 73% to 87% of the best plan's gain with an effect, by the number of people. Without one it lost up to 37%, 33% and 29% of the cost of treating everybody, never more than its own treatments cost, and with harm up to 85%, 64% and 44%. It lost anything in 56% to 86%, 44% to 84% and 35% to 82% of these tests without an effect, and in up to 67%, 55% and 43% with harm. Over all tests with an effect, as parts of the best plan's gain and with the range over the treated shares:

    | People | Outcome | The answer, and the largest estimate where it does not say | Only what the test shows to pay | Treating everybody |
    |---|---|---|---|---|
    | 3,000 | visit | 81% to 86% | 1% to 39% | 72% |
    | 3,000 | revenue | 63% to 77% | 0% to 5% | 78% |
    | 6,000 | visit | 85% to 90% | 4% to 72% | 72% |
    | 6,000 | revenue | 69% to 79% | 0% to 7% | 78% |
    | 10,000 | visit | 86% to 93% | 18% to 90% | 72% |
    | 10,000 | revenue | 73% to 82% | 0% to 11% | 78% |

    With revenue everybody was worth nearly as much as the best share, and in tests of 3,000 people the largest estimate earned less than that on average.
- The estimate of a named share (D037 and D055, [`0.6.0/carriers/named.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/named.json)): in the tests of the entry on the answer that said to treat a share, in the five cells with at least 100 of them. For visits with 10%, 50% and 90% treated the mean estimate was 32%, 7% and 20% above the mean true gain of the shares named, and for revenue with 50% and 90% treated 2.3 and 3.0 times it. The interval held the true gain in 99.7%, 99.6% and 99.1% of these tests, and in 97.8% and 91.3%.
- The same on one real test (D059, [`0.6.0/criteo.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/criteo.json), [`criteo-logistic.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/criteo-logistic.json), [`criteo-hundredth.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/criteo-hundredth.json)): 200 samples of 20,000 people from Criteo's test for each of three pairs of a T-learner and an S-learner, outside the test sets of both studies, with a visit as the outcome and a cost of 0.005 visits for each treated person. The mean estimate of the shares that the answer named stands beside the mean of what the same shares come to on all 7,045,770 people. That is an estimate too, by the same formula on more people. In the whole test the treated share differs a little with the scores, so it is not the true effect, and the command stopped some samples for it.

  | Models | Samples that name a share | Stopped | Estimate above that on all people | Intervals that hold the latter |
  |---|---:|---:|---:|---:|
  | gradient boosting | 132 | 17 | 32% | 130 |
  | logistic regression | 126 | 11 | 36% | 123 |
  | gradient boosting on a tenth of the training rows | 80 | 6 | 51% | 79 |

  The fewer the samples in which a share is shown to pay, the higher the estimate runs in these, so other models and other tests can give more than 51%.
- A verdict on a share with few treated people behind it (D044 to D046, D051 and D053, [`0.6.0/rule.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/rule.json) and [`carry.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/carry.json)): 18 cells, the people, outcomes and models of the entries above, in which treating a person earns just what it costs and raises the rate of visits by 25% or that of purchases by 28%, so that every verdict is wrong. Some verdict of the table of the shares was wrong in 4.1% to 4.9% of 1,000 tests of a cell with visits, within the bound of 8.6%, and in 2.6% to 4.4% of 1,500 with revenue, within that of 8.3%.
- Verdicts on a share with an amount as the outcome (D053 and D055, [`carry.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/carry.json)): 1,500 tests in each of 189 cells. Three lines were set before the run, and all are met. In 143 cells, in 141 of which every verdict is wrong, some verdict of the table of the shares was wrong in at most 7.2% of the tests, within the bound of 8.3%. The treatment raises purchases up to 3 times or amounts up to 2.2 times and earns just what it costs, or it changes nothing. With the intervals of D050, on the same tests, 11 of these cells were beyond the bound, with up to 46.4%. For each 100 tests with a right verdict with those intervals there are 99 to 101 now, in each of the three worlds of the table below.
- Few people who buy for much (D052 and D053, same record): 40% or 60% of the people buy for little, few buy for much, and the treatment makes 1.5 to 3 times as many buy for much and earns just what it costs. Some verdict of the table of the shares was wrong in 3.4% to 7.2% of the tests of each of 15 cells of 10,000 people, with 5 to 100 treated people who buy for much on average. With version 0.5.0 it was 7.7% to 90.5% in 12 of them ([`large.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/large.json)). In 13 of the 1,500 tests of the cell with 5 such people none of them was treated, and the table was wrong in all 13.
- What a file shows where hardly any treated person buys for much (D055, [`0.6.0/carriers/largest.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/largest.json)): 1,500 tests in each of six cells like those of the entry above, with 10,000 people and 2, 3 or 5 treated people who buy for much on average. With half of the people treated some verdict of the table of the shares was wrong in 14.8%, 9.4% and 7.0% of the tests, and with a fifth in 16.3%, 10.6% and 5.1%. Most of these say that everybody earns less than nobody. The answer named a share or everybody in 15 of the 9,000 tests. Take the people with the largest outcomes, the largest first, until they bring half of the total:

    | People who bring half | Treated among them | Tests | Some verdict wrong |
    |---|---|---|---|
    | fewer than 10 | none | 548 | 61.1% |
    | fewer than 10 | one | 1,625 | 7.4% |
    | fewer than 10 | two or more | 4,859 | 1.2% |
    | 10 to 49 | any | 1,130 | 8.2% |
    | 50 or more | any | 799 | 42.9% |

  The first row has 35.3% of the wrong tests and the last 36.2%. The command has [a note](#the-checks-of-the-rows) for the first (D056). In the last hardly any large purchase came up in either group. Its file looks like that of a shop without such purchases, and only earlier sales tell the two apart.
- People who spend more each (D053 and D054, same record): 3% buy with treatment and without it, a treated buyer spends 1.5 or 2 times as much, and treating a person earns just what it costs. Some verdict of the table of the shares was wrong in 4.5% to 6.3% of the tests of each of 8 cells of 6,000 or 20,000 people. With version 0.5.0 it was 7.5% to 17.9% ([`each.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/each.json)).
- People who stay (D051, [`0.6.0/again.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/again.json)): 1,000 tests in each of four cells in which most people have an outcome of 1, as customers who stay, and every verdict is wrong. Some verdict of the table of the shares was wrong in at most 4.8% of the tests of a cell, within the bound of 8.6%.
- The number of half-samples (D051, [`0.6.0/again-2000.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/again-2000.json)): the checks run with 20 to 200 half-samples and the command with 2,000. One cell with a revenue ran with both before the last change of the intervals (D055), and the table of the shares was wrong in 4.2% of its 1,000 tests with 200 and in 4.3% with 2,000.
- Every design in which the table of the shares can only be wrong (D051 and D055, [`0.6.0/carriers/zero.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/zero.json), counted from the records of the other entries): every true difference is 0. In 201 designs, with 660 to 100,000 people, 5% to 95% of them treated, and purchases up to 3 times or amounts up to 2.2 times as large with treatment, some verdict of that table was wrong in at most 7.2% of the tests. In the 60 of them with an outcome of 0 or 1 it was at most 6.2%. Two kinds of design are not among them:
  - Hardly any treated person buys for much (the entry on `largest.json` above). With 2, 3 and 5 such people on average the table was wrong in 14.8%, 9.4% and 7.0% of the tests with half of the people treated, and in 16.3%, 10.6% and 5.1% with a fifth.
  - The treatment changes how much the amounts spread and leaves their mean. With a log-SD of 1.5 for the treated people and 0.5 for the others and 8,000 people the table was wrong in 12.3%, with 1.3 and 0.9, twice the purchases and 10,000 people in 9.0%, with 1.4 and 0.7 and 10,000 people in 8.5%, and with 1.25 and 0.5 and 20,000 people in 7.5%. The log-SD is the standard deviation of the logarithm of the buyers' amounts, which a file shows for each group. With returns, take it over the amounts above 0. No check here has a remedy for such a file.
- How often a test shows something on a share (D049 and D053, [`wider.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/wider.json) for visits and `carry.json` for revenue): the part of the tests with some right verdict in that table, in the worlds of the entry on smaller tests above. For a visit that the treatment makes more likely it was 26.9% to 100.0%, and with a revenue

    | People | Treated | It works | It does nothing | It does harm |
    |---|---|---|---|---|
    | 4,500 | 20% | 1.1% | 13.0% | 44.7% |
    | 4,500 | 50% | 8.4% | 11.8% | 62.9% |
    | 4,500 | 80% | 8.7% | 0.5% | 12.8% |
    | 12,000 | 20% | 2.7% | 20.6% | 74.5% |
    | 12,000 | 50% | 16.0% | 23.0% | 91.1% |
    | 12,000 | 80% | 17.1% | 1.5% | 55.5% |
    | 40,000 | 20% | 11.3% | 44.9% | 98.0% |
    | 40,000 | 50% | 44.0% | 62.1% | 100.0% |
    | 40,000 | 80% | 36.4% | 14.8% | 99.5% |

- How many people it takes where the amounts follow a score (D051 and D053, `carry.json`): 1,500 tests in each of six cells, in which the treatment earns twice its cost. With half treated some right verdict stood in that table in 30.1%, 78.3% and 99.4% of the tests of 10,000, 20,000 and 40,000 people, and with 30% treated in 25.6%, 81.9% and 99.9% of those of 15,000, 30,000 and 60,000. In the smallest it was 82.8% and 74.6% with the intervals of version 0.5.0 ([`0.6.0/twice.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/twice.json)).
- The detectable difference (D032 and D055, [`0.6.0/carriers/detect.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/detect.json)): in twelve rows of these worlds a first test of 20,000 people gave the number of people at which `MDD_sim` is the row's true difference, and a new test of that size was drawn, 300 times each and 100 times for revenue with 90% treated. It found the difference in 75.3% to 87.0% of the tests in the ten rows with visits. In the two with revenue, the top 30% against nobody with 50% and with 90% treated, it did in 66.0% and 75.0%. The first is below the band of D032, 75% to 85% give or take two standard errors. A few large amounts carry most of the variance there, and the first test measures it badly: with half of the people treated the sizes ran from 46,307 to 382,307 people. `MDD_sim` and `--size` rest on the same arithmetic.
- Customers and copies (D033 and D051, [`0.6.0/rows.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/rows.json)): 2,000 files of 3,000 to 20,000 rows of each kind. Nothing was said in any of the 22,000 files whose rows were treated one by one, among them files with scores of few values, with several rows a customer, with pairs of which one is treated and with 5% or 95% treated. The command would have stopped on all 18,000 files with customers treated as a whole, and printed a note for all 2,000 files with 2% of second rows. In 1,000 tests of customers with four rows, 90% of them treated and no effect, some verdict of the shares or of V3 was wrong in 25.8% with a label for each row and in 11.9% with the customer as `--group`; three tables of 5% each give up to 15%. In the table of the shares alone it was 13.1% and 5.2%.
- The note on a column in which the treated share differs (D036, [`drift.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/drift.json)): 2,000 files of 3,000 to 20,000 rows of each kind. No column was named in the 6,000 files with one treated share, nor in 4,000 with 200 parts of about 20 rows, nor in 4,000 with 90 parts of about 100 rows. In the files in which a column set the share, by 20 points over four weeks or 40 points over 30 countries, that column alone was named in 8,000 of 8,000. This was the third check, with a rule of 99% of the files of each kind. The first, of a form with another variance, failed because a column was named in 1 of 6,000 files with one treated share (D034, [`rows.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/rows.json)). The second, of the form in use, named the column in 7,999 of 8,000 files and failed, as its rule asked for all (D035, [`columns.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/columns.json)).
- The line on a column of two values (D057, [`0.6.0/flags.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/flags.json)): 2,000 files in each of 14 judged cells. No column was named in the 12,000 files with one treated share, each with five columns of two values. In 16,000 of 16,000 files in which such a column set the share, by 20 points, that column alone was named, also where its second value was an empty cell. Where the rarer value has few rows the line can miss it: it came in 1,933 of 2,000 files of 3,000 to 20,000 rows in which that value had one row in 20, and in 1,714 of 2,000 files of 20,000 to 100,000 rows in which it had one in 200.
  - In files that hold visits and purchases the line comes often when the mail works: 500 files in each of 24 cells, in which a tenth of the people visit without the mail. With half of the people treated it came in none where the mail did nothing, in up to 1.4% where it raised visits by a quarter, in 68.4% to 98.4% where by a half, and in 99.8% to 100.0% where by three quarters. With one person in ten treated it came in at most 3.2%.
  - Tests without an effect in which 65 of 100 VIPs and 45 of 100 others were treated, 200 in each of four cells of 20,000 people. A reader who does not follow the line, and gives 0.5 in every row where the command stops, got a wrong verdict against nobody or everybody in 40.0% to 43.0% with purchases and in 18.5% to 19.5% with amounts. With the column as `--strata` it was 3.0% to 5.5%.
- Parts with treated shares of their own (D034 and D055, [`0.6.0/carriers/strata.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/carriers/strata.json)): 1,500 tests without an effect in each of seven cells: purchases and amounts in four weeks treated 20%, 40%, 60% and 80%, in 15 countries and in 60 days, and customers with four rows. With `--strata` some verdict of a table was wrong in up to 6.1% of the tests, within the bound of 8.3%, and in that of the shares against nobody and everybody in up to 5.0%. Without it, 300 tests a cell in the weeks and the countries, that table was wrong in 12.7% to 56.7%. With an effect the strata gave 99% as many right verdicts as the true probabilities.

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

The intervals of the shares are others since version 0.5.0, and their draws take longer (D050). 0.5.0 and this version ran one after the other on one machine, with 1,000,000 rows, two models, V3, five top shares and 2,000 replicates, in one process and with one thread (Intel Xeon at 2.30 GHz, numpy 2.6.0; [`timing/turns-0.6.0.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/turns-0.6.0.json)). They took 382 and 409 seconds, this version 1.07 times as long. With the predictions they took 392 and 488 seconds, 1.24 times as long. Each ran once, so a few seconds may be chance. Compare the seconds of one record with each other only.

On 7,045,770 rows of Criteo's test, with two models, V3, five top shares, `--strata` and `--replicates 200`, the command took 241 seconds and 2.61 GB at its peak, the reading of the file included ([`0.6.0/criteo-time.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/criteo-time.json)). The time depends on how many rows share a score, as each score is a step of a ranking. On as many made-up rows the same command took 426 seconds and 2.7 GB when every score was different ([`made-time.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/made-time.json)), and 197 seconds and 2.59 GB with scores of two decimals, about 1,290 different ones ([`made-time-2.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/0.6.0/made-time-2.json)). Up to 0.5.0 the time of the draws grew with the square of the number of rows, which shows from a few million rows on (D060).

After the first half-samples the command says on standard error how long the others take. The new draws come after them, and in the table they took from about a fifth of the time of the half-samples to more than that time. Other work on the machine makes both longer.

When you run several commands at once, set the environment variable `OPENBLAS_NUM_THREADS` to 1. By itself each run gives its matrix products to all processors, and the runs then wait for each other. On four processors a run with 60,000 rows took 5.0 to 5.7 seconds alone, and two at once took 52.4 to 61.2 seconds. With the variable set they took 5.4 to 6.0 and 5.8 to 5.9 seconds ([`timing/together.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/together.json)).

Seconds per half-sample at 1,000,000 rows and two models, in one process on an Intel Xeon at 2.80 GHz with the same software ([`timing/primary.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/primary.json)): 0.57 with all eight versions, and with one named 0.20 under V3 and V2*, 0.21 under V5 and V9, 0.08 under V4, 0.26 under V6, 0.15 under V10 and 0.27 under V11.

## Where the code comes from

The code is a copy of the study's in [`ranking/`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking), so a later change there is not carried over. The package was added after the study's test sets were read and enters none of its results. The second study, on EFIN, computes its statistics with version 0.2.0 ([Section 6](https://github.com/sHyanorn/uplift-checks/blob/main/efin/PREREGISTRATION.md) of its registration). numpy's random generator does not promise the same stream across its versions, so the critical values, the standard errors, and V4 and the causalml versions on tied scores can differ between numpy versions by Monte Carlo error.
