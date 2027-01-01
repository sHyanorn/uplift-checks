# uplift-compare

Says from one randomised test which of several uplift models ranks people better, how many people to treat at a given cost, and what a larger test would find. It is for teams that score customers for a coupon, an email or a call.

Install it with `pip install uplift-compare` and try an example:

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 mu0 --mu1 mu1 --primary V3 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1
```

The first command writes a synthetic test of 20,000 people in which A scores the true effect best. The second compares the three models and values treating the top 10% to 90%. Treating one person costs as much as 0.1 purchases earn. It ends with the answer (Linux, numpy 2.5.5):

```
...
Answer (gains per 1,000 people, treated or not, in units of y, less the cost of treating; 95% intervals)
Model: A ranks people better than B and C (V3).
Everybody: the test does not say whether treating everybody pays: -11 to 26.1, estimate 7.64.
Share: treat the top 50% by A. It earns 26.4 to 53.3 more than treating nobody, estimate 39.9, and 19.3 to 45.1 more than treating everybody, estimate 32.3.
The top 10%, 30%, 70% and 90% by A pay too, and no row says which share is best.
```

- `Model` compares the models by V3, the area between a model's Qini curve and that of ranking at random: 0 is random, and larger is better.
- `Everybody` and `Share` say whom it pays to treat and what that earns: the 95% interval, then the estimate. The intervals of a table hold for all its rows at once, so you can pick any row afterwards.
- Plan with the interval, as the estimate of the named share, the largest, is too high on average. In simulated tests of 20,000 people it was 7% to 32% above the true gain for visits, and 2.3 to 3.0 times it for revenue. In samples of one real test, with visits and three pairs of models, it was 32% to 51% above what the same shares gave on all 7,045,770 people ([check](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).
- A test that does not tell two things apart does not show that they are equal.

The tables above the answer hold its numbers and begin with

```
...
Models by V3: 95% intervals that hold for all 3 differences at once
pair   difference       low     high  separated
A - B     0.00268  0.000663  0.00467      a > b
A - C      0.0112   0.00798   0.0144      a > b
B - C     0.00852    0.0053   0.0117      a > b

Top shares, per 1,000 people, less 100 per 1,000 treated: 95% intervals that hold for all 31 differences at once
plan       share  vs nobody    low  high  separated  vs everybody    low  high  separated
everybody      1       7.64    -11  26.1         no
A            0.1       11.6   5.36  17.7      a > b          3.91  -13.7  21.4         no
A            0.3       27.1   16.6  37.5      a > b          19.4   3.94  34.8      a > b
A            0.5       39.9   26.4  53.3      a > b          32.3   19.3  45.1      a > b
...
```

`separated` is the verdict on a difference: `a > b` or `a < b` when its interval excludes 0, and otherwise `no`.

## Which share to treat

Treat the share that the answer names: of those that are `a > b` against nobody, the one with the largest estimate, or everybody if the rows show that this earns more ([every case](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#the-answer)).

Often no share is shown to pay. The answer then gives two ways on: a larger test, or the share with the largest estimate.

## With a revenue as the outcome

Check two things before you act on the table of the shares ([check](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)):

- **Does the answer begin with `Check first` because none of your largest customers was treated?** Then the test has no conclusion on a share or on everybody: run a larger one. The table was wrong in 61.1% of such simulated tests, and in 1.2% of those with two or more treated. The command cannot see one case, which has no conclusion either: earlier sales had large purchases and this test has hardly any.
- **Does the treatment change how much the amounts spread?** Compare the standard deviation of the logarithm of the amounts above 0 in the two groups. If they differ by 0.4 or more, confirm a verdict with a second test: with 1.5 and 0.5 the table was wrong in 13.3% of the tests, and in 3 milder kinds in 7.5% to 9.0%. The smallest difference among these was 1.3 against 0.9.

Apart from these cases the table is seldom wrong: in at most 7.2% of the simulated tests of each of 201 kinds without a true difference, with 660 to 100,000 people, 5% to 95% of them treated and purchases up to 3 times or amounts up to 2.2 times as high.

A small test often gives no answer. With a treatment that works and 20,000 people, the answer named a share in 22.6% of the tests with half of the people treated, and in none with 10% treated. If a model scores how much a person spends, take twice as many people: where the treatment earned twice its cost, that raised the tests with a right verdict from 30.1% to 78.3%.

## How large the next test must be

Add `--size 100000`. Each row then gets `MDD_sim at 100,000`, the difference that 80% of tests of 100,000 people with the same treated share find. Raise the size until this is the smallest difference worth acting on.

Take more people for a revenue: simulated tests planned for 80% found the difference in 66% and 75% of the cases, and in 75% to 87% with visits ([check](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).

If 80% or more are treated, the same number of people usually shows less than with half treated: add people to the smaller group.

## From two models to the file

This trains a T-learner and an S-learner on one half of a synthetic test, with two seeds each, and writes the other half with its scores to `scores.csv`. It needs `pip install scikit-learn`.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from uplift_compare.example import rct

x, w, y, _, _ = rct(40_000, seed=1)  # put your own here: features, treatment and outcome, one row per person
x, x_test, w, w_test, y, y_test = train_test_split(x, w, y, test_size=0.5, random_state=0)


def fit(x, y, seed):
    model = RandomForestClassifier(min_samples_leaf=100, random_state=seed, n_jobs=-1).fit(x, y)
    return lambda x: model.predict_proba(x)[:, 1]


columns = {"w": w_test, "y": y_test}
for seed in (0, 1):
    treated, control = fit(x[w == 1], y[w == 1], seed), fit(x[w == 0], y[w == 0], seed)
    columns[f"t{seed}"] = treated(x_test) - control(x_test)
    both = fit(np.c_[x, w], y, seed)
    columns[f"s{seed}"] = both(np.c_[x_test, w_test * 0 + 1]) - both(np.c_[x_test, w_test * 0])
pd.DataFrame(columns).to_csv("scores.csv", index=False)
```

Then:

```
uplift-compare scores.csv --treatment w --outcome y --model T=t0,t1 --model S=s0,s1 --primary V3 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1
```

Score people whom the models have not seen, as models look too good on their training data. Keep all rows of a customer in one half.

## Your file

A header row and one row per person:

| Option | Column |
|---|---|
| `--treatment` | 1 for everybody drawn for treatment, reached or not, and 0 for the control group |
| `--outcome` | 0 or 1, or [any number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#real-valued-outcomes), such as spend, in every row. Larger has to be better: for churn, give 1 to those who stayed. Both groups must be able to have it, so do not take the use of the coupon |
| `--model NAME=COL[,COL...]` | the model's scores, larger for those to treat first, in one column per training seed. A verdict needs the same sign in all of them. Score only people from whom the model did not learn |
| `--group` | the customer, when one has several rows. Leaving it out more than doubled the wrong verdicts in simulated tests |
| `--strata` | the week, campaign or country, set before anybody was treated, when each had a treated share of its own. Without it, a verdict on a share was wrong in up to 56.7% of such simulated tests |
| `--propensity` | the probability with which each person was drawn for treatment, if it is known and you give no `--strata` |
| `--mu0`, `--mu1` | optional: the outcome predicted without and with treatment by models fitted on other data, which can narrow the intervals of `--top` |

The command stops when rows with the same scores were treated alike, as those of one customer are, and when the treated share follows a score. It then names the columns in which the share differs. Chance alone does the second in about 1 of 200 sound files. Give `--propensity` whenever people were really drawn with a known probability, and only then: it also shows when rows are missing.

The answer also begins with `Check first` when some rows repeat others, and when the treated share differs by 10 points or more between the 3 to 100 values of a column, such as the week. A column of two values, such as VIP, is named in the last line instead, and puts no verdict in doubt. If the column was set before anybody was treated, name it as `--strata`. If it was filled in later, such as the number of orders or a visit, ignore the line: as `--strata` it can make the verdicts wrong.

`--primary` names the statistic, one of [eight versions](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#versions). Choose it before you see the results: if you pick one afterwards, you find more differences that are only chance. If none was named, read V3.

## Limits

- The intervals cover the sampling of the test rows and not retraining.
- In 93 kinds of simulated tests each table that compares models was wrong in at most 6.7%.
- When a few rows hold most of the outcome's total, the values describe those rows.
- The command does not see a treated share that differs by less than 10 points, or over weeks that the file lacks.
- At 1,000,000 rows, two models and five shares it takes about 7 minutes in one process. With `--replicates 200` the 7,045,770 rows of a real test take about 4 minutes and 2.6 GB of memory, and as many rows whose scores all differ about 7 minutes. Before you run several at once, set the environment variable `OPENBLAS_NUM_THREADS` to 1.

## More

- `--details` prints all numbers of every row, and `--json` the full result.
- [Is a model better than random?](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#better-than-random) Compare it with a constant column.
- [Fail a build when the new model is worse](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline): the command itself still exits with 0.
- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option, field, definition and check.
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md), [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) and the pre-registered [study](https://github.com/sHyanorn/uplift-checks/blob/main/README.md) of the statistics. This page describes version 0.6.0 (Python 3.11 or later).
