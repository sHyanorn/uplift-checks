# uplift-compare

Says from one randomised test which of several uplift models ranks people better, how many people to treat at a given cost, and what a larger test would find. It is for teams that score customers for a coupon, an email or a call. It reads a CSV file with the treatment, the outcome and each model's scores.

Install it with `pip install uplift-compare` and try it on an example:

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 mu0 --mu1 mu1 --primary V3 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1
```

The first command writes a synthetic test of 20,000 people in which A scores the true effect best. The second compares the three models and values treating the top 10% to 90%. Treating one person costs as much as 0.1 purchases earn. It ends with the answer (Linux, numpy 2.5.5):

```
...
Answer (gains per 1,000 people, treated or not, in units of y, less the cost of treating; 95% intervals)
Model: A ranks people better than B and C (V3).
Everybody: the test does not say whether treating everybody pays: -11.1 to 26.3, estimate 7.64.
Share: treat the top 50% by A. It earns 26.3 to 53.4 more than treating nobody, estimate 39.9, and 19.2 to 45.2 more than treating everybody, estimate 32.3.
The top 10%, 30%, 70% and 90% by A pay too, and no row says which share is best.
```

- `Model` compares the models by V3, the area between a model's Qini curve and that of ranking at random: 0 is no better than random, and larger is better.
- `Everybody` and `Share` say whom it pays to treat and what that earns: the 95% interval, then the estimate. The intervals of a table hold for all its rows at once, so you can pick a row after seeing all of them.
- Plan with the interval. The named share has the largest estimate, so that estimate is too high on average. In simulated tests of 20,000 people it was 7% to 38% above the true gain when the outcome was a visit, and 2.3 to 3.0 times the true gain when it was revenue ([check](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).
- When the test does not tell two things apart, it does not show that they are equal.

Every number in the answer stands in the tables above it, which begin with

```
...
Models by V3: 95% intervals that hold for all 3 differences at once
pair   difference       low     high  separated
A - B     0.00268  0.000663  0.00467      a > b
A - C      0.0112   0.00798   0.0144      a > b
B - C     0.00852    0.0053   0.0117      a > b

Top shares, per 1,000 people, less 100 per 1,000 treated: 95% intervals that hold for all 31 differences at once
plan       share  vs nobody    low  high  separated  vs everybody    low  high  separated
everybody      1       7.64  -11.1  26.3         no
A            0.1       11.6   5.33  17.7      a > b          3.91  -13.9  21.5         no
A            0.3       27.1   16.5  37.6      a > b          19.4   3.84  34.9      a > b
A            0.5       39.9   26.3  53.4      a > b          32.3   19.2  45.2      a > b
...
```

`separated` is the verdict on a difference: `a > b` or `a < b` when its interval excludes 0, and otherwise `no`.

## Which share to treat

Treat the share that the answer names: of those that are `a > b` against nobody, the one with the largest estimate. If the rows show that everybody earns more, it says to treat everybody ([every case](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#the-answer)).

If the answer begins with `Check first`, do that before you act on the lines below it.

Often no share is shown to pay. Then run a larger test, or take the share with the largest estimate. From 3,000 people on, the answer says what that came to in simulated tests of about your size and as undecided. With 3,000 people it earned 63% to 86% of the best plan's gain where the treatment worked. It lost up to 38% of the cost of treating everybody where the treatment did nothing, and up to 85% where it did harm. With 20,000 people it earned 77% to 91%, and lost up to 23% where the treatment did nothing.

## How large the next test must be

Add `--size 100000`. Each row then gets `MDD_sim at 100,000`, the difference that 80% of tests of 100,000 people with the same treated share find. Raise the size until this is no larger than the smallest difference worth acting on. The intervals shrink with the square root of the number of people, so to find half the difference you need four times the people. Do not plan for the one you measured: the largest of many estimates is too high on average.

Take more people if the outcome is a skewed amount, such as revenue. Of 12 rows in simulated tests planned for 80%, 11 were found in 75% to 88% of the cases, and one, on revenue, in 68% ([check](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).

If 80% or more are treated, few verdicts are possible: add people to the smaller group.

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

Then compare the two:

```
uplift-compare scores.csv --treatment w --outcome y --model T=t0,t1 --model S=s0,s1 --primary V3 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1
```

The scores must come from people the models have not seen, as a model also learns the chance in the outcomes it was trained on and so looks better on those people than it is. If a customer has several rows, keep all of them in one half.

## Your file

A header row and one row per person:

| Option | Column |
|---|---|
| `--treatment` | 0 or 1 in every row |
| `--outcome` | 0 or 1, or [any number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#real-valued-outcomes), such as spend, in every row |
| `--model NAME=COL[,COL...]` | the model's scores, larger for those to treat first, in one column per training seed. A verdict needs the same sign in all of them |
| `--group` | the customer, when one has several rows. Leaving it out more than doubled the wrong verdicts in simulated tests |
| `--strata` | the week, campaign or country, set before anybody was treated, when each had a treated share of its own. If both the week and the country had one, join them into one column. Without it, a verdict on a share was wrong in up to 56.3% of such simulated tests |
| `--propensity` | each person's probability of treatment, when neither of these gives it |
| `--mu0`, `--mu1` | optional: the outcome predicted without and with treatment by models fitted on other data, which can narrow the intervals of `--top` |

The command stops when rows with the same scores were treated alike, as those of one customer are, and when the treated share follows a score. Chance alone does the second in about 1 of 200 sound files: if you know the probability with which each person was treated, give it in a column as `--propensity`. It then stops when those probabilities do not fit the people who were treated, as they mostly do not when the treatment and the outcome are the wrong way round.

The answer begins with `Check first` when some rows repeat others, and when the treated share differs by 10 points or more between the values of a column, such as the week. In the second case it calls each verdict in doubt. If that column was set before anybody was treated, name it as `--strata`. If it was filled in later, such as the number of orders, ignore the line: as `--strata` it can make the verdicts wrong.

`--primary` names the statistic, one of [eight versions](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#versions). Choose it before you see the results: if you look at all eight and pick one, you find more differences that are only chance. If no version was named before the run, read V3.

## Limits

- The intervals cover the sampling of the test rows and not retraining.
- In 96 kinds of simulated tests, in 93 of which treating earned nothing on average, a table held a wrong verdict in at most 7.2% of the trials.
- When few treated people buy, the table of the shares can say that a large share earns more than everybody when it does not. Where treating a person earned just what it cost, that table was wrong in 49.5% of the simulated tests with fewer than 10 treated people who bought, and in at most 5.6% of those with 100 or more. Before you leave people out, count the treated ones among them who bought: with fewer than 3, give the verdict no weight.
- When the treatment changes how much the amounts spread but not their mean, verdicts on shares are wrong more often: in 6.7% to 23.8% of the trials.
- When a few rows hold most of the outcome's total, the values describe those rows. Look at the largest outcomes first.
- The command does not see a treated share that differs by less than 10 points, or over weeks that the file lacks. If you know of such a difference, name `--strata` or `--propensity`: without it, verdicts on shares can be wrong.
- At 1,000,000 rows and two models under V3 it takes about 7 minutes in one process. When you run several at once, set the environment variable `OPENBLAS_NUM_THREADS` to 1, or they slow each other down.

## More

- `--details` prints every row with all its numbers, and `--json` the full result.
- [Is a model better than random?](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#better-than-random) Compare it with a column of one constant value.
- [Fail a build when the new model is worse](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline): the command itself exits with 0 even when the new model is worse.
- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option and output field, the Python call, the definitions and the checks. The statistics are those of a pre-registered [study](https://github.com/sHyanorn/uplift-checks/blob/main/README.md).
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md) and [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md). This page describes version 0.5.0 (Python 3.11 or later).
