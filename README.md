# uplift-checks

`uplift-compare` tells you from one randomised test which uplift model ranks your customers better, and which share of them it pays to treat. An uplift model scores how much a treatment, such as a coupon, an email or a call, changes what a person does. The tool is for teams that choose between such models.

The repository also holds the study that the tool grew out of. Even a large test leaves most pairs of models undecided: 4.2 million test rows from Criteo tell 10 of 36 pairs apart, and two smaller datasets none. One published gain, that of the deep model EFIN, appears with its authors' code and not with ours.

```
pip install uplift-compare
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model new=a0 --model old=b0 --top 0.3 --top 0.5 --cost 0.1
```

The second line writes a synthetic test of 20,000 people. The third compares two models on it and values treating the top 30% and 50% by each, when treating one person costs as much as 0.1 purchases earn. It ends with the answer:

```
...
Answer (gains per 1,000 people, treated or not, in units of y, less the cost of treating; 95% intervals)
Model: new ranks people better than old (V3).
Everybody: the test does not say whether treating everybody pays: -9.24 to 26.7, estimate 8.54.
Share: treat the top 50% by new. It earns 22.3 to 52.3 more than treating nobody, estimate 37.1, and 14.9 to 42.6 more than treating everybody, estimate 28.6.
The top 30% by new pays too, and no row says which share is best.
```

You get the model to use, the people to treat and what that earns. `V3` is the area between a model's Qini curve, the usual score of an uplift model, and that of a random order.

## Compare your own models

Give it a CSV file with one row per person: the treatment (0 or 1), the outcome (0 or 1, or an amount such as spend) and a column of scores for each model. [`compare/README.md`](compare/README.md) explains the output, which share to treat and how large the next test must be. It needs Python 3.11 or later.

The intervals of a table hold for all its rows at once, so you can compare several models and shares and then pick. causalml 0.18.0 gives each model an interval of its own, and grf's `rank_average_treatment_effect` compares two rules. Neither says how small a difference your test can find; `uplift-compare` does.

## Study: how many differences can a test find?

Few. We tuned nine models on three public datasets and compared every pair on a randomised test set. The rules were committed before any model was evaluated, and each test set was read once.

| | Criteo | Lazada | Hillstrom |
|---|---|---|---|
| Test rows | 4,195,534 | 181,669 | 25,775 |
| Pairs of models told apart, of 36 | 10 | 0 | 0 |
| Deep models shown to beat the best simpler model, of 3 | 0 | 0 | 0 |

- **The T-learner is the weakest model on Criteo.** It ranks worse than each of the other eight. The other two pairs put the causal forest below the deep models DESCN and EFIN.
- **No deep model is shown to beat the best simpler one.** By validation loss that is an X-learner on Criteo and a DR-learner on the other two datasets.
- **Many published differences are too small for their test.** On Lazada, a test of the published size would miss 84 of 85 differences from two papers more than one time in five.
- **The way the Qini is computed can change the winner.** On Criteo, three pairs that four versions of it tell apart come out in the opposite order under a fifth. Name the version before you look.

By source, 25 of 78 gaps reported in Table 4 of [Liu et al. (2024)](https://arxiv.org/abs/2406.00335) on Criteo, 0 of 11 in Table 3 of [Liu et al. (2023)](https://arxiv.org/abs/2306.00315), 2 of 3 in Table 2 of Singh (2026), 78 of 78 in Table 4 of Liu et al. (2024) on Lazada, and 6 of 7 in Table 2 of [Zhong et al. (2022)](https://arxiv.org/abs/2207.09920) are smaller than the difference that a test set of that size detects with 80% power. That difference comes from our nine models' pairs.

The models are S, T, X, R and DR learners on LightGBM, a causal forest, and the deep models TARNet, DESCN and EFIN, which we wrote from their papers. Two models are told apart when the 95% interval of their difference excludes zero and five training runs agree on the sign. The intervals hold for all pairs at once, under the Qini and the AUTOC.

Read more in the [technical report](ranking/report.pdf) (not peer-reviewed), [every result](ranking/RESULTS.md) and the [rules](ranking/PREREGISTRATION.md).

## What became of EFIN's published gain

It holds with the authors' code, and our own implementation missed most of it. EFIN is a deep uplift model, published as better than a T-learner on Criteo:

| EFIN against a T-learner | Gain in Qini [95% interval] |
|---|---|
| Published in [2023](https://arxiv.org/abs/2306.00315), with the authors' code | 0.0202 |
| Published in [2024](https://arxiv.org/abs/2406.00335) | 0.0167 |
| The authors' code in our test | 0.0125 [0.00495, 0.0201] |
| Our EFIN, written from the paper | 0.00284 [-0.00341, 0.00909] |

The gain with the authors' code is smaller than both published figures, by no more than sampling error explains. Under the rules set before each test it counts as "published gain reproduced", and the gain of our EFIN as "published gain contradicted". The second label means that our estimate and the published one differ by more than both test sets' sampling error allows. It does not say which is right.

The largest part of our shortfall is our implementation. Trained on the same rows with the same settings, our EFIN ranks 0.0390 below the authors'. Our T-learner is also weaker than a neural one, by 0.0240, which hid part of that loss. Before you call a published gain wrong, run the authors' code.

The test with the authors' code has its own rules and its own 1,780,707 test rows, read once: [results](efin/RESULTS.md), [commands](efin/README.md), [rules](efin/PREREGISTRATION.md).

## Rerun the study

You can repeat the data checks, the searches and the fits. The test sets are not read again: the code refuses a dataset whose results are committed. You need Linux on x86-64, Python 3.13, uv 0.11.32 and 15 GiB of memory. From `ranking/`:

```
uv sync --locked --group test
uv run --no-sync pytest -q
```

[`ranking/RERUN.md`](ranking/RERUN.md) has the other requirements and the steps for each dataset.

## Limits of the study

- We tuned every model by its R-loss on validation rows, where the papers tune by Qini. Tuned by Qini, the models may rank differently.
- TARNet and DESCN are tested only as we wrote them. EFIN shows how much that can matter.
- On Criteo the causal forest is trained on 1,000,000 of 8,385,214 rows, and every other model on all of them.
- The intervals cover the sampling of test rows and not retraining.

Section 13 of each set of rules lists the others. The code is under the [MIT licence](LICENSE), and the data keep their own terms.
