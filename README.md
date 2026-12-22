# Uplift checks

A pre-registered study of how uplift models are compared, on three public datasets with randomised test sets: Criteo Uplift v2.1, Lazada and Hillstrom. The registration, [`ranking/PREREGISTRATION.md`](ranking/PREREGISTRATION.md), fixes the questions, data, models, statistics and decision rules before any model is evaluated. "Section" below means a section of that file.

All three datasets have been read. On Criteo's 4,195,534 test rows, with `visit` as the outcome, 10 of the 36 pairs of nine tuned models are told apart ("mixed", the registered label for 10 to 26 of 36); on Lazada and Hillstrom none is. Each deep model, as implemented here, is "undecided" against the non-deep one with the smallest validation R-loss on Criteo (`visit`), Lazada and Hillstrom: neither a gain nor a loss is shown. Every model here is tuned by validation R-loss, not by Qini (Section 13). On Criteo, EFIN's published gain over a T-learner is "published gain contradicted" (published 0.0167 over a neural T-learner, ours 0.00284 over our LightGBM T-learner; Section 13): the two estimates differ by more than both test sets' sampling error allows, and the label does not say which is right. The [second registration](#second-registration-efin-with-its-authors-code) splits the gap.

A second registration, [`efin/PREREGISTRATION.md`](efin/PREREGISTRATION.md), committed before any of its fits, ran EFIN from its authors' released code. EFIN's gain over a neural T-learner, 0.0125 [0.00495, 0.0201], is "published gain reproduced" against 0.0202, published with that code, and 0.0167: the gain is shown and lies within both test sets' sampling error of each published figure (Section 7 of `efin/PREREGISTRATION.md`). Our EFIN at the authors' configuration ranks below theirs by 0.0390 [0.0314, 0.0466].

Write-up of both studies: the technical report [How Many Uplift Model Differences Can a Randomised Test Set Detect? A Pre-Registered Check on Criteo, Lazada and Hillstrom](ranking/report.pdf), not peer-reviewed.

To compare your own models the same way on a randomised test set, one score column per training seed: `pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"`, then `uplift-compare test.csv --treatment w --outcome y --model A=a0,a1 --model B=b0,b1` ([Compare your own models](#compare-your-own-models)).

## What it is

The study asks (Section 1):

- Q1. Given the same predictions, do different implementations and definitions of the Qini and uplift curves and of the rank-weighted average treatment effect (RATE) rank the models alike?
- Q2. Of the differences between nine tuned models, how many can paired intervals tell from zero, and do the deep models beat the best non-deep model?
- Q3. What is the smallest difference each test set detects, and how many differences reported in four papers (Appendix A) fall below it at their test sizes?

The repository holds the registration, the code, tests on synthetic data and, from the runs, trial records and aggregate results; never data, predictions or model files (Section 2).

## Results

Each dataset's test rows were read once: Lazada and Hillstrom on 2026-11-24, Criteo on 2026-12-03 (`ranking/records/reads.jsonl`). The table gives the main label of H1 to H5 on each unit with labels. [`ranking/RESULTS.md`](ranking/RESULTS.md) gives every label with its statistic and, where its rule uses one, its interval, among them H1b, H6 and H7, the pairs and contrasts behind each label, the detectable differences, and the statistics of U2 (Criteo, `conversion`), which have no labels (Section 8).

| | Criteo (U1, `visit`) | Lazada (U3) | Hillstrom (U4) |
|---|---|---|---|
| Test rows | 4,195,534 | 181,669 | 25,775 |
| R* | X | DR | DR |
| H1a, implementations of one estimand | "a separated pair reversed" | "no separated pair; 8 reversals of 36" | "no separated pair; 1 reversals of 36" |
| H2, pairs of 36 separated in the family of 72 (V6 and V11); median `MDD_sim` | 10, "mixed"; 0.000365 | 0, "mostly indistinguishable"; 0.00152 | 0, "mostly indistinguishable"; 0.00849 |
| H3, TARNet, DESCN and EFIN, as implemented here, against R* | "undecided", "undecided", "undecided" | "undecided", "undecided", "undecided" | "undecided", "undecided", "undecided" |
| H3, published gain over T | TARNet "published gain not tested at this size"; EFIN "published gain contradicted" | DESCN "published gain not tested at this size" | none |
| H4, published gaps below the detectable difference (from our nine models' pairs) | L1 Criteo 25 of 78 and L2 0 of 11: "half or fewer below"; L4 2 of 3: "most published gaps below the detectable difference" | L1 Lazada 78 of 78 and L3 6 of 7: "most published gaps below the detectable difference" | no group |
| H5, value against R* at three budgets (AIPW; marginal intervals, not adjusted) | T "lower" at each; the other 21 "not distinguishable" | 24 "not distinguishable" | 24 "not distinguishable" |

H1 answers Q1, H2 and H3 answer Q2 and H4 answers Q3; H5 values treating the top-scored rows under a budget, and H6 and H7, on Hillstrom, a three-arm choice under assumed costs (Section 8). R* is the non-deep model with the smallest validation R-loss; T, X and DR are our T-, X- and DR-learners; L1 to L4 are groups of published gaps (Section 7, Appendix A); the papers behind L1 to L3 tune their models by Qini, and every model here is tuned by validation R-loss (Section 13). Quoted words are the registered labels of Sections 7 and 8: "undecided" means neither a gain nor a loss is shown, and "no separated pair" allows no statement of agreement.

## Second registration: EFIN with its authors' code

[`efin/PREREGISTRATION.md`](efin/PREREGISTRATION.md) fits four models at seeds 0 to 4 on Criteo rows outside this study's test set: A, the authors' EFIN at the configuration their repository publishes; B, a neural T-learner; C, our EFIN at A's configuration; D, our LightGBM T-learner. B and D are each chosen from 40 configurations, and A, B and C stopped, by validation V2*, as the authors' code does. Its 1,780,707 test rows were read once, on 2026-12-08. Differences in V2* at seed 0, with simultaneous 95% intervals over the six pairs:

| Difference | What it measures | Value [L, U] | Label |
|---|---|---|---|
| A - B | EFIN's gain over a neural T-learner (P1) | 0.0125 [0.00495, 0.0201] | "gain shown" |
| A - C | the implementation of EFIN | 0.0390 [0.0314, 0.0466] | "gain shown" |
| D - B | the comparator | -0.0240 [-0.0339, -0.0141] | "loss shown" |
| C - D | our EFIN against our LightGBM T-learner | -0.00247 [-0.0126, 0.00760] | "undecided" |

P1, against 0.0202 (Liu et al. 2023, the result) and 0.0167 (Liu et al. 2024), is "published gain reproduced". The gap between 0.0167 and our 0.00284, 0.01386, is the sum of four pieces: 0.00418 of 0.0167 not reproduced; 0.0390 from the implementation of EFIN, the largest; -0.0240 from the comparator, negative since here the neural T-learner ranks above ours; and -0.00531 [-0.0143, 0.00368] from the rest of the protocol, (C - D) - 0.00284 (marginal interval). C - D is "undecided", as EFIN - T was in the first study (0.00284 [-0.00341, 0.00909]). Every output: [`efin/RESULTS.md`](efin/RESULTS.md); commands: [`efin/README.md`](efin/README.md).

## Method

- Units, the outcomes analysed (U1 to U4 in Section 2.2): Criteo with `visit` and with `conversion` (one search covers both), Lazada, and Hillstrom with both e-mails pooled against none (Section 2.2).
- Models: S, T, X, R and DR learners on LightGBM, an EconML causal forest, and TARNet, DESCN and EFIN written in torch from the papers' descriptions. Each is tuned by validation R-loss (Section 5.4), never by an uplift metric, on 20 configurations drawn from its grid with a fixed seed (all 9 for the forest), and the chosen one is fitted with seeds 0 to 4. R*, Q2's best non-deep model, has the smallest validation R-loss of the six (Section 6).
- Statistics: fourteen versions of the Qini, uplift and RATE statistics, V1 to V13 and V2* (a re-derivation of V2). Six call causalml or scikit-uplift; the other eight are written from the formulas that Section 5.2 cites and are the only ones with intervals. On 2026-12-05 the metric tests also passed with scikit-uplift 0.6.0, V2* = V2 to 1e-12 among them; its `qini_auc_score` and `uplift_auc_score` are unchanged from 0.5.1, the registered version that the study's environment keeps.
- Intervals: test rows with identical features form a group, and each of 2,000 half-sample replicates draws half of the groups and recomputes every statistic that gets an interval, with the models fixed. A difference is separated when its simultaneous 95% interval (max-|t| over the family of comparisons that Section 7 sets) excludes zero and seeds 0 to 4 agree on its sign. The minimum detectable difference is 2.80 standard errors (two-sided 5% level, 80% power; Section 5.5).

## How to rerun

This needs Linux on x86-64, Python 3.13, uv 0.11.32, a full clone (the read refuses a history without the registration commit) whose remote `origin` is a repository you can push to, with a `main` branch, 15 GiB of memory, as in the container of Section 11 (Criteo ran on 11.68 GiB with 3 GiB of swap, amendment 11, and with the thread settings of amendment 12), disk for the downloads and the environment, and up to 25 GB per dataset for the frozen models, above which `block` stops. Each stage first checks Python and the package versions of Section 12, and stops on any other version before it downloads data, fits a model or reads a test row. From `ranking/`:

```
uv sync --locked --group test
uv run --no-sync pytest -q
```

The steps of each dataset's run, how an interrupted read is rerun, how the registration is amended and the files the runs write are in [`ranking/RERUN.md`](ranking/RERUN.md). The test rows of the three datasets are not read again: `go` refuses a dataset whose results are committed.

## Compare your own models

[`compare/`](compare) holds `uplift-compare`, a package that runs this study's comparison on any randomised test set with a binary treatment and an outcome of 0 or 1 or a real-valued one such as a margin, given each row's probability of treatment when that probability differs between rows. For each of the eight versions the study computes itself (V2*, V3, V4, V5, V6, V9, V10 and V11), six of them for a real-valued outcome, it gives every pairwise difference between models with a 95% interval that holds for all pairs at once, and the smallest difference the test set detects with 80% power, at its own size and at planned sizes. causalml 0.18.0 gives each model's Qini, AUUC and RATE a separate half-sample interval (`return_ci=True`), and the R package grf's `rank_average_treatment_effect` gives a paired standard error for two rules; neither gives intervals over all pairs of several models or detectable differences.

```
pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"
uplift-compare your-test-set.csv --treatment w --outcome y --model A=a0,a1 --model B=b0,b1 --size 1000000
```

This installs main. [Releases](https://github.com/sHyanorn/uplift-checks/releases) from 0.3.0 on are on PyPI too.

The package was added on 2026-12-05, after the three test reads of the first study, and enters none of that study's results; the second study computes its registered statistics with version 0.2.0 ([`efin/PREREGISTRATION.md`](efin/PREREGISTRATION.md), Section 6). Its code is copied from `ranking/src/uplift_ranking`, which is unchanged, and a CI test requires the two to give equal values ([`compare/README.md`](compare/README.md), [`DECISIONS.md`](DECISIONS.md)).

## Limits

Section 13 lists the limits of the design. In addition:

- The test rows are sealed by convention only: in the code only `go` opens them, but nothing stops another program from reading the downloaded files. The stop checks of Section 2 use whole-file counts and means, test rows included, and the mean printed when a mean check fails is the whole-file value.
- On Criteo the causal forest is fitted on 1,000,000 of the 8,385,214 training rows and every other model on all of them (Section 6); each Criteo result that involves the forest holds for that fit.
- In the second registration, B is written from Liu et al. 2024's description of their T-learner, whose architecture and training are not published; Liu et al. 2024's EFIN, the source of 0.0167, has another configuration than A (39,950 parameters against 334,916); A is fitted on a CPU where the authors used 8 GPUs, without their 40-trial search; and the rows come from one split ([`efin/PREREGISTRATION.md`](efin/PREREGISTRATION.md), Section 13).
- No tolerance is set for floating-point differences between machines (Section 11), and HiGHS, the solver of the three-arm choice, uses its default thread count, so its solve times vary.

Licence of the code: MIT ([`LICENSE`](LICENSE)). The data keep their own terms (Section 2).
