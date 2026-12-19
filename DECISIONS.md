# Decisions

Decisions about the code outside the registration. Changes to the registered study are amendments in [`ranking/AMENDMENTS.md`](ranking/AMENDMENTS.md). Format: ID, date, decision, rationale, alternatives. New decisions are appended at the end.

## D001 The comparison tool is a separate package that copies the study's evaluation code
- Date: 2026-12-05
- Decision: `compare/` holds the package `uplift-compare`. Its statistics code is copied from `ranking/src/uplift_ranking` at commit 2c8dcb0, and nothing under `ranking/` changes. A test in the study's CI job requires `compare()` to give exactly the values of `results.unit_outputs` on three synthetic cases: heavy ties, no ties with 20% of rows treated, and repeated feature rows.
- Rationale: All three datasets' test rows have been read, so any change under `ranking/` would be post hoc (registration Section 15). The study's environment runs on Linux x86-64 only, with Python 3.13 and torch, and builds causalml from source; a package that needs only numpy and pandas installs on Linux, macOS and Windows. Both sides of the equality test run the same operations under the same numpy, so any difference is a copying error. Each of four deliberate breaks of the copy made the test fail: groups numbered by sorted label instead of first row, another replicate key, pairs oriented b - a, and another key for V4's permutation.
- Alternatives: a module inside `uplift_ranking`, installable only where the study runs; moving `ranking/` onto a shared core, which changes registered code after the reads.

## D002 What the package computes
- Date: 2026-12-05
- Decision: For each model, the eight own versions of Section 5.2 (V2*, V3, V4, V5, V6, V9, V10 and V11) on its first score column. For each version and every pair of models: the difference, its half-sample standard error, the simultaneous 95% interval over that version's pairs (max-|t|), whether the pair is separated, MDD = 2.80 SE and MDD_sim = (c* + 0.84) SE, and both at planned test sizes `n'`, scaled by sqrt(G / n') (Section 5.5). With two or more score columns per model (one per training seed) the seed rule applies; with one it is not applied, and the interval alone decides. Without outcome predictions, V6 and V11 use IPW scores. With the `libraries` extra installed, the point values of V1, V2, V7, V8, V12 and V13 are added. Labels, Kendall's tau and budget values are left out.
- Rationale: A label applies thresholds that a registration fixes before the results, and a tool cannot fix them for its users. Kendall's tau is reported beside H1 of this study without a rule, and the budget values answer its H5. IPW scores need no outcome model, and the replicate code runs unchanged with mu0 = mu1 = 0. One family per version follows the families of H1 (Section 7).
- Alternatives: marginal intervals only: with M models there are M(M - 1)/2 pairs, and the chance that some pair is separated when none differs grows with their number; one family over all versions, whose intervals would be wider for every version.

## D003 Platforms and dependencies
- Date: 2026-12-05
- Decision: Python 3.11 or later; numpy 1.23.2 or later and pandas 1.5.0 or later, the first releases with Python 3.11 wheels, with which the tests pass on Python 3.11. The `libraries` extra pins causalml 0.18.0 and scikit-uplift 0.6.0. With more than one process, replicates run in forked worker processes on Linux and macOS; on Windows they run in one process. Replicate draws are not promised equal across numpy versions.
- Rationale: The versions of causalml and scikit-uplift define V1, V2, V7, V8, V12 and V13, so the extra pins them and every result records the versions in use. scikit-uplift 0.6.0 replaces the study's 0.5.1 after a check in a copy of the study's locked environment: with 0.6.0 the 106 tests of `ranking/tests/test_metrics.py` and `ranking/tests/test_libraries.py` pass, among them V2* = V2 to 1e-12 on 50 synthetic cases, and the source of `qini_auc_score` and `uplift_auc_score` is unchanged. causalml 0.18.0 has wheels only for Python 3.11 and 3.12 on Linux x86-64, Windows and arm64 macOS; elsewhere pip builds it from source. Windows has no fork, and spawned workers would each need their own copy of the ranked columns. numpy's `Generator` does not promise the same stream across versions, so c* and the standard errors can differ between numpy versions by Monte Carlo error; so can V4 and the four causalml versions on tied scores, whose tie order comes from a random permutation.
- Alternatives: version ranges in the extra, under which the library values could change without notice; spawned workers on Windows.

## D004 Versions
- Date: 2026-12-05
- Decision: Tag v0.1.0 marks commit 2c8dcb0, the study as read; v0.2.0 marks the merge that adds `compare/`. `uplift-compare` starts at 0.2.0; `uplift-ranking` stays at 0.1.0, as its code is unchanged. Neither package is on PyPI; both install from a tag of this repository.
- Rationale: A tag fixes the code and results the study reports. The release notes of both tags state that the registration (commit 9e8678d, SHA-256 e223e6ca8688b3caec522d1911c3f0d8b2a9e50c47cde675be0f27e89838b6b1) is unchanged at the tag; from v0.2.0 CI checks that SHA-256.
- Alternatives: publishing on PyPI, which is a separate decision; one version number for both packages, which would move `uplift-ranking` without a change to its code.

## D005 Simulation checks of the intervals
- Date: 2026-12-05, committed before the first run
- Decision: Two checks of `compare()` on synthetic randomised trials, judged against bands fixed here; a miss is reported and the bands stay. The script is `compare/simulation/check.py`.
  - Trials: s = 0, ..., 399, each `rct(4000, 10_000 + s)` from `uplift_compare.example`, half of the rows treated; every row its own group; the trial's true mu0 and mu1; `seed=s`. Each model has one score column, so the seed rule is not applied and separation rests on the interval alone.
  - (a) Family-wise error: four models whose scores are independent standard normal noise (`default_rng([10_000 + s, 1, j])` for model j = 0 to 3), so every pair's difference has expectation 0; 500 replicates. For V3 and for V6, the share of the 400 trials in which at least one of the 6 pairs is separated must lie in [0.022, 0.078], the 99% binomial band around 0.05 (0.05 ± 2.576 sqrt(0.05 × 0.95 / 400)). The other six versions are reported without a band.
  - (b) Standard errors: four models scoring mu1 - mu0 plus normal noise of SD 0.02, 0.05 and 0.10, and x0 plus noise of SD 0.10 (noise from `default_rng([10_000 + s, 2, j])`); 200 replicates. For each of the 6 pairs and 8 versions, the mean over trials of the half-sample standard error divided by the standard deviation (ddof 1) over trials of the point difference must lie in [0.85, 1.15].
- Rationale: (a) checks that the max-|t| intervals hold the family-wise error at 5% when no pair differs. (b) checks the half-sample standard error against the spread over independent test sets for every version; the registration justifies it for RATE (Yadlowsky et al., Lemma 4) and covers the other versions only by analogy (Section 13). The band of (b) is that of the study's own test, `test_half_sample_intervals_cover_at_the_nominal_rate`, which checks V6 only. (b) averages 400 standard errors, so 200 replicates each are enough, at 40% of the run time of 500.
- Alternatives: coverage of each pair's interval, which needs each pair's true difference; it is known only in (a), where it is 0.
- Result (2026-12-05, runs from 10:33Z to 11:42Z after the commit at 10:33:11Z; `compare/simulation/record.json`): (a) 5.25% of the trials under V3 and 5.25% under V6, both within the band; (b) all 48 ratios between 0.96 and 1.08, within the band. Each row of a trial is treated with probability 0.5, so "half of the rows treated" above holds in expectation. The 200-replicate runs took 13 minutes against 46 for the 500-replicate runs, 27% where 40% was estimated.

## D006 The EFIN reproduction is a second registered study that uses no row of the first study's test role
- Date: 2026-12-07, with the registration
- Decision: `efin/` holds a second registered study, [`efin/PREREGISTRATION.md`](efin/PREREGISTRATION.md), of EFIN on Criteo. Its rows are those whose role under the first registration's Section 2.1 is training or validation, deduplicated as the authors' `utils/io.py` deduplicates, permuted as their `utils/split.py` permutes and cut 70/10/20, where their code cuts 80/20 and selects and reports on the 20% part; rows of the test role enter only the file checks and the computation of roles.
- Rationale: The README states that the test rows are not read again, and the first study's labels stay as they were read. A 20% test share of these rows gives "published gain contradicted" at a true gain of 0.003 with probability about 96% against Liu et al. (2023), whose gain decides, and 54% against Liu et al. (2024), against 75% and 32% under an 8:1:1 split.
- Alternatives: the whole file split as the authors split it, whose 20% test part (2,464,769 rows) would hold about 740,000 rows of the first study's test role; an amendment of the first registration, which its Section 15 makes post hoc after the test reads.

## D007 The authors' EFIN runs unmodified outside the repository, in its own environment, inside our training loop
- Date: 2026-12-07, with the registration
- Decision: `models/architecture.py` of `dgliu/KDD23_EFIN` at `4c98210` is fetched into a cache outside the repository and executed after its SHA-256 is checked, under Python 3.8.20 and torch 1.13.1+cpu. The training loop is ours and follows their selection rule (validation Qini after each epoch, a stop after 6 epochs without a higher value). One process with 2,048 rows per step stands for their 256 rows per GPU on 8 GPUs.
- Rationale: The repository is GPL-3.0, whose Section 2 lets a licensee run copies that are not conveyed; this repository is MIT and holds none of its code. torch 1.13.1+cpu is the CPU build of their torch 1.13.1+cu117. Their `tune_efin.py` needs CUDA, NCCL and Optuna, runs on 8 GPUs in their README's command and runs their 40-trial search; the published configuration needs one fit per seed. `DistributedDataParallel` averages the processes' gradients of their batch means, so one process with all their rows takes the same step; a test checks this (registration Section 10).
- Alternatives: copying their file into this repository, which would convey GPL-3.0 code under MIT; torch 2.15.0, one environment for all models but further from their build (their module's outputs agree under both to 6.0e-8 on fixed weights); running `tune_efin.py` itself, which needs GPUs.

## D008 `efin/` imports the first study's packages unchanged
- Date: 2026-12-07, with the registration
- Decision: `efin/` imports `uplift_ranking` 0.1.0 for models C and D, the roles and the grids, and `uplift_compare` 0.2.0 for the statistics. Its trial records take the form of the first study's, and one CI job runs its tests.
- Rationale: C and D are the first study's models and the statistics those of `uplift-compare`, whose values equal the study's (D001). Importing them keeps `ranking/` and `compare/` unchanged, which the second registration's Section 10 checks (`git diff cfbdf13`); CI checks the first registration's SHA-256.
- Alternatives: changes under `ranking/`, post hoc for the first study; copies of the code in `efin/`, which could part from what the first study ran.

## D009 D006's split figures follow the registered row count, which amendment 1 changed
- Date: 2026-12-07, with amendment 1 of the second registration
- Decision: Amendment 1 ([`efin/AMENDMENTS.md`](efin/AMENDMENTS.md)) changed the rows the whole file keeps after deduplication from 12,323,845 to 12,720,047. The 2,464,769 rows and "about 740,000" in D006's alternatives were computed from the registered count; under the amendment the 20% test part of the authors' split holds 2,544,010 rows, and its overlap with the first study's test role was not recomputed. D006 stays as written.

## D010 D's final fits run a second time before the freeze
- Date: 2026-12-08, before the freeze and before the second fits
- Decision: D's five final fits run again at configuration 311 and seeds 0 to 4, on the trial records committed after B's search (b7b6c0b). The freeze takes the last record of each fit, as `final_fits` in `efin/src/uplift_efin/run.py` reads them, whatever its values. The first five records stay in `efin/records/fits.jsonl`, and the results report for each seed whether the two validation values and model file hashes are equal.
- Rationale: D's final fits ran after D's search and before B's, so their records hold the hash of `efin/records/trials.jsonl` with D's 40 trials only. The freeze requires the hash of the trial records it reads, which also hold B's 40 trials, and refused. Both versions of the records select configuration 311. D's seed-0 final fit gave its search trial's validation value to every printed digit (0.08790530661695094).
- Alternatives: a change to `run.py` so that the freeze compares only each model's own trial lines, which would loosen after the fits a check the code held before them; a freeze from the first five records, which the committed code refuses.

## D011 Each call of `compare()` keeps its own models
- Date: 2026-12-16
- Decision: `replicate_values` in `compare/src/uplift_compare/resample.py` passes the ranked models to each replicate directly, and to forked workers through the pool's initializer, in place of a module variable that every call set and cleared. Two calls in different threads, each on 1,000 rows with 100 replicates, gave one wrong standard error and one TypeError; they now give exactly the values of the same calls run one after the other, which a test checks.
- Rationale: A service that calls `compare()` from several threads needs each call to read only its own data. Workers are still forked, so they share the ranked columns without copying them and the time of the replicates is unchanged.
- Alternatives: a lock around the replicates, which would run concurrent calls one at a time; the same change under `ranking/`, which the first study's code keeps as it ran.

## D012 The `libraries` extra keeps scikit-learn below 1.10
- Date: 2026-12-17
- Decision: The `libraries` extra requires scikit-learn below 1.10. Remove the cap when a causalml release supports scikit-learn 1.10.
- Rationale: causalml 0.18.0 requires only scikit-learn 1.6.0 or later, and it fails on import with scikit-learn 1.10.0 (released 2026-12-09) because `LogisticRegressionCV` no longer accepts `penalty` ([uber/causalml#1107](https://github.com/uber/causalml/issues/1107)). No causalml release after 0.18.0 exists, so installing `uplift-compare[libraries]` failed on import.
- Alternatives: a newer causalml, which is not released.

## D013 Tag v0.2.1
- Date: 2026-12-17
- Decision: Tag v0.2.1 marks the commit that sets `uplift-compare` to 0.2.1. Over 0.2.0 it adds D011, under which concurrent `compare()` calls each keep their own models, and D012, which keeps scikit-learn below 1.10 in the `libraries` extra; a single call gives the values of 0.2.0. `uplift-ranking` stays at 0.1.0, and the second study's read used 0.2.0.

## D014 compare() tests that the treated share does not vary with a score, or weights rows by a given propensity
- Date: 2026-12-18
- Decision: `compare()` and the command take an optional `propensity` column, each row's probability of treatment, by which the eight own versions weight a treated row by ê / e and a control row by (1 - ê) / (1 - e), ê the treated share, the blocks of V2*'s perfect ranking as wide as their weight, and leave out the six library versions, which take no weights. Without it, `compare()` stops before the replicates when a Wald test with each resampling group as one unit, referred to Hotelling's F with the number of groups, finds the treated share unequal across the deciles of a model's score, a tie block in the decile of its middle row, at p below 0.005 divided by the number of models, and also stops when there are fewer groups than deciles.
- Rationale: The versions took every row's probability of treatment to be the treated share, so on 200,000 rows treated with probability 0.2 or 0.8 by stratum, with no difference in effect, V2*, V3, V4, V5 and V9 separated a model that scores the stratum from one that scores noise in one direction and V6 and V11 in the other; the test stops that trial with p = 0, and with the true propensity no version separates the two. In 1,680 simulated runs with 2 to 8 models on data in which every row had the same probability, 560 of them with 20 or 40 groups, the test stopped 10, or 0.60% (`compare/simulation/shares.py`, `compare/simulation/shares.json`). Without a propensity the weights are 1, and the study's values do not change.
- Alternatives: the propensity in V6 and V11 only, which leaves the other own versions wrong; a test that takes rows as independent, which stopped 84% of 300 trials of 4,000 customers with 5 rows each, treated by customer; a chi-square reference, which with 10 deciles never stops on 25 groups or fewer, since the statistic is at most the number of groups.

## D015 uplift-compare 0.3.0 on PyPI
- Date: 2026-12-19
- Decision: From 0.3.0 `uplift-compare` is on PyPI. A tag `vX.Y.Z` runs `.github/workflows/release.yml`, which builds the sdist and the wheel of `compare/` once, uploads them with Trusted Publishing in the environment `pypi`, and then creates the release page with the same files and the version's section of `compare/CHANGELOG.md` as notes. The version is 0.3.0, a new minor version, because `compare()` stops on inputs that 0.2.1 accepted (D014); `uplift-ranking` stays at 0.1.0 and installs from a tag.
- Rationale: `pip install uplift-compare` replaces a git URL with a subdirectory. Trusted Publishing stores no token, and an upload that fails leaves no release page.
- Alternatives: a PyPI token stored as a secret; creating the release page before the upload, as the earlier tags were made by hand, which leaves a page without a package when the upload fails.

## D016 compare() reports only a version named before the run
- Date: 2026-12-19, committed before the run of `compare/simulation/versions.py`
- Decision: `compare()` takes an optional `version`, and the command `--version`, one of the eight own versions; the output then holds only that version's values and family, without the six library versions. Without it the output is unchanged. `compare/simulation/versions.py` reruns the 400 trials of D005 (a) and records the share in which some pair is separated under at least one of the eight versions, next to the share under each.
- Rationale: Each version's simultaneous intervals hold the family-wise error of that version alone, so a team that reads all eight and acts on whichever separates its models picks the metric after seeing the results, at an error rate above 5%.
- Alternatives: one family over every version and pair, whose intervals would be wider for every version (D002); only one version in the output by default, which would change the output of every existing call.
- Result (2026-12-19, run from 14:02Z to 14:32Z after the commit at 14:02:33Z; `compare/simulation/versions.json`): some pair was separated under at least one of the eight versions in 42 of the 400 trials, 10.5%, against 3.0% (V5) to 7.5% (V11) under each version alone. The share under each version equals that of D005 (a) in `compare/simulation/record.json`.
