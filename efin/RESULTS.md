# Results of the EFIN test read on Criteo

Every registered output of the second registration's test read, from [`results/criteo.json`](results/criteo.json), with the selection and fit records in [`records/`](records). "Section" means a section of [`PREREGISTRATION.md`](PREREGISTRATION.md), and amendment 1 the entry in [`AMENDMENTS.md`](AMENDMENTS.md). Statistics are rounded here to three significant figures; counts, registered constants and published figures (`g`, `n_L`) are given as they are, and seconds and memory as recorded. Quoted words are the registered labels of Section 7. `criteo.json` also holds every value to full precision, the seed values of every pair in every version, the validation value of every epoch of every fit and the figures of every search trial.

The models (Section 4): A, EFIN from the authors' released code at the configuration their repository publishes; B, a neural T-learner, configuration 139 of its grid of 480, the best of the 40 searched; C, the first study's EFIN at A's configuration; D, the first study's LightGBM T-learner, configuration 311 of its grid of 360, the best of the 40 searched. Each is fitted at seeds 0 to 4. `M(X)` is model X's V2* on the test rows at seed 0.

| | Criteo |
|---|---|
| Rows of `P` kept after deduplication `n`; training; validation; test (`records/counts.json`) | 8,903,532; 6,232,472; 890,353; 1,780,707 |
| Treated test rows | 1,493,770 |
| Resampling groups `G` | 1,752,153 |
| Replicates; `seed` | 2,000; 5 |
| Read entry in `records/reads.jsonl` | 2026-12-08T11:32:13+00:00 |
| `commit`, which holds the read entry | `4350897e3b32e6a3e9185d410cef7f58e97dec39` |
| `command` | `python -m uplift_efin.run read go` |
| `second read` | false |

The dry run on the validation rows, [`results/dry-run.json`](results/dry-run.json), computed every output of Sections 6, 7 and 9 and enters no verdict; it was committed in `7f95856`, the commit that the read entry records, after the manifest of the frozen set (`675588a`). The read entry reruns no interrupted read and is not a second read (`rerun` and `second read` in `records/reads.jsonl`).

## P1. The published gain (Section 7)

`Δ = M(A) - M(B)` with its simultaneous 95% interval `[L, U]` over the family of the six differences of A, B, C and D (`c*` = 2.54), its half-sample standard error `SE` and the seed rule (all five seed values have the sign of the seed-0 value):

| Difference | Value [L, U] | `SE` | Seed values, seeds 0 to 4 | Seed rule | Label |
|---|---|---|---|---|---|
| A - B | 0.0125 [0.00495, 0.0201] | 0.00298 | 0.0125, 0.0234, 0.0177, 0.0148, 0.0190 | holds | "gain shown" |

Against each published gain `g`, with `n_L` the published test size of amendment 1, `SE_g = SE · sqrt(G / n_L)` and `z = (g - Δ) / sqrt(SE² + SE_g²)`:

| Source | `g` | `n_L` | `SE_g` | `z` | `c*` | Label |
|---|---|---|---|---|---|---|
| Liu et al. 2023, Table 3 | 0.0202 | 2,544,010 | 0.00247 | 1.98 | 2.54 | "published gain reproduced" |
| Liu et al. 2024, Table 4 | 0.0167 | 1,272,005 | 0.00350 | 0.908 | 2.54 | "published gain reproduced" |

The result of P1 is the label against Liu et al. 2023: "published gain reproduced". In the words of Section 8, the authors' released code at the configuration their repository publishes gives a gain over a neural T-learner consistent with 0.0202 on rows it did not use. Reported without a rule (Section 9): `0.0202 - Δ` = 0.00768 and `0.0167 - Δ` = 0.00418.

## P2. The decomposition (Section 7)

| Difference | What it measures | Value [L, U] | `SE` | Seed values, seeds 0 to 4 | Seed rule | Label |
|---|---|---|---|---|---|---|
| A - C | the implementation of EFIN | 0.0390 [0.0314, 0.0466] | 0.00299 | 0.0390, 0.0361, 0.0260, 0.0315, 0.0400 | holds | "gain shown" |
| D - B | the comparator | -0.0240 [-0.0339, -0.0141] | 0.00391 | -0.0240, -0.0152, -0.0197, -0.0229, -0.0198 | holds | "loss shown" |
| C - D | the first study's pair of models under this study's protocol | -0.00247 [-0.0126, 0.00760] | 0.00397 | -0.00247, 0.00253, 0.0114, 0.00618, -0.00114 | fails | "undecided" |

The three differences sum to A - B at seed 0 and at each seed. Section 8 reads the labels: A - C "gain shown", at this configuration the authors' architecture, loss and score rank rows better than the first study's EFIN, so the first study's EFIN understates the released model; D - B "loss shown", the neural T-learner ranks better than the LightGBM T-learner; C - D "undecided", neither EFIN nor the T-learner of the first study is shown to rank better when both are trained, selected and tested as here. The interval of C - D includes 0, and seeds 1 to 3 give positive values where seed 0 gives a negative one.

R2 (Section 1) splits the gap between 0.0167 and the first study's 0.00284 (EFIN minus our LightGBM T-learner on Criteo under V2*, [`../ranking/RESULTS.md`](../ranking/RESULTS.md)), 0.01386, into four pieces; their sum is that gap:

| Piece | What it measures | Value |
|---|---|---|
| `0.0167 - Δ` | what this study does not reproduce of 0.0167 | 0.00418 |
| A - C | the implementation of EFIN | 0.0390 [0.0314, 0.0466] |
| D - B | the comparator | -0.0240 [-0.0339, -0.0141] |
| `(C - D) - 0.00284` | the rest of the protocol (data, split and selection) | -0.00531 [-0.0143, 0.00368] |

The interval of `(C - D) - 0.00284` is marginal, from `SE` = `sqrt(SE_CD² + 0.00230²)` = 0.00459, with `SE_CD` that of C - D and 0.00230 the first study's standard error of EFIN minus T under V2*; it is reported without a rule (Section 9). The first study's published-gain label for EFIN on Criteo (H3), "published gain contradicted", stands as registered. With "published gain reproduced" against 0.0167, Section 8 reads that label as coming from what differs between the two studies. Of the pieces, the implementation of EFIN is the largest, and its difference is "gain shown"; the comparator piece is negative, so here the change from a neural to a LightGBM T-learner does not account for the smaller gain of the first study.

## Reported without a rule (Section 9)

Each model's `M` beside the published levels:

| Model | `M` | Published level |
|---|---|---|
| A | 0.110 | EFIN 0.1285 (Liu et al. 2023), 0.1220 (Liu et al. 2024) |
| B | 0.0974 | T-learner 0.1083 (Liu et al. 2023), 0.1053 (Liu et al. 2024) |
| C | 0.0709 | |
| D | 0.0734 | |

Validation V2* of the seed-0 fit at selection minus `M`, with a marginal 95% interval:

| Model | Validation V2* | `M` | Difference [L, U] | `SE` |
|---|---|---|---|---|
| A | 0.102 | 0.110 | -0.00794 [-0.0149, -0.00101] | 0.00354 |
| B | 0.0976 | 0.0974 | 0.000221 [-0.00756, 0.00800] | 0.00397 |
| C | 0.0634 | 0.0709 | -0.00748 [-0.0157, 0.000726] | 0.00419 |
| D | 0.0879 | 0.0734 | 0.0145 [0.00643, 0.0226] | 0.00413 |

Every pair in each of the eight versions that `compare()` computes itself, each version a family of six with its own `c*`. A pair is separated when its simultaneous interval excludes 0 and the seed rule holds; `MDD_sim` is `(c* + 0.84) SE` and the marginal MDD `2.80 SE`. The labels of Section 7 read V2* only.

| Version | `c*` | Difference | Value [L, U] | Seed rule | Separated | `MDD_sim` | Marginal MDD |
|---|---|---|---|---|---|---|---|
| V2* | 2.54 | A - B | 0.0125 [0.00495, 0.0201] | holds | yes | 0.0101 | 0.00835 |
| V2* | 2.54 | A - C | 0.0390 [0.0314, 0.0466] | holds | yes | 0.0101 | 0.00837 |
| V2* | 2.54 | A - D | 0.0365 [0.0267, 0.0463] | holds | yes | 0.0131 | 0.0108 |
| V2* | 2.54 | B - C | 0.0265 [0.0203, 0.0327] | holds | yes | 0.00822 | 0.00681 |
| V2* | 2.54 | D - B | -0.0240 [-0.0339, -0.0141] | holds | yes | 0.0132 | 0.0109 |
| V2* | 2.54 | C - D | -0.00247 [-0.0126, 0.00760] | fails | no | 0.0134 | 0.0111 |
| V3 | 2.59 | A - B | 0.000476 [0.000182, 0.000769] | holds | yes | 0.000389 | 0.000318 |
| V3 | 2.59 | A - C | 0.00148 [0.00118, 0.00178] | holds | yes | 0.000398 | 0.000325 |
| V3 | 2.59 | A - D | 0.00139 [0.00101, 0.00177] | holds | yes | 0.000503 | 0.000410 |
| V3 | 2.59 | B - C | 0.00101 [0.000763, 0.00125] | holds | yes | 0.000321 | 0.000262 |
| V3 | 2.59 | D - B | -0.000912 [-0.00129, -0.000529] | holds | yes | 0.000506 | 0.000414 |
| V3 | 2.59 | C - D | -0.0000939 [-0.000484, 0.000296] | fails | no | 0.000517 | 0.000422 |
| V4 | 2.59 | A - B | 0.000476 [0.000182, 0.000769] | holds | yes | 0.000389 | 0.000318 |
| V4 | 2.59 | A - C | 0.00148 [0.00118, 0.00178] | holds | yes | 0.000398 | 0.000325 |
| V4 | 2.59 | A - D | 0.00139 [0.00101, 0.00177] | holds | yes | 0.000503 | 0.000410 |
| V4 | 2.59 | B - C | 0.00101 [0.000763, 0.00125] | holds | yes | 0.000321 | 0.000262 |
| V4 | 2.59 | D - B | -0.000912 [-0.00129, -0.000529] | holds | yes | 0.000506 | 0.000414 |
| V4 | 2.59 | C - D | -0.0000939 [-0.000484, 0.000296] | fails | no | 0.000517 | 0.000422 |
| V5 | 2.60 | A - B | 0.0381 [0.0136, 0.0625] | holds | yes | 0.0323 | 0.0263 |
| V5 | 2.60 | A - C | 0.119 [0.0890, 0.148] | holds | yes | 0.0392 | 0.0319 |
| V5 | 2.60 | A - D | 0.111 [0.0799, 0.142] | holds | yes | 0.0412 | 0.0335 |
| V5 | 2.60 | B - C | 0.0805 [0.0582, 0.103] | holds | yes | 0.0295 | 0.0240 |
| V5 | 2.60 | D - B | -0.0730 [-0.103, -0.0431] | holds | yes | 0.0396 | 0.0322 |
| V5 | 2.60 | C - D | -0.00752 [-0.0391, 0.0241] | fails | no | 0.0418 | 0.0341 |
| V6 | 2.57 | A - B | -0.000386 [-0.000724, -0.0000470] | fails | no | 0.000450 | 0.000370 |
| V6 | 2.57 | A - C | -0.000666 [-0.000986, -0.000345] | fails | no | 0.000426 | 0.000350 |
| V6 | 2.57 | A - D | 0.000526 [0.0000763, 0.000977] | fails | no | 0.000598 | 0.000491 |
| V6 | 2.57 | B - C | -0.000280 [-0.000552, -0.00000722] | fails | no | 0.000362 | 0.000298 |
| V6 | 2.57 | D - B | -0.000912 [-0.00137, -0.000454] | fails | no | 0.000608 | 0.000500 |
| V6 | 2.57 | C - D | 0.00119 [0.000734, 0.00165] | fails | no | 0.000608 | 0.000500 |
| V9 | 2.58 | A - B | 0.000593 [0.000245, 0.000941] | holds | yes | 0.000462 | 0.000378 |
| V9 | 2.58 | A - C | 0.00185 [0.00150, 0.00220] | holds | yes | 0.000467 | 0.000382 |
| V9 | 2.58 | A - D | 0.00171 [0.00126, 0.00215] | holds | yes | 0.000594 | 0.000486 |
| V9 | 2.58 | B - C | 0.00126 [0.000973, 0.00154] | holds | yes | 0.000377 | 0.000308 |
| V9 | 2.58 | D - B | -0.00111 [-0.00156, -0.000661] | holds | yes | 0.000597 | 0.000488 |
| V9 | 2.58 | C - D | -0.000146 [-0.000604, 0.000312] | fails | no | 0.000607 | 0.000496 |
| V10 | 2.56 | A - B | -0.000121 [-0.000461, 0.000219] | fails | no | 0.000451 | 0.000372 |
| V10 | 2.56 | A - C | -0.000287 [-0.000609, 0.0000341] | fails | no | 0.000427 | 0.000352 |
| V10 | 2.56 | A - D | 0.000639 [0.000192, 0.00109] | holds | yes | 0.000594 | 0.000489 |
| V10 | 2.56 | B - C | -0.000167 [-0.000438, 0.000105] | fails | no | 0.000361 | 0.000297 |
| V10 | 2.56 | D - B | -0.000760 [-0.00122, -0.000305] | holds | yes | 0.000605 | 0.000498 |
| V10 | 2.56 | C - D | 0.000927 [0.000473, 0.00138] | fails | no | 0.000603 | 0.000497 |
| V11 | 2.52 | A - B | -0.00184 [-0.00287, -0.000797] | fails | no | 0.00138 | 0.00115 |
| V11 | 2.52 | A - C | -0.00133 [-0.00249, -0.000176] | fails | no | 0.00154 | 0.00128 |
| V11 | 2.52 | A - D | 0.00143 [0.0000129, 0.00285] | fails | no | 0.00189 | 0.00157 |
| V11 | 2.52 | B - C | 0.000502 [-0.000456, 0.00146] | holds | no | 0.00128 | 0.00106 |
| V11 | 2.52 | D - B | -0.00327 [-0.00463, -0.00191] | fails | no | 0.00181 | 0.00151 |
| V11 | 2.52 | C - D | 0.00276 [0.00128, 0.00425] | fails | no | 0.00198 | 0.00165 |

Each model's value at seed 0 in every version; V1, V2, V7, V8, V12 and V13 call causalml or scikit-uplift and have no intervals. No outcome models are fitted, so V6 and V11 use IPW scores (Section 6).

| Version | A | B | C | D |
|---|---|---|---|---|
| V2* | 0.110 | 0.0974 | 0.0709 | 0.0734 |
| V3 | 0.00417 | 0.00370 | 0.00269 | 0.00279 |
| V4 | 0.00417 | 0.00370 | 0.00269 | 0.00279 |
| V5 | 0.334 | 0.296 | 0.215 | 0.223 |
| V6 | 0.00582 | 0.00620 | 0.00648 | 0.00529 |
| V9 | 0.00492 | 0.00433 | 0.00307 | 0.00322 |
| V10 | 0.00541 | 0.00553 | 0.00570 | 0.00477 |
| V11 | 0.0372 | 0.0391 | 0.0386 | 0.0358 |
| V1 | 0.334 | 0.296 | 0.215 | 0.223 |
| V2 | 0.110 | 0.0974 | 0.0709 | 0.0734 |
| V7 | 0.831 | 0.791 | 0.706 | 0.716 |
| V8 | 0.0434 | 0.0381 | 0.0271 | 0.0284 |
| V12 | 0.147 | 0.143 | 0.125 | 0.231 |
| V13 | 0.00985 | 0.00866 | 0.00615 | 0.00644 |

The 20 final fits of the frozen set, each with 4 threads: validation V2* at the restored epoch (A, B, C) or of the fitted model (D); epochs run and the epoch restored, or for D the trees of its control and treated models (`mu0`, `mu1`); seconds; peak memory.

| Model | Seed | Validation V2* | Stopping | Seconds | Peak GiB |
|---|---|---|---|---|---|
| A | 0 | 0.102 | 10 epochs, epoch 4 restored | 8273.6 | 1.42 |
| A | 1 | 0.110 | 15 epochs, epoch 9 restored | 14087.7 | 1.23 |
| A | 2 | 0.105 | 19 epochs, epoch 13 restored | 14165.1 | 1.23 |
| A | 3 | 0.114 | 18 epochs, epoch 12 restored | 12367.4 | 1.23 |
| A | 4 | 0.110 | 13 epochs, epoch 7 restored | 9512.1 | 1.23 |
| B | 0 | 0.0976 | 15 epochs, epoch 9 restored | 105.9 | 1.49 |
| B | 1 | 0.0912 | 20 epochs, epoch 15 restored | 116.9 | 1.49 |
| B | 2 | 0.0860 | 12 epochs, epoch 6 restored | 66.3 | 1.49 |
| B | 3 | 0.0952 | 13 epochs, epoch 7 restored | 71.6 | 1.49 |
| B | 4 | 0.0904 | 11 epochs, epoch 5 restored | 61.1 | 1.49 |
| C | 0 | 0.0634 | 13 epochs, epoch 7 restored | 5186.5 | 1.49 |
| C | 1 | 0.0790 | 9 epochs, epoch 3 restored | 3728.3 | 1.49 |
| C | 2 | 0.0867 | 10 epochs, epoch 4 restored | 4012.7 | 1.49 |
| C | 3 | 0.0759 | 8 epochs, epoch 2 restored | 3044.7 | 1.49 |
| C | 4 | 0.0719 | 7 epochs, epoch 1 restored | 2462.3 | 1.49 |
| D | 0 | 0.0879 | 107 and 139 trees | 67.8 | 1.82 |
| D | 1 | 0.0812 | 98 and 161 trees | 65.5 | 1.82 |
| D | 2 | 0.0819 | 100 and 159 trees | 64.2 | 1.82 |
| D | 3 | 0.0798 | 100 and 150 trees | 61.7 | 1.83 |
| D | 4 | 0.0742 | 100 and 149 trees | 63.4 | 1.84 |

The searches: B's 40 trials ran 7 to 20 epochs and 57.7 to 673.7 seconds each, 8224.8 seconds in all; D's 40 trials ran 58.5 to 381.4 seconds each, 6628.2 seconds in all. A trial's peak memory is that of its search process up to the trial's end: at most 1.65 GiB for B and 1.87 GiB for D. The read peaked at 6.17 GiB.

## Selection and the seed-0 repeats of the search (Section 5)

The selection read the committed trial records: for B configuration 139, with validation V2* 0.0976102610569827, and for D configuration 311, with 0.08790530661695094, the highest of each model's 40 trials. The seed-0 final fits of B and D gave the validation V2* of their search trials to every printed digit, so no difference from the record is reported. D's five final fits ran twice before the freeze ([D010](../DECISIONS.md)); at each seed the two records have equal validation V2* and equal model file hashes, and the freeze took the second.
