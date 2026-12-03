# Results of the Criteo, Lazada and Hillstrom test reads

Every label of the three test reads, with its statistic and, where its rule uses one, its interval (Section 15), from [`results/criteo.json`](results/criteo.json), [`results/lazada.json`](results/lazada.json) and [`results/hillstrom.json`](results/hillstrom.json). U2 (Criteo, `conversion`) receives the statistics of H1 to H5 without labels (Section 8); they are in the last section. "Section" means a section of [`PREREGISTRATION.md`](PREREGISTRATION.md). Statistics are rounded here to three significant figures; counts, registered constants and published figures (`g`, `c`, `k`, `n_L`) are given as they are. The JSON files also hold every version's value per model, Kendall's τ_b between versions, the tie shares, the reversed pairs of H1b, the five seed values of each difference, the intervals of H1 (36 per own version) and H2 (72 per unit), the package versions and the resource figures. On every unit each model's five fits gave distinct predictions (`distinct predictions over seeds`, Section 5.5). On Criteo the causal forest is fitted on 1,000,000 of the 8,385,214 training rows (Section 6), and every statement below about it on U1 and U2 holds for that fit.

Each dataset's test rows are read once (an interrupted read aside, see [`RERUN.md`](RERUN.md)), after its models are frozen and a dry run on validation rows has computed every output; the dry run, in `results/DATASET-dry-run.json`, computes the labels (the outcomes of the decision rules of Sections 7 and 8), which enter no verdict (Section 4). The read writes `results/DATASET.json`: every label of Sections 7 and 8 with the statistics behind it, including the intervals and seed values that its rule reads, the package versions, the resource figures, `commit` (the commit that holds the read entry), `command` (the stage that computed the labels at that commit; Section 15) and `second read` (Section 10).

| | Criteo | Lazada | Hillstrom |
|---|---|---|---|
| Unit | U1, U2 | U3 | U4 |
| Test rows | 4,195,534 | 181,669 | 25,775 |
| Resampling groups `G` | 3,558,212 | 179,232 | 22,405 |
| R* | X on U1, R on U2 | DR | DR |
| Read entry in `records/reads.jsonl` | 2026-12-03T01:28:27+00:00 | 2026-11-24T06:48:16+00:00 | 2026-11-24T07:13:07+00:00 |
| `commit`, which holds the read entry | `92d5da170cdde0ace8c024a95114e102b4aa5329` | `c997e780a7deda31f9290ff437529efc36d32310` | `aa51c01ca3084256d8f7df677aebb2d11930e73f` |
| `command` | `python -m uplift_ranking.run read criteo go` | `python -m uplift_ranking.run read lazada go` | `python -m uplift_ranking.run read hillstrom go` |
| `second read` | false | false | false |

Before the Lazada and Hillstrom read entries, each dataset's final block was rerun: its manifest and dry run were rewritten in `e4f9e5e` (Lazada, after amendment 10) and `cb8a9d3` (Hillstrom), the commits that the read entries record. In both manifests only `records commit` changed (Lazada `944628b` to `4fc6589`, Hillstrom `afca85f` to `78ffd3f`), so no frozen file's hash changed; the Lazada dry run changed only in the null of amendment 10 and its two peak-memory figures, the Hillstrom dry run only in its 18 solve times and one peak-memory figure. Criteo's manifest and dry run were committed once, in `7c2114e`, the commit that its read entry records; in that manifest every seed-0 final fit except the causal forest's (500 trees against 200 in the search) has the validation R-loss of its search record, every fingerprint of `m̂` and `e` matches, and no trial has disagreeing records (Section 11). No read entry reruns an interrupted read or is a second read (`rerun` and `second read` in `records/reads.jsonl`).

## H1. Implementations and definitions (Section 7)

Pairs separated (simultaneous interval excluding 0 and the seed rule holding) in the family of 36 of each own version that H1 uses, with the family's critical value `c*`:

| Version | Criteo `c*` | Criteo separated | Lazada `c*` | Lazada separated | Hillstrom `c*` | Hillstrom separated |
|---|---|---|---|---|---|---|
| V2* | 3.08 | 8 | 3.01 | 0 | 3.08 | 0 |
| V3 | 3.08 | 8 | 3.01 | 0 | 3.09 | 0 |
| V4 | 3.08 | 8 | 3.02 | 0 | 3.09 | 0 |
| V6 | 3.04 | 7 | 3.02 | 0 | 3.07 | 0 |
| V9 | 3.08 | 7 | 3.02 | 0 | 3.07 | 0 |
| V10 | 3.05 | 4 | 3.03 | 0 | 3.09 | 0 |
| V11 | 2.98 | 9 | 3.01 | 0 | 3.08 | 0 |

| Label | Criteo | Lazada | Hillstrom |
|---|---|---|---|
| H1a | "a separated pair reversed" | "no separated pair; 8 reversals of 36" | "no separated pair; 1 reversals of 36" |
| H1b, V6 and V11 | "agree on every separated pair" | "no separated pair; 20 reversals of 36" | "no separated pair; 8 reversals of 36" |
| H1b, V11 and V12 | "a separated pair reversed" | "no separated pair; 13 reversals of 36" | "no separated pair; 18 reversals of 36" |
| H1b, V6 and V12 | "a separated pair reversed" | "no separated pair; 27 reversals of 36" | "no separated pair; 20 reversals of 36" |

Pairs reversed between two H1a versions: on Criteo S and causal forest; S and TARNet; S and EFIN; X and R; X and causal forest; X and TARNet; X and EFIN; R and DR; R and EFIN; DR and causal forest; DR and EFIN; DESCN and EFIN; on Lazada S and R; X and DR; X and causal forest; X and DESCN; X and EFIN; DR and causal forest; DR and EFIN; DESCN and EFIN; on Hillstrom S and DR. On Lazada and Hillstrom, Section 7 draws no statement of agreement from "no separated pair" under H1a, and under H1b no change in the preferred model is shown.

Pairs separated on Criteo in each own version's family of 36 (`A > B` and `A < B`: `M(A) - M(B)` separated above and below 0):

| Version | Separated pairs |
|---|---|
| V2* | T < X, T < DR, T < DESCN, X > causal forest, R > causal forest, DR > causal forest, causal forest < DESCN, DESCN > EFIN |
| V3 | T < X, T < DR, T < DESCN, X > causal forest, R > causal forest, DR > causal forest, causal forest < DESCN, DESCN > EFIN |
| V4 | T < X, T < DR, T < DESCN, X > causal forest, R > causal forest, DR > causal forest, causal forest < DESCN, DESCN > EFIN |
| V6 | S > T, T < X, T < R, T < DR, T < causal forest, T < DESCN, T < EFIN |
| V9 | T < X, T < DR, T < DESCN, X > causal forest, DR > causal forest, causal forest < DESCN, DESCN > EFIN |
| V10 | T < DR, T < DESCN, R < DESCN, causal forest < DESCN |
| V11 | S > T, T < X, T < R, T < DR, T < TARNet, T < DESCN, T < EFIN, causal forest < DESCN, causal forest < EFIN |

The pairs that rule 3 names on Criteo, each separated under the first version and reversed by the point value of the second: H1a, X and causal forest, DR and causal forest, DESCN and EFIN, each under V2*, V3, V4 and V9 and reversed by V6; H1b of V11 and V12, T and R, causal forest and DESCN, under V11 and reversed by V12; H1b of V6 and V12, T and R, under V6 and reversed by V12. H1b of V6 and V11 is "agree on every separated pair". Applied to the versions named here, Section 7's consequences read as follows. Under H1a, V6 changes a resolved ordering of the same quantity, and rankings computed with it are not comparable with the others on U1. Under H1b, the choice between V12 and V11 and between V12 and V6 changes which model is preferred where the difference is resolved; between V6 and V11 no such change is shown.

## H2. How many differences can be told apart (Section 7)

Family of 72: the 36 pairs under V6 and under V11. A pair counts if it is separated in this family under at least one of them.

| | Criteo | Lazada | Hillstrom |
|---|---|---|---|
| `c*` of the family of 72 | 3.16 | 3.17 | 3.26 |
| N, of 36 pairs | 10 | 0 | 0 |
| Label | "mixed" | "mostly indistinguishable" | "mostly indistinguishable" |
| Separated under V6 alone; under V11 alone | 7; 9 | 0; 0 | 0; 0 |
| Of N: among the 10 meta-learner pairs; among the 18 deep against non-deep pairs | 4; 5 | 0; 0 | 0; 0 |
| Marginal (unadjusted) N; meta-learner pairs; deep against non-deep pairs | 18; 4; 8 | 0; 0; 0 | 5; 0; 3 |
| Median `MDD_sim`: over the 72; over V6's 36; over V11's 36 | 0.000365; 0.000226; 0.000700 | 0.00152; 0.00130; 0.00524 | 0.00849; 0.00468; 0.0175 |
| Median marginal MDD over the 36 pairs: V6; V11 | 0.000158; 0.000489 | 0.000906; 0.00366 | 0.00320; 0.0120 |

Both readings of the median `MDD_sim` are reported (amendment 7).

The 10 pairs separated on Criteo in the family of 72, with the metrics under which each is separated: S > T (V6 and V11); T < X (V6 and V11); T < R (V6 and V11); T < DR (V6 and V11); T < causal forest (V6); T < DESCN (V6 and V11); T < EFIN (V6 and V11); T < TARNet (V11); causal forest < DESCN (V11); causal forest < EFIN (V11). N = 10 is one above the limit of 9 for "mostly indistinguishable" (Section 7). V6, the version that H1a names, is one of the two H2 metrics. None of the 7 pairs separated under V6 in the family of 72 is among the 12 pairs reversed between two H1a versions, and one of the 10 H2 pairs, T < causal forest, is separated under V6 alone. Two H2 pairs, T < R and causal forest < DESCN, are the pairs that H1b names for V12.

## H3. Deep models against the best tuned non-deep learner (Section 7)

"Family per unit: these 12 differences": `M(D) - M(R*)` under V2*, V6 and V11, and `M(D) - M(T)` under V2*, for D in TARNet, DESCN and EFIN, with T our LightGBM T-learner. `[L, U]` is the simultaneous 95% interval over the family (Section 5.5); `c*` is 2.72 on Criteo, 2.62 on Lazada and 2.61 on Hillstrom. `MDD_sim` is `(c* + 0.84) SE` and the marginal MDD `2.80 SE`. A contrast is "gain shown" if `L > 0` and the seed rule holds, "loss shown" if `U < 0` and the seed rule holds, and otherwise "undecided".

| Criteo: contrast | Version | Value [L, U] | `MDD_sim` | Marginal MDD | Label |
|---|---|---|---|---|---|
| TARNet - X | V2* | -0.00614 [-0.0109, -0.00143] | 0.00617 | 0.00485 | "undecided" |
| DESCN - X | V2* | 0.00555 [-0.000286, 0.0114] | 0.00763 | 0.00600 | "undecided" |
| EFIN - X | V2* | -0.00404 [-0.00831, 0.000227] | 0.00559 | 0.00439 | "undecided" |
| TARNet - X | V6 | 0.00000137 [-0.000153, 0.000156] | 0.000202 | 0.000159 | "undecided" |
| DESCN - X | V6 | 0.0000715 [-0.000125, 0.000268] | 0.000257 | 0.000202 | "undecided" |
| EFIN - X | V6 | 0.0000961 [-0.0000378, 0.000230] | 0.000175 | 0.000138 | "undecided" |
| TARNet - X | V11 | 0.0000127 [-0.000441, 0.000467] | 0.000594 | 0.000467 | "undecided" |
| DESCN - X | V11 | 0.000387 [-0.000134, 0.000908] | 0.000682 | 0.000536 | "undecided" |
| EFIN - X | V11 | 0.0000862 [-0.000323, 0.000495] | 0.000535 | 0.000421 | "undecided" |
| TARNet - T | V2* | 0.000738 [-0.00579, 0.00726] | 0.00854 | 0.00671 | "undecided" |
| DESCN - T | V2* | 0.0124 [0.00558, 0.0193] | 0.00896 | 0.00704 | "gain shown" |
| EFIN - T | V2* | 0.00284 [-0.00341, 0.00909] | 0.00818 | 0.00643 | "undecided" |

| Lazada: contrast | Version | Value [L, U] | `MDD_sim` | Marginal MDD | Label |
|---|---|---|---|---|---|
| TARNet - DR | V2* | 0.00557 [-0.0107, 0.0219] | 0.0215 | 0.0174 | "undecided" |
| DESCN - DR | V2* | 0.00330 [-0.0139, 0.0205] | 0.0227 | 0.0184 | "undecided" |
| EFIN - DR | V2* | 0.000442 [-0.0156, 0.0164] | 0.0211 | 0.0171 | "undecided" |
| TARNet - DR | V6 | 0.000194 [-0.000354, 0.000742] | 0.000724 | 0.000585 | "undecided" |
| DESCN - DR | V6 | 0.0000997 [-0.000482, 0.000681] | 0.000768 | 0.000621 | "undecided" |
| EFIN - DR | V6 | 0.000125 [-0.000410, 0.000661] | 0.000706 | 0.000571 | "undecided" |
| TARNet - DR | V11 | -0.000376 [-0.00241, 0.00166] | 0.00269 | 0.00218 | "undecided" |
| DESCN - DR | V11 | -0.000275 [-0.00249, 0.00195] | 0.00293 | 0.00237 | "undecided" |
| EFIN - DR | V11 | -0.000342 [-0.00232, 0.00163] | 0.00261 | 0.00211 | "undecided" |
| TARNet - T | V2* | 0.0130 [-0.00731, 0.0334] | 0.0269 | 0.0217 | "undecided" |
| DESCN - T | V2* | 0.0108 [-0.00868, 0.0302] | 0.0257 | 0.0208 | "undecided" |
| EFIN - T | V2* | 0.00792 [-0.0127, 0.0285] | 0.0272 | 0.0220 | "undecided" |

| Hillstrom: contrast | Version | Value [L, U] | `MDD_sim` | Marginal MDD | Label |
|---|---|---|---|---|---|
| TARNet - DR | V2* | 0.0145 [-0.0127, 0.0418] | 0.0361 | 0.0293 | "undecided" |
| DESCN - DR | V2* | -0.00117 [-0.0296, 0.0273] | 0.0376 | 0.0305 | "undecided" |
| EFIN - DR | V2* | 0.0208 [-0.00736, 0.0489] | 0.0372 | 0.0302 | "undecided" |
| TARNet - DR | V6 | 0.00162 [-0.00170, 0.00494] | 0.00439 | 0.00356 | "undecided" |
| DESCN - DR | V6 | -0.000249 [-0.00372, 0.00322] | 0.00458 | 0.00372 | "undecided" |
| EFIN - DR | V6 | 0.00242 [-0.000997, 0.00585] | 0.00452 | 0.00367 | "undecided" |
| TARNet - DR | V11 | 0.00219 [-0.00948, 0.0139] | 0.0154 | 0.0125 | "undecided" |
| DESCN - DR | V11 | -0.00402 [-0.0164, 0.00839] | 0.0164 | 0.0133 | "undecided" |
| EFIN - DR | V11 | -0.000846 [-0.0131, 0.0115] | 0.0163 | 0.0132 | "undecided" |
| TARNet - T | V2* | 0.0212 [-0.00380, 0.0462] | 0.0330 | 0.0268 | "undecided" |
| DESCN - T | V2* | 0.00547 [-0.0226, 0.0335] | 0.0370 | 0.0301 | "undecided" |
| EFIN - T | V2* | 0.0274 [0.000913, 0.0539] | 0.0350 | 0.0284 | "gain shown" |

"The result for D on a unit is the V2* label" of `M(D) - M(R*)`: on Criteo TARNet "undecided", DESCN "undecided", EFIN "undecided"; on Lazada TARNet "undecided", DESCN "undecided", EFIN "undecided"; on Hillstrom TARNet "undecided", DESCN "undecided", EFIN "undecided". No result has "metric-dependent" added. On Criteo the interval of TARNet - X under V2* lies below 0, but the seed values of seeds 1 to 4 are positive where seed 0's is negative (-0.00614, 0.00196, 0.00690, 0.00526, 0.00204), so the seed rule does not hold and the label is "undecided". The three contrasts with T belong to the family and so enter `c*`; their labels apply rules 1 to 3 to `M(D) - M(T)`, and the registration reads those labels only in the published-gain rule, where a published gain `g` exists: TARNet and EFIN on U1 and DESCN on U3 (Table 4 of Liu et al. 2024). DESCN has none on U1 and EFIN none on U4, so the "gain shown" of DESCN - T on Criteo and of EFIN - T on Hillstrom changes no result. The published-gain labels, with `M(D) - M(T)` under V2* at seed 0 and its five seed values:

| Unit | D | `g` | `M(D) - M(T)` | Seed values | `z` | `c*` | Label |
|---|---|---|---|---|---|---|---|
| Criteo | TARNet | 0.0010 | 0.000738 | 0.000738, 0.00754, 0.0104, 0.00780, 0.00698 | 0.0581 | 2.72 | "published gain not tested at this size" |
| Criteo | EFIN | 0.0167 | 0.00284 | 0.00284, 0.00161, 0.00258, 0.000402, 0.00333 | 3.20 | 2.72 | "published gain contradicted" |
| Lazada | DESCN | 0.0021 | 0.0108 | 0.0108, 0.00775, 0.0126, 0.00714, -0.0000856 | -0.830 | 2.62 | "published gain not tested at this size" |

"Published gain contradicted" means our estimate of D over a T-learner and the published one differ by more than both test sets' sampling error allows; it does not say which is right (Section 7).

As Section 7 requires: the main comparison is with R*, the non-deep learner with the smallest validation R-loss; tuning used R-loss and not Qini; TARNet, DESCN and EFIN are implementations from the papers' descriptions, with the deviations of Section 13; on U1 the causal forest was fitted on 1,000,000 training rows. Two further limits of Section 13 apply to these tables: the comparison with published gains uses our LightGBM T-learner where Liu et al. used a neural one, and the intervals cover test-set sampling, not training variation (the five seed values of each contrast are in the JSON files).

## H4. Detectable differences and published gaps (Section 7)

MDD (`2.80 SE`) of the 36 pairs in each own version:

| Version | Criteo median | min | max | Lazada median | min | max | Hillstrom median | min | max |
|---|---|---|---|---|---|---|---|---|---|
| V2* | 0.00487 | 0.00204 | 0.00704 | 0.0268 | 0.00688 | 0.0314 | 0.0262 | 0.0160 | 0.0317 |
| V3 | 0.000175 | 0.0000731 | 0.000252 | 0.000482 | 0.000124 | 0.000564 | 0.00218 | 0.00133 | 0.00264 |
| V4 | 0.000175 | 0.0000731 | 0.000252 | 0.000482 | 0.000124 | 0.000564 | 0.00219 | 0.00133 | 0.00264 |
| V5 | 0.0195 | 0.00807 | 0.0280 | 0.270 | 0.0829 | 0.325 | 0.0489 | 0.0299 | 0.0596 |
| V6 | 0.000158 | 0.0000700 | 0.000242 | 0.000906 | 0.000228 | 0.00107 | 0.00320 | 0.00195 | 0.00389 |
| V9 | 0.000205 | 0.0000869 | 0.000295 | 0.000926 | 0.000238 | 0.00109 | 0.00325 | 0.00199 | 0.00394 |
| V10 | 0.000210 | 0.0000724 | 0.000304 | 0.000935 | 0.000229 | 0.00110 | 0.00324 | 0.00198 | 0.00395 |
| V11 | 0.000489 | 0.000269 | 0.000725 | 0.00366 | 0.000990 | 0.00430 | 0.0120 | 0.00771 | 0.0142 |

U1 and U3 have literature groups, U4 has none (Section 7, Appendix A). `MDD_L` is the median over our 36 pairs of `MDD x sqrt(G / n_L)` in the group's version, V5 for L4 and V2* for the others; `s_L` is the share of the group's gaps whose absolute value is below it.

| Group | Gaps (Section 7) | `n_L` | `MDD_L` | Gaps below | Label |
|---|---|---|---|---|---|
| L1 Criteo | 78 pairs of 13 models in Table 4 of Liu et al. (2024), Criteo | 1,397,959 | 0.00778 | 25 of 78 | "half or fewer below" |
| L2 | EFIN minus each of 11 models in Table 3 of Liu et al. (2023) | 2,795,918 | 0.00550 | 0 of 11 | "half or fewer below" |
| L4 | S, X, T: 3 pairs in Table 2 of Singh (2026), under V5 | 2,795,918 | 0.0221 | 2 of 3 | "most published gaps below the detectable difference" |
| L1 Lazada | 78 pairs of 13 models in Table 4 of Liu et al. (2024), Lazada | 181,669 | 0.0266 | 78 of 78 | "most published gaps below the detectable difference" |
| L3 | DESCN minus each of 7 models in Table 2 of Zhong et al. (2022) | 910,000 | 0.0119 | 6 of 7 | "most published gaps below the detectable difference" |

In the words of Section 7: 25 of 78 gaps reported in Table 4 of Liu et al. (2024) on Criteo, 0 of 11 reported in Table 3 of Liu et al. (2023), 2 of 3 reported in Table 2 of Singh (2026), 78 of 78 reported in Table 4 of Liu et al. (2024) on Lazada, and 6 of 7 reported in Table 2 of Zhong et al. (2022) are smaller than the difference that a test set of that size detects with 80% power. The MDD comes from our nine models' pairs. For L1 Criteo, reading B takes the values of Table 4 as means over ten random 8:1:1 splits and uses `MDD_L x 0.44` (Section 7): `MDD_L` 0.00342, `s_L` 0.128, 10 of 78 gaps below. The label uses reading A.

Reported with it, no rule:

| `s_L` | L1 Criteo | L2 | L4 | L1 Lazada | L3 |
|---|---|---|---|---|---|
| With the minimum of our 36 MDDs | 0.128 | 0 | 0 | 0.795 | 0.286 |
| With the maximum of our 36 MDDs | 0.487 | 0 | 1.00 | 1.00 | 0.857 |
| With the MDD of the matching pair of our models | 0.143 | 0 | 0.667 | 1.00 | null: no matching pair (amendment 10) |
| L3 at the released test size, `n_L` = 181,669 | | | | | `MDD_L` 0.0266, `s_L` 1.00 |

## H5. Value under a budget on one treatment (Section 8)

`V_k(D) - V_k(R*)` for the top share `k` of rows by each model's score, with marginal 95% intervals, not adjusted for the number of contrasts. The AIPW label is the result; the IPW label is reported beside it.

| Criteo: model | `k` | AIPW value [L, U] | AIPW label | IPW value [L, U] | IPW label |
|---|---|---|---|---|---|
| S | 0.1 | -0.00000865 [-0.000154, 0.000137] | "not distinguishable" | -0.000122 [-0.000305, 0.0000613] | "not distinguishable" |
| T | 0.1 | -0.000338 [-0.000520, -0.000155] | "lower" | -0.000518 [-0.000748, -0.000288] | "lower" |
| R | 0.1 | -0.0000763 [-0.000185, 0.0000328] | "not distinguishable" | -0.000113 [-0.000258, 0.0000320] | "not distinguishable" |
| DR | 0.1 | -0.0000540 [-0.000176, 0.0000677] | "not distinguishable" | -0.0000874 [-0.000247, 0.0000721] | "not distinguishable" |
| causal forest | 0.1 | -0.00000345 [-0.000197, 0.000191] | "not distinguishable" | -0.000359 [-0.000611, -0.000106] | "lower" |
| TARNet | 0.1 | -0.0000430 [-0.000229, 0.000143] | "not distinguishable" | -0.000400 [-0.000643, -0.000157] | "lower" |
| DESCN | 0.1 | 0.0000850 [-0.0000603, 0.000230] | "not distinguishable" | 0.0000800 [-0.000107, 0.000267] | "not distinguishable" |
| EFIN | 0.1 | 0.0000356 [-0.000118, 0.000190] | "not distinguishable" | -0.000130 [-0.000332, 0.0000715] | "not distinguishable" |
| S | 0.3 | -0.0000108 [-0.000164, 0.000142] | "not distinguishable" | -0.0000881 [-0.000275, 0.0000986] | "not distinguishable" |
| T | 0.3 | -0.000361 [-0.000551, -0.000171] | "lower" | -0.000365 [-0.000593, -0.000138] | "lower" |
| R | 0.3 | 0.0000952 [-0.0000325, 0.000223] | "not distinguishable" | 0.0000293 [-0.000133, 0.000192] | "not distinguishable" |
| DR | 0.3 | 0.00000206 [-0.000132, 0.000136] | "not distinguishable" | -0.0000160 [-0.000186, 0.000154] | "not distinguishable" |
| causal forest | 0.3 | 0.0000910 [-0.0000588, 0.000241] | "not distinguishable" | -0.0000815 [-0.000270, 0.000107] | "not distinguishable" |
| TARNet | 0.3 | 0.0000879 [-0.0000622, 0.000238] | "not distinguishable" | -0.000105 [-0.000294, 0.0000837] | "not distinguishable" |
| DESCN | 0.3 | 0.0000832 [-0.000116, 0.000282] | "not distinguishable" | 0.000275 [0.0000310, 0.000519] | "higher" |
| EFIN | 0.3 | 0.000127 [-0.0000174, 0.000271] | "not distinguishable" | -0.0000463 [-0.000232, 0.000139] | "not distinguishable" |
| S | 0.5 | -0.0000585 [-0.000189, 0.0000717] | "not distinguishable" | -0.000138 [-0.000304, 0.0000280] | "not distinguishable" |
| T | 0.5 | -0.000368 [-0.000551, -0.000184] | "lower" | -0.000361 [-0.000584, -0.000139] | "lower" |
| R | 0.5 | 0.0000329 [-0.0000718, 0.000138] | "not distinguishable" | -0.0000303 [-0.000171, 0.000110] | "not distinguishable" |
| DR | 0.5 | 0.0000143 [-0.0000982, 0.000127] | "not distinguishable" | 0.0000139 [-0.000136, 0.000163] | "not distinguishable" |
| causal forest | 0.5 | 0.0000539 [-0.0000818, 0.000190] | "not distinguishable" | -0.000108 [-0.000283, 0.0000676] | "not distinguishable" |
| TARNet | 0.5 | -0.0000121 [-0.000158, 0.000133] | "not distinguishable" | -0.000170 [-0.000352, 0.0000120] | "not distinguishable" |
| DESCN | 0.5 | 0.0000716 [-0.000106, 0.000249] | "not distinguishable" | 0.000225 [0.000000200, 0.000449] | "higher" |
| EFIN | 0.5 | 0.000108 [-0.0000106, 0.000227] | "not distinguishable" | -0.0000616 [-0.000223, 0.000100] | "not distinguishable" |

| Lazada: model | `k` | AIPW value [L, U] | AIPW label | IPW value [L, U] | IPW label |
|---|---|---|---|---|---|
| S | 0.1 | -0.000435 [-0.00133, 0.000458] | "not distinguishable" | -0.000486 [-0.00144, 0.000464] | "not distinguishable" |
| T | 0.1 | -0.000226 [-0.00100, 0.000551] | "not distinguishable" | -0.000419 [-0.00124, 0.000405] | "not distinguishable" |
| X | 0.1 | -0.000221 [-0.00110, 0.000656] | "not distinguishable" | -0.000241 [-0.00117, 0.000688] | "not distinguishable" |
| R | 0.1 | -0.000639 [-0.00147, 0.000189] | "not distinguishable" | -0.000533 [-0.00140, 0.000336] | "not distinguishable" |
| causal forest | 0.1 | -0.000150 [-0.00109, 0.000786] | "not distinguishable" | -0.000373 [-0.00137, 0.000626] | "not distinguishable" |
| TARNet | 0.1 | -0.000153 [-0.000798, 0.000492] | "not distinguishable" | -0.000217 [-0.000903, 0.000470] | "not distinguishable" |
| DESCN | 0.1 | -0.000298 [-0.00100, 0.000407] | "not distinguishable" | -0.000284 [-0.00104, 0.000474] | "not distinguishable" |
| EFIN | 0.1 | -0.000268 [-0.000914, 0.000379] | "not distinguishable" | -0.000162 [-0.000862, 0.000538] | "not distinguishable" |
| S | 0.3 | 0.000359 [-0.000643, 0.00136] | "not distinguishable" | 0.000172 [-0.000873, 0.00122] | "not distinguishable" |
| T | 0.3 | -0.000236 [-0.00114, 0.000668] | "not distinguishable" | -0.000372 [-0.00131, 0.000567] | "not distinguishable" |
| X | 0.3 | 0.000231 [-0.000823, 0.00128] | "not distinguishable" | -0.0000448 [-0.00114, 0.00105] | "not distinguishable" |
| R | 0.3 | -0.000292 [-0.00125, 0.000663] | "not distinguishable" | -0.000115 [-0.00110, 0.000873] | "not distinguishable" |
| causal forest | 0.3 | -0.000439 [-0.00143, 0.000549] | "not distinguishable" | -0.000617 [-0.00166, 0.000423] | "not distinguishable" |
| TARNet | 0.3 | 0.000202 [-0.000563, 0.000968] | "not distinguishable" | 0.000291 [-0.000495, 0.00108] | "not distinguishable" |
| DESCN | 0.3 | 0.000323 [-0.000455, 0.00110] | "not distinguishable" | 0.000343 [-0.000463, 0.00115] | "not distinguishable" |
| EFIN | 0.3 | 0.000177 [-0.000544, 0.000899] | "not distinguishable" | 0.000375 [-0.000372, 0.00112] | "not distinguishable" |
| S | 0.5 | -0.000267 [-0.00124, 0.000704] | "not distinguishable" | -0.000490 [-0.00150, 0.000517] | "not distinguishable" |
| T | 0.5 | -0.000545 [-0.00140, 0.000312] | "not distinguishable" | -0.000665 [-0.00155, 0.000221] | "not distinguishable" |
| X | 0.5 | -0.00000157 [-0.000945, 0.000941] | "not distinguishable" | -0.000357 [-0.00134, 0.000629] | "not distinguishable" |
| R | 0.5 | -0.000574 [-0.00148, 0.000331] | "not distinguishable" | -0.000514 [-0.00144, 0.000416] | "not distinguishable" |
| causal forest | 0.5 | -0.000197 [-0.00100, 0.000606] | "not distinguishable" | -0.000321 [-0.00116, 0.000516] | "not distinguishable" |
| TARNet | 0.5 | 0.000286 [-0.000388, 0.000960] | "not distinguishable" | 0.000278 [-0.000412, 0.000968] | "not distinguishable" |
| DESCN | 0.5 | 0.000234 [-0.000469, 0.000937] | "not distinguishable" | 0.000226 [-0.000495, 0.000947] | "not distinguishable" |
| EFIN | 0.5 | -0.00000398 [-0.000676, 0.000668] | "not distinguishable" | 0.0000650 [-0.000620, 0.000751] | "not distinguishable" |

| Hillstrom: model | `k` | AIPW value [L, U] | AIPW label | IPW value [L, U] | IPW label |
|---|---|---|---|---|---|
| S | 0.1 | -0.000568 [-0.00340, 0.00227] | "not distinguishable" | -0.000218 [-0.00335, 0.00291] | "not distinguishable" |
| T | 0.1 | -0.000167 [-0.00303, 0.00269] | "not distinguishable" | 0.000247 [-0.00291, 0.00340] | "not distinguishable" |
| X | 0.1 | -0.00120 [-0.00389, 0.00149] | "not distinguishable" | -0.000750 [-0.00373, 0.00223] | "not distinguishable" |
| R | 0.1 | -0.000752 [-0.00336, 0.00186] | "not distinguishable" | 0.0000860 [-0.00282, 0.00299] | "not distinguishable" |
| causal forest | 0.1 | -0.000611 [-0.00393, 0.00271] | "not distinguishable" | -0.000522 [-0.00423, 0.00319] | "not distinguishable" |
| TARNet | 0.1 | -0.000489 [-0.00338, 0.00240] | "not distinguishable" | 0.000136 [-0.00312, 0.00339] | "not distinguishable" |
| DESCN | 0.1 | -0.000471 [-0.00359, 0.00264] | "not distinguishable" | 0.000660 [-0.00281, 0.00413] | "not distinguishable" |
| EFIN | 0.1 | -0.00188 [-0.00485, 0.00109] | "not distinguishable" | -0.00103 [-0.00443, 0.00238] | "not distinguishable" |
| S | 0.3 | -0.00161 [-0.00574, 0.00252] | "not distinguishable" | -0.00109 [-0.00551, 0.00333] | "not distinguishable" |
| T | 0.3 | -0.00167 [-0.00575, 0.00240] | "not distinguishable" | -0.000288 [-0.00471, 0.00413] | "not distinguishable" |
| X | 0.3 | -0.00241 [-0.00622, 0.00140] | "not distinguishable" | -0.000636 [-0.00478, 0.00351] | "not distinguishable" |
| R | 0.3 | -0.000909 [-0.00478, 0.00296] | "not distinguishable" | 0.00115 [-0.00297, 0.00527] | "not distinguishable" |
| causal forest | 0.3 | -0.00141 [-0.00568, 0.00287] | "not distinguishable" | 0.000174 [-0.00443, 0.00478] | "not distinguishable" |
| TARNet | 0.3 | 0.000243 [-0.00415, 0.00463] | "not distinguishable" | 0.00262 [-0.00211, 0.00735] | "not distinguishable" |
| DESCN | 0.3 | -0.00132 [-0.00575, 0.00312] | "not distinguishable" | 0.00177 [-0.00300, 0.00654] | "not distinguishable" |
| EFIN | 0.3 | 0.00142 [-0.00313, 0.00597] | "not distinguishable" | 0.00292 [-0.00198, 0.00782] | "not distinguishable" |
| S | 0.5 | -0.00386 [-0.00816, 0.000451] | "not distinguishable" | -0.00356 [-0.00822, 0.00110] | "not distinguishable" |
| T | 0.5 | -0.00391 [-0.00803, 0.000205] | "not distinguishable" | -0.00332 [-0.00773, 0.00108] | "not distinguishable" |
| X | 0.5 | -0.00171 [-0.00544, 0.00202] | "not distinguishable" | -0.00117 [-0.00523, 0.00289] | "not distinguishable" |
| R | 0.5 | 0.00186 [-0.00167, 0.00539] | "not distinguishable" | 0.00316 [-0.000625, 0.00695] | "not distinguishable" |
| causal forest | 0.5 | 0.00112 [-0.00312, 0.00537] | "not distinguishable" | 0.00254 [-0.00205, 0.00714] | "not distinguishable" |
| TARNet | 0.5 | 0.00276 [-0.00128, 0.00681] | "not distinguishable" | 0.00420 [-0.000221, 0.00862] | "not distinguishable" |
| DESCN | 0.5 | -0.00364 [-0.00842, 0.00115] | "not distinguishable" | -0.00235 [-0.00754, 0.00284] | "not distinguishable" |
| EFIN | 0.5 | 0.00363 [-0.000687, 0.00794] | "not distinguishable" | 0.00431 [-0.000411, 0.00904] | "not distinguishable" |

Median ratio of AIPW to IPW interval widths, over all models and budgets and per budget (amendment 7):

| | All | `k` = 0.1 | `k` = 0.3 | `k` = 0.5 |
|---|---|---|---|---|
| Criteo | 0.785 | 0.766 | 0.794 | 0.780 |
| Lazada | 0.959 | 0.939 | 0.965 | 0.970 |
| Hillstrom | 0.921 | 0.897 | 0.929 | 0.923 |

On Criteo, H2 separates T from X, and T - X is "lower" at all three budgets under AIPW and IPW; H2's other nine pairs on Criteo and the two H3 contrasts labelled "gain shown", DESCN - T on Criteo and EFIN - T on Hillstrom, have no H5 counterpart: H5's contrasts are with R*. On Lazada and Hillstrom H2 separated no pair. On Criteo the IPW label differs from the AIPW label in 4 contrasts: causal forest at `k` = 0.1, "lower"; TARNet at `k` = 0.1, "lower"; DESCN at `k` = 0.3, "higher"; DESCN at `k` = 0.5, "higher". The AIPW label is the result. Section 8 makes no statement on profit.

## H6. Exact and dual solutions of the three-arm choice on Hillstrom (Section 8)

Instance `i` has cost `c` of the women's e-mail (the men's costs 1) and budget `B` = `k` x the number of test rows. The label reads the HiGHS status and `|V_E - V_D| / V_E`; the bound `max v / V_E` is reported with it.

| `i` | `c` | `k` | Status | Gap | `V_E` | `\|V_E - V_D\| / V_E` | Label | `max v / V_E` | Seconds, exact | Seconds, dual |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5 | 0.1 | Optimal | 0 | 584 | 0 | "dual within 1e-4 of exact" | 0.000418 | 11.9 | 0.0318 |
| 1 | 0.5 | 0.3 | Optimal | 0 | 1220 | 0 | "dual within 1e-4 of exact" | 0.000200 | 11.8 | 0.0363 |
| 2 | 0.5 | 0.5 | Optimal | 0 | 1650 | 0 | "dual within 1e-4 of exact" | 0.000148 | 12.0 | 0.0416 |
| 3 | 1 | 0.1 | Optimal | 0 | 386 | 0 | "dual within 1e-4 of exact" | 0.000633 | 12.6 | 0.0449 |
| 4 | 1 | 0.3 | Optimal | 0 | 946 | 0 | "dual within 1e-4 of exact" | 0.000258 | 12.2 | 0.0386 |
| 5 | 1 | 0.5 | Optimal | 0 | 1390 | 0 | "dual within 1e-4 of exact" | 0.000175 | 12.3 | 0.0362 |
| 6 | 2 | 0.1 | Optimal | 0 | 351 | 0 | "dual within 1e-4 of exact" | 0.000696 | 7.21 | 0.0294 |
| 7 | 2 | 0.3 | Optimal | 0 | 866 | 0 | "dual within 1e-4 of exact" | 0.000282 | 7.93 | 0.0335 |
| 8 | 2 | 0.5 | Optimal | 0 | 1280 | 0.000113 | "dual below exact" | 0.000191 | 7.46 | 0.0357 |

The dual solution matches the exact one on the instances labelled "dual within 1e-4 of exact".

## H7. Estimated value of the knapsack policy (Section 8)

Estimated value of the exact policy minus that of baseline b1 (users drawn at random) or b2 (users ranked by R*'s score), both sending the e-mail arm `a` with the larger mean of `v_ij`, with marginal 95% intervals. The AIPW label is the result; the IPW label is reported beside it. These statements hold under the assumed costs only.

| `i` | Baseline | AIPW value [L, U] | AIPW label | IPW value [L, U] | IPW label |
|---|---|---|---|---|---|
| 0 | b1 | 0.00841 [0.00267, 0.0141] | "higher" | 0.0101 [0.00394, 0.0163] | "higher" |
| 0 | b2 | 0.00353 [-0.00191, 0.00896] | "not distinguishable" | 0.00410 [-0.00188, 0.0101] | "not distinguishable" |
| 1 | b1 | 0.0110 [0.00226, 0.0196] | "higher" | 0.0138 [0.00430, 0.0232] | "higher" |
| 1 | b2 | 0.00820 [0.000435, 0.0160] | "higher" | 0.0103 [0.00192, 0.0187] | "higher" |
| 2 | b1 | 0.0127 [0.00338, 0.0221] | "higher" | 0.0143 [0.00422, 0.0244] | "higher" |
| 2 | b2 | 0.00944 [0.000625, 0.0182] | "higher" | 0.0111 [0.00161, 0.0206] | "higher" |
| 3 | b1 | -0.000168 [-0.00505, 0.00472] | "not distinguishable" | -0.00110 [-0.00654, 0.00435] | "not distinguishable" |
| 3 | b2 | -0.00531 [-0.00947, -0.00114] | "lower" | -0.00561 [-0.0103, -0.000891] | "lower" |
| 4 | b1 | 0.00453 [-0.00276, 0.0118] | "not distinguishable" | 0.00424 [-0.00370, 0.0122] | "not distinguishable" |
| 4 | b2 | -0.00428 [-0.0107, 0.00211] | "not distinguishable" | -0.00292 [-0.00995, 0.00411] | "not distinguishable" |
| 5 | b1 | -0.000743 [-0.00878, 0.00729] | "not distinguishable" | 0.0000596 [-0.00882, 0.00894] | "not distinguishable" |
| 5 | b2 | -0.00225 [-0.00978, 0.00529] | "not distinguishable" | -0.00207 [-0.0103, 0.00620] | "not distinguishable" |
| 6 | b1 | 0.00390 [-0.000884, 0.00869] | "not distinguishable" | 0.00275 [-0.00259, 0.00808] | "not distinguishable" |
| 6 | b2 | -0.00156 [-0.00537, 0.00225] | "not distinguishable" | -0.00199 [-0.00628, 0.00230] | "not distinguishable" |
| 7 | b1 | 0.00233 [-0.00483, 0.00949] | "not distinguishable" | 0.00159 [-0.00612, 0.00930] | "not distinguishable" |
| 7 | b2 | -0.00265 [-0.00856, 0.00327] | "not distinguishable" | -0.00208 [-0.00856, 0.00439] | "not distinguishable" |
| 8 | b1 | 0.000272 [-0.00694, 0.00749] | "not distinguishable" | -0.00125 [-0.00903, 0.00653] | "not distinguishable" |
| 8 | b2 | -0.00168 [-0.00854, 0.00518] | "not distinguishable" | -0.00234 [-0.00981, 0.00513] | "not distinguishable" |

Under the assumed costs only, the exact policy's estimated value is "higher" than a simple policy's in 5 of 18 comparisons, "lower" in 1 and "not distinguishable" in 12, under AIPW and IPW alike.

## U2: Criteo with `conversion`, statistics without labels (Section 8)

U2 is secondary, with no verdict (Section 2.2), and receives the statistics of H1 to H5 without labels (Section 8). Test rows and resampling groups are those of U1; R* is R. The tables follow those above, without the label columns.

H1, pairs separated in the family of 36 of each own version:

| Version | `c*` | Separated |
|---|---|---|
| V2* | 2.99 | 13 |
| V3 | 2.99 | 13 |
| V4 | 2.98 | 8 |
| V6 | 3.00 | 11 |
| V9 | 2.99 | 14 |
| V10 | 3.00 | 10 |
| V11 | 3.06 | 10 |

Model pairs of 36 reversed between two versions: the H1a group, 2; V6 and V11, 3; V11 and V12, 14; V6 and V12, 17.

H2, family of 72 (V6 and V11):

| | U2 |
|---|---|
| `c*` of the family of 72 | 3.19 |
| N, of 36 pairs | 14 |
| Separated under V6 alone; under V11 alone | 10; 10 |
| Of N: among the 10 meta-learner pairs; among the 18 deep against non-deep pairs | 2; 9 |
| Marginal (unadjusted) N; meta-learner pairs; deep against non-deep pairs | 24; 5; 14 |
| Median `MDD_sim`: over the 72; over V6's 36; over V11's 36 | 0.000144; 0.0000684; 0.000353 |
| Median marginal MDD over the 36 pairs: V6; V11 | 0.0000475; 0.000245 |

H3, the family of 12 with `c*` = 2.68:

| Contrast | Version | Value [L, U] | `MDD_sim` | Marginal MDD |
|---|---|---|---|---|
| TARNet - R | V2* | 0.0210 [0.00245, 0.0395] | 0.0243 | 0.0193 |
| DESCN - R | V2* | 0.0356 [0.0206, 0.0506] | 0.0197 | 0.0157 |
| EFIN - R | V2* | 0.0396 [0.0246, 0.0546] | 0.0197 | 0.0157 |
| TARNet - R | V6 | 0.0000540 [0.0000105, 0.0000975] | 0.0000571 | 0.0000454 |
| DESCN - R | V6 | 0.0000849 [0.0000504, 0.000119] | 0.0000452 | 0.0000359 |
| EFIN - R | V6 | 0.0000863 [0.0000517, 0.000121] | 0.0000454 | 0.0000361 |
| TARNet - R | V11 | 0.000357 [0.000125, 0.000588] | 0.000304 | 0.000242 |
| DESCN - R | V11 | 0.000399 [0.000178, 0.000621] | 0.000291 | 0.000231 |
| EFIN - R | V11 | 0.000456 [0.000215, 0.000698] | 0.000317 | 0.000252 |
| TARNet - T | V2* | -0.00199 [-0.0297, 0.0257] | 0.0364 | 0.0289 |
| DESCN - T | V2* | 0.0126 [-0.0124, 0.0377] | 0.0329 | 0.0261 |
| EFIN - T | V2* | 0.0167 [-0.00842, 0.0418] | 0.0329 | 0.0262 |

H4, MDD (`2.80 SE`) of the 36 pairs in each own version; U2 has no literature group:

| Version | Median | min | max |
|---|---|---|---|
| V2* | 0.0195 | 0.00174 | 0.0302 |
| V3 | 0.0000420 | 0.00000377 | 0.0000653 |
| V4 | 0.0000434 | 0.00000377 | 0.0000657 |
| V5 | 0.0465 | 0.00448 | 0.0731 |
| V6 | 0.0000475 | 0.00000402 | 0.0000739 |
| V9 | 0.0000492 | 0.00000442 | 0.0000764 |
| V10 | 0.0000478 | 0.00000398 | 0.0000744 |
| V11 | 0.000245 | 0.000126 | 0.000396 |

H5, `V_k(D) - V_k(R*)` with marginal 95% intervals:

| Model | `k` | AIPW value [L, U] | IPW value [L, U] |
|---|---|---|---|
| S | 0.1 | 0.0000887 [0.0000491, 0.000128] | 0.000104 [0.0000641, 0.000143] |
| T | 0.1 | 0.0000364 [-0.0000191, 0.0000919] | 0.0000557 [0.00000000181, 0.000111] |
| X | 0.1 | 0.0000622 [0.0000176, 0.000107] | 0.0000721 [0.0000277, 0.000116] |
| DR | 0.1 | -0.0000302 [-0.0000763, 0.0000159] | -0.0000162 [-0.0000617, 0.0000293] |
| causal forest | 0.1 | 0.0000583 [0.0000252, 0.0000914] | 0.0000703 [0.0000365, 0.000104] |
| TARNet | 0.1 | 0.0000837 [0.0000422, 0.000125] | 0.0000949 [0.0000530, 0.000137] |
| DESCN | 0.1 | 0.0000864 [0.0000485, 0.000124] | 0.000103 [0.0000647, 0.000141] |
| EFIN | 0.1 | 0.0000913 [0.0000540, 0.000129] | 0.000105 [0.0000677, 0.000142] |
| S | 0.3 | 0.000143 [0.000106, 0.000181] | 0.000154 [0.000116, 0.000192] |
| T | 0.3 | 0.0000842 [0.0000301, 0.000138] | 0.0000999 [0.0000454, 0.000154] |
| X | 0.3 | 0.0000908 [0.0000455, 0.000136] | 0.0000979 [0.0000529, 0.000143] |
| DR | 0.3 | 0.00000560 [-0.0000389, 0.0000501] | 0.0000214 [-0.0000227, 0.0000654] |
| causal forest | 0.3 | 0.000107 [0.0000720, 0.000142] | 0.000117 [0.0000819, 0.000153] |
| TARNet | 0.3 | 0.0000977 [0.0000591, 0.000136] | 0.000108 [0.0000689, 0.000147] |
| DESCN | 0.3 | 0.000131 [0.0000942, 0.000167] | 0.000141 [0.000104, 0.000179] |
| EFIN | 0.3 | 0.000139 [0.000103, 0.000175] | 0.000150 [0.000113, 0.000186] |
| S | 0.5 | 0.000110 [0.0000779, 0.000141] | 0.000116 [0.0000831, 0.000148] |
| T | 0.5 | 0.0000509 [0.0000000303, 0.000102] | 0.0000623 [0.0000109, 0.000114] |
| X | 0.5 | 0.0000723 [0.0000306, 0.000114] | 0.0000751 [0.0000336, 0.000117] |
| DR | 0.5 | -0.0000112 [-0.0000529, 0.0000306] | 0.000000966 [-0.0000403, 0.0000422] |
| causal forest | 0.5 | 0.0000743 [0.0000425, 0.000106] | 0.0000806 [0.0000483, 0.000113] |
| TARNet | 0.5 | 0.0000593 [0.0000232, 0.0000954] | 0.0000649 [0.0000280, 0.000102] |
| DESCN | 0.5 | 0.000105 [0.0000737, 0.000135] | 0.000110 [0.0000791, 0.000142] |
| EFIN | 0.5 | 0.000108 [0.0000774, 0.000139] | 0.000114 [0.0000826, 0.000145] |

Median ratio of AIPW to IPW interval widths: 0.990 over all models and budgets; 0.996, 0.985 and 0.986 at `k` = 0.1, 0.3 and 0.5.
