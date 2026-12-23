# Pre-registered protocol (v0.1, written BEFORE any model is trained)

Status: DRAFT. Items marked **[TO FIX]** must be filled with exact values after data download and
*before* any model is fit; after that the file is frozen and changes go in a dated amendment section.

## 1. Question
Under delayed labels, does a decision layer that (a) updates only on matured labels, (b) optimizes
expected net cost, and (c) respects a review budget K, with a conformal uncertainty band,
give higher net savings at fixed K than simpler policies, regardless of the base scorer?

## 2. Datasets and splits (temporal only, no shuffling)
| Dataset | Time unit | Split rule | Delay grid |
|---|---|---|---|
| BAF (Base, Variant I-V subset) | `month` 0-7 | train 0-2, val 3, test 4-7 (**[TO FIX]** confirm after inspecting per-month prevalence) | Δ ∈ {0,1,2} months (month is the finest resolution; the 7/14/30-day grid cannot be applied) |
| IEEE-CIS | `TransactionDT` seconds from an undisclosed origin (~182 days) | first 60% train, next 10% val, last 30% test, by time (**[TO FIX]** exact cutoffs) | Δ ∈ {0,7,14,30} days |
| ULB creditcard | `Time` (~48 h) | first 60/10/30% by time | Δ ∈ {0,6,12} hours (days are meaningless over 2 days) |

Preprocessing is fit on train only. Exact cutoffs, class ratios, licenses and SHA-256 checksums go in `data/README.md`.
Note: BAF has no transaction amount, so cost analysis there uses a *stated assumed* cost ratio (sensitivity grid), not real money.
ULB's PCA features are anonymized; no entity features are available.

## 3. Policies compared (all use the same base scores)
P0 static threshold tuned on val; P1 rolling threshold on all labels (oracle, ignores delay, upper bound that is not deployable);
P2 rolling threshold on matured labels only; P3 fixed top-K by score; P4 **proposed**: delay-aware calibration + cost-optimal threshold + capacity K + conformal band.
The key comparison is P4 vs P2 and P3. P1 is a reference, not a competitor.

## 4. Base scorers
LogReg, RandomForest, LightGBM, XGBoost, CatBoost, class-weighted and SMOTE variants (SMOTE inside train only), MLP.
The decision layer is evaluated on each scorer; a claim of "model-agnostic" requires the gain to hold on >=3 scorers.

## 5. Metrics
AUPRC, Recall@1%FPR (BAF standard), Precision@K, ECE, Brier, net savings (cost model below), alerts per true fraud, subgroup TPR/FPR gaps on BAF (`customer_age`, `employment_status`, `income`) at the BAF-standard 5% FPR operating point.
Cost model: FN costs transaction amount (IEEE-CIS, ULB) or a fixed c_FN (BAF); FP costs friction c_FP; manual review costs c_R and resolves the label correctly. Reported over a grid, not one tuned value.

## 6. Statistics
Paired bootstrap over test units with block resampling by time block (1000 reps), 95% CI, two-sided p; Holm correction across the headline comparisons. 5 model seeds. Differences with CI spanning 0 are reported as no difference.

## 7. Integrity checks (must pass before results are used)
Exact-duplicate-row ablation on ULB; assert max(train time) < min(test time); no feature derived from label or from future rows (entity aggregates computed with expanding windows on matured labels only); label-shuffle sanity check (AUPRC ~ prevalence).

## 8. Success and failure criteria
Success: P4 beats P2 and P3 in net savings at fixed K with CI excluding 0 on >=2 of 3 datasets and >=3 scorers.
Failure is a publishable outcome: if not met, the paper reports the conditions under which the layer does not help. No post-hoc metric or split changes to rescue a result.

## 9. Known threats (to be expanded in the paper)
BAF is GAN-synthesized from real data; ULB is 2 days and heavily studied; IEEE-CIS has no true card id (proxy entities are noisy); simulated delay is a model of feedback, not observed chargeback timing; Kaggle licenses restrict redistribution (data are not committed).

---
# Amendments (dated 2026-12-22; the draft above was written before any model was trained, amendments below were not)

**A1 - split (pre-results, motivated by Phase-2 audit).** ULB split changed 60/10/30 -> 60/20/20 because validation held only 24 frauds.
Result: train 360 / val 57 / test 75 frauds (test shrank from 108). IEEE-CIS uses the same 60/20/20 (train 11,988 / val 4,611 / test 4,064 frauds).
Logged in `results/ulb_twin_and_split_log.json`.

**A2 - BAF not executed (hard block).** No Kaggle credentials; no open mirror found (OpenML, Hugging Face API, web search). Per instruction, no BAF numbers
are reported. `src/data/baf.py` is tested on schema fixtures only; `make run-baf` is provided for drop-in execution. Consequently the success criterion
"2 of 3 datasets" is evaluated on 2 datasets (IEEE-CIS via OpenML 46858, ULB), and fairness analysis across BAF protected attributes is NOT done.
IEEE-CIS source is the OpenML mirror (TransactionID and 15 all-NaN identity columns removed by the mirror), not the Kaggle files.

**A3 - delay grid.** IEEE-CIS: {0,7,14,30} days. ULB: {0,1,3,6} hours (was {0,6,12}); with a 9.6 h validation block, 12 h would leave no
out-of-sample matured labels at deployment. Decision windows: 1 day (IEEE), 30 min (ULB).

**A4 - ULB track for decision experiments.** The time-agnostic-dedup track (`ulb_dedup_nt`) is the primary ULB track for the decision layer; raw and exact-dedup tracks are used for the leakage study.

**A5 - baseline P2T added AFTER seeing preliminary ULB results (post-hoc).** The pre-registered capacity baselines (P2R/P0R/P3 fill the whole review queue by raw score and
cannot judge whether a review is worth its cost) are weak. P2T = cost-optimal rolling (review, block) thresholds on raw scores from matured labels is the fair cost-aware competitor.
Its first version ignored capacity when fitting thresholds and performed worse than a single threshold; it was corrected to be capacity-aware (band size <= K x pool) before final results.
Both changes strengthen the baseline against the proposed method.

**A6 - LightGBM stability fix (defect found in Phase 3).** Unregularised LightGBM on ULB (360 train frauds) produced raw scores up to 5e4 (tiny-hessian leaves) and AUPRC from 0.05 to 0.79 across seeds.
Fixed `min_child_weight=1`, `reg_lambda=5` for ALL LightGBM variants on ALL datasets. The diagnostic printed test AUPRC for a few settings, so this choice is not test-blind; the settings compared differed by <0.01 AUPRC.
No other hyperparameter tuning was performed; all scorers use fixed defaults (a limitation).

**A7 - ablation reading.** P4 variants (no calibration, no gate, static calibration, naive pending-as-legit, delay-oracle) are reported with the main grid. Components that do not help are reported as not helping; the P4 specification was NOT changed after seeing these results.

## Amendment A8 (2026-12-23, written BEFORE running the seed replication)
Purpose: check that the headline (P4 vs P2T/P2R/P3/P0T at K=2%, scorer lgbm) is not an artefact of scorer seed 0.
Design: reuse already-trained scorer seeds 1 and 2 (no retraining, no tuning, same splits, costs, bootstrap).
Limits stated in advance: this varies only the scorer's random seed; data, splits and cost assumptions are identical,
so it does NOT test generalisation to new data or new time periods (that needs BAF or another dataset).
Decision rule: a headline result "replicates" if the sign of P4 - baseline is unchanged and the 95% block-bootstrap CI
excludes 0 in the same cells as seed 0; any cell whose sign flips is reported as non-replicating. No new policies are added.
Output: results/seed_replication_{track}.csv (not used to select anything).

## Amendment A9 (2026-12-23, written BEFORE computing intervals) - POST-HOC metric
Balanced accuracy was requested after results were known; it is therefore a post-hoc, descriptive metric, not a tested hypothesis.
Definition: (TPR+TNR)/2 on the test split at the threshold maximising val balanced accuracy (Youden's J), fixed before touching test.
Scorers: lgbm (mean over 3 seeds) and lr_balanced (1 seed). Intervals: 95% percentile, 1000 time-block bootstrap replicates
(blocks = decision windows), threshold held fixed, so intervals cover test sampling only, not threshold-selection or training variance.
No decisions or claims depend on it. Output: results/balanced_accuracy.csv.

## Amendment A8b (2026-12-23) - correction of A8 before any conclusion was relied on
A8's first execution contained two errors, found while auditing reproducibility: (1) the script used LightGBM on both tracks, but the
primary scorer on ULB (best mean validation AP, the rule used for the headline) is XGBoost; (2) it was first run with the system Python
rather than the project .venv, whose package versions differ and give slightly different numbers. The ULB "does not replicate" statement
made from that first run was therefore invalid and was withdrawn. The script now selects the primary scorer by the headline rule and
recomputes seed 0, asserting that it reproduces results/decision_headline_<track>.csv exactly (it does, max difference 0.0 on both tracks).
Seeds 1 and 2 are unadjusted for multiplicity; seed 0 with Holm remains the primary analysis.

## Amendment A10 (2026-12-23) - BAF protocol, written AFTER profiling Base.csv (counts only) and BEFORE fitting any model
Data: Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022`, Base.csv, downloaded anonymously 2026-12-23; SHA-256
7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809 equals the user-supplied hash. 1,000,000 rows, 11,029 frauds (1.10%),
0 duplicate rows, 0 nulls (missing values are coded -1 in 8 columns and kept as-is). Licence CC BY-NC-SA 4.0 (non-commercial research use).
Only base-file counts (per-month size and prevalence, dtypes) were inspected before this amendment; no model was trained.
- Split by `month`: train 0-2, validation 3, test 4-7 (as in Sec. 2; per-month prevalence checked, no change needed). Test = 452,025 rows.
- Time resolution: the file has no sub-month time and `days_since_request` is not application time. Rows are therefore put in a seeded random
  order within each month and cut into 20 equal batches per month; these batches define synthetic decision windows (capacity K per batch,
  bootstrap blocks). Delay is in months: Delta in {0,1,2}. Delta=0 means labels of earlier batches are known; Delta=1,2 are real month-scale delays.
  Sub-month time is synthetic and is stated as a limitation. With 4 test months the temporal replication is limited.
- Amount: BAF has none. Every application is assigned a fixed assumed loss a=100 (arbitrary units; comparable to the IEEE-CIS mean amount),
  phi=0.05, c_R=2, K=2%; sensitivity over the existing cost grid. Savings are therefore NOT monetary results.
- Scorers, seeds, hyper-parameters, policies, ablations, bootstrap and Holm family (P4 vs P0T/P2T/P2R/P3 x 3 delays, K=2%) are the same as for the
  other datasets; primary scorer = best mean validation AUPRC. Seed 0 headline plus seeds 1,2 replication under the A8b rule (seed 0 reproduced).
  Features exclude fraud_bool and month; protected attributes (customer_age, employment_status, income) remain features, as in the BAF reference setup.
- Metrics: AUPRC, AUROC, recall at 5% FPR (BAF standard), ECE, Brier, net savings, alerts per caught fraud.
- Fairness (descriptive, no hypothesis test claimed): threshold chosen on validation for 5% overall FPR, applied to test. Groups: age <50 vs >=50,
  income <0.5 vs >=0.5, employment_status categories with >=1,000 test rows. Report per-group TPR and FPR, min/max FPR ratio (predictive equality),
  and for P4 vs P2T at K=2% the share of legitimate applicants blocked or sent to review per group. Intervals: time-batch bootstrap (1000 reps).
- Decision rule: BAF results are reported whatever they show, including nulls or reversals; nothing is tuned on test.

## Amendment A11 (2026-12-23) - written AFTER the BAF results were seen; everything below is post hoc or a correction
1. Holm family (correction of wording, not of computation): the code has always applied Holm within each dataset's family (16 comparisons for
   IEEE-CIS and for ULB: P4 vs P0T/P2T/P2R/P3 x 4 delays at K=2%; 12 for BAF), which is why the smallest attainable adjusted p is 16/1001=0.016
   (IEEE-CIS, ULB) and 12/1001=0.012 (BAF). Earlier paper text said "32 comparisons across two datasets"; the paper now states the per-dataset families.
2. BAF outcome as observed (not selected): P4 is significantly worse than P2R at all three delays; the A10 decision rule (report whatever it shows) applies.
3. Post-hoc diagnostics, reported as descriptive only: (a) cold-start handling differs between policies (P4/P2R/P0R fall back to top-K review; P2T/P0T fall back
   to approve-all), which creates apparent gains for P4 over P2T/P0T when many windows are cold (BAF, delay 2 months: 21 of 80 windows); the paper reports the
   post-cold-start difference alongside. (b) P0T is degenerate at delay >=1 month on BAF (no matured label at deployment). No policy was changed in response.
4. Evasion stress test was not run on BAF (no amount feature). Fairness analysis is descriptive; no mitigation or test is claimed.
