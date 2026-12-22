# Data (not committed; Kaggle licenses restrict redistribution)

## ULB Credit Card Fraud (legacy comparability benchmark) - AUDITED
- File: `data/raw/ulb/creditcard.csv`, SHA-256 `1700322b377ac8340ab6b75f22b974944fbcaf5b4f0daf3d5e8f620d96313026` (copied from an earlier local download; not compared against an upstream hash)
- License: ODbL / DbCL per the Kaggle page (**verify on the dataset page before publication**)
- 284,807 rows, 492 frauds, ~48 h. Split by `Time` quantile cutoffs 60/10/30: train <=120396 s, val <=132929 s, test after.
- Train/val/test fraud counts: 360 / 24 / 108. **Validation has only 24 frauds: too few to tune thresholds reliably; report val-tuned results with that caveat.**
- Exact duplicate rows: 1,081 (19 fraud). 928 test rows equal a train row in every feature except `Time`; dropping rows duplicated ignoring `Time` removes 9,144 rows (19 fraud) and brings cross-split matches to 0.
- Full numbers: `results/data_audit_ulb.json` (`python scripts/audit_data.py ulb`).

## BAF (primary) - NOT YET DOWNLOADED
Loader `src/data/baf.py` written from the published schema, untested on real data. Needs Kaggle credentials. Split config train 0-2 / val 3 / test 4-7 pending per-month prevalence check.

## IEEE-CIS - NOT YET DOWNLOADED
Loader `src/data/ieee.py` as above. Cutoffs to be recorded here after download.
