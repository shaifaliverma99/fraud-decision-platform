# Data (not committed; Kaggle licenses restrict redistribution)

## ULB Credit Card Fraud (legacy comparability benchmark) - AUDITED
- File: `data/raw/ulb/creditcard.csv`, SHA-256 `1700322b377ac8340ab6b75f22b974944fbcaf5b4f0daf3d5e8f620d96313026` (copied from an earlier local download; not compared against an upstream hash)
- License: ODbL / DbCL per the Kaggle page (**verify on the dataset page before publication**)
- 284,807 rows, 492 frauds, ~48 h. Split by `Time` quantile cutoffs 60/10/30: train <=120396 s, val <=132929 s, test after.
- Train/val/test fraud counts: 360 / 24 / 108. **Validation has only 24 frauds: too few to tune thresholds reliably; report val-tuned results with that caveat.**
- Exact duplicate rows: 1,081 (19 fraud). 928 test rows equal a train row in every feature except `Time`; dropping rows duplicated ignoring `Time` removes 9,144 rows (19 fraud) and brings cross-split matches to 0.
- Full numbers: `results/data_audit_ulb.json` (`python scripts/audit_data.py ulb`).

## BAF - downloaded and used (PREREG A10)
Kaggle `sgpjesus/bank-account-fraud-dataset-neurips-2022`, `Base.csv` (213,427,735 bytes; SHA-256 7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809, equal to the hash supplied by the user). 1,000,000 rows, 11,029 frauds, months 0-7, CC BY-NC-SA 4.0 (non-commercial; not redistributed, listed in .gitignore).
Split: train months 0-2 / val 3 / test 4-7. No sub-month time (synthetic seeded batches) and no amount (fixed assumed loss 100). See `src/data/baf.py`.

## IEEE-CIS - NOT YET DOWNLOADED
Loader `src/data/ieee.py` as above. Cutoffs to be recorded here after download.
