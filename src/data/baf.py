"""Bank Account Fraud (Jesus et al., NeurIPS 2022), Base.csv from Kaggle (CC BY-NC-SA 4.0). Run on the real file under Amendment A10.
Only `month` (0-7) carries time. Sub-month time is SYNTHETIC: rows are put in a seeded random order inside each month and given an evenly
spaced position, solely to define decision batches and bootstrap blocks (see PREREG A10). Amount is not available: a fixed assumed loss is used."""
import numpy as np, pandas as pd
from .common import month_split, assert_out_of_time
LABEL, TIME, MONTH = "fraud_bool", "t_syn", "month"
MONTH_SECONDS = 30 * 86400
ASSUMED_AMOUNT = 100.0
PROTECTED = ["customer_age", "employment_status", "income"]
VARIANTS = ["Base", "Variant I", "Variant II", "Variant III", "Variant IV", "Variant V"]

def load(variant="Base", root="data/raw/baf", seed=20260101):
    df = pd.read_csv(f"{root}/{variant}.csv")
    for c in (LABEL, MONTH):
        assert c in df.columns, f"missing expected column {c}"
    rng = np.random.default_rng(seed); frac = np.empty(len(df))
    for m, idx in df.groupby(MONTH).indices.items():
        order = rng.permutation(len(idx)); r = np.empty(len(idx)); r[order] = np.arange(len(idx)); frac[idx] = (r + 0.5) / len(idx)
    df[TIME] = (df[MONTH].to_numpy() + frac) * MONTH_SECONDS
    return df.sort_values(TIME, kind="stable").reset_index(drop=True)

def splits(df, fracs=None, train=(0, 1, 2), val=(3,), test=(4, 5, 6, 7)):
    """fracs is ignored: BAF is split by whole months (train 0-2, val 3, test 4-7)."""
    assert MONTH in df.columns, f"missing '{MONTH}' column"
    assert df[MONTH].isin([*train, *val, *test]).all(), "months outside the configured split"
    assert max(train) < min(val) < min(test)
    parts, cut = month_split(df, MONTH, train, val, test); assert_out_of_time(parts, TIME)
    return parts, cut

def amount(df): return np.full(len(df), ASSUMED_AMOUNT)
def features(df): return df.drop(columns=[LABEL, TIME, MONTH])
