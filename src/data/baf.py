"""Bank Account Fraud (Jesus et al., NeurIPS 2022). Files from Kaggle: Base.csv, Variant I..V.csv.
Loader written against the published schema (fraud_bool, month, customer_age, employment_status, income);
NOT yet run on real data (no Kaggle access when written) - see data/README.md."""
import pandas as pd
from .common import month_split
LABEL, TIME = "fraud_bool", "month"
PROTECTED = ["customer_age", "employment_status", "income"]
VARIANTS = ["Base", "Variant I", "Variant II", "Variant III", "Variant IV", "Variant V"]

def load(variant="Base", root="data/raw/baf"):
    df = pd.read_csv(f"{root}/{variant}.csv")
    for c in (LABEL, TIME):
        assert c in df.columns, f"missing expected column {c}"
    return df

def splits(df, train=(0, 1, 2), val=(3,), test=(4, 5, 6, 7)):
    assert TIME in df.columns, f"missing '{TIME}' column"
    parts, cut = month_split(df, TIME, train, val, test)
    assert df[TIME].isin([*train, *val, *test]).all(), "months outside the configured split"
    assert max(train) < min(val) < min(test)
    return parts, cut
