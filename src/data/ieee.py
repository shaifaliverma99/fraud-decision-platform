"""IEEE-CIS Fraud Detection via the OpenML mirror (dataset 46858, v2; parquet of the Kaggle train set).
Mirror caveats (from its description): TransactionID and 15 all-NaN identity columns removed."""
import pandas as pd
from .common import temporal_split, assert_out_of_time
LABEL, TIME, AMT = "isFraud", "TransactionDT", "TransactionAmt"
PATH = "data/raw/ieee/dataset_46858.pq"
OPENML_URL = "https://data.openml.org/datasets/0004/46858/dataset_46858.pq"

def load(path=PATH):
    df = pd.read_parquet(path)
    df[LABEL] = df[LABEL].astype(float).astype(int)
    df = df.sort_values(TIME, kind="stable").reset_index(drop=True)
    return df

def splits(df, fracs=(0.6, 0.2, 0.2)):
    parts, cut = temporal_split(df, TIME, fracs)
    assert_out_of_time(parts, TIME)
    return parts, cut

def amount(df): return df[AMT].to_numpy()
# TransactionDT is excluded from model inputs (a monotone clock is a pure drift proxy).
def features(df): return df.drop(columns=[LABEL, TIME])
