import pandas as pd
from .common import temporal_split, assert_out_of_time
LABEL, TIME = "Class", "Time"

def load(path="data/raw/ulb/creditcard.csv", dedup=False, ignore_time=False):
    df = pd.read_csv(path)
    n0 = len(df)
    if dedup:  # ignore_time=True also drops rows identical in all features but Time (keeps earliest)
        cols = [c for c in df.columns if c != TIME] if ignore_time else None
        df = df.sort_values(TIME).drop_duplicates(subset=cols).reset_index(drop=True)
    df.attrs["dropped_duplicates"] = n0 - len(df)
    return df

def splits(df, fracs=(0.6, 0.2, 0.2)):
    parts, cut = temporal_split(df, TIME, fracs)
    assert_out_of_time(parts, TIME)
    return parts, cut

def amount(df): return df["Amount"].to_numpy()
def features(df): return df.drop(columns=[LABEL, TIME])
