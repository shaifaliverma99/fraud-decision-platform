"""Shared, leakage-safe data utilities. Everything fitted here is fitted on TRAIN only."""
import hashlib, json
import numpy as np, pandas as pd

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def temporal_split(df, time_col, fracs=(0.6, 0.1, 0.3)):
    """Split by TIME CUTOFFS (quantiles of time_col), not row index, so rows sharing a timestamp
    never straddle two splits. Returns dict(name -> df) and the cutoffs used."""
    assert abs(sum(fracs) - 1) < 1e-9
    t = df[time_col]
    c1, c2 = t.quantile(fracs[0]), t.quantile(fracs[0] + fracs[1])
    parts = {"train": df[t <= c1], "val": df[(t > c1) & (t <= c2)], "test": df[t > c2]}
    return parts, {"train_end": float(c1), "val_end": float(c2)}

def month_split(df, month_col, train, val, test):
    parts = {"train": df[df[month_col].isin(train)], "val": df[df[month_col].isin(val)],
             "test": df[df[month_col].isin(test)]}
    return parts, {"train": list(train), "val": list(val), "test": list(test)}

def assert_out_of_time(parts, time_col):
    a, b, c = (parts[k][time_col] for k in ("train", "val", "test"))
    assert a.max() <= b.min() and b.max() <= c.min(), "temporal leakage: splits overlap in time"
    # strictness: ties allowed only inside one split by construction of temporal_split

class TrainOnlyPreprocessor:
    """Median-impute numerics, ordinal-encode categoricals (unseen -> -1). fit() sees train only."""
    def fit(self, df):
        self.cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        self.num = [c for c in df.columns if c not in self.cat]
        m = df[self.num].median()
        # object-dtype index: pandas 3's default string dtype is pyarrow-backed and would make the pickle require pyarrow at serve time
        self.med = pd.Series(m.to_numpy(), index=pd.Index(list(m.index), dtype=object))
        self.maps = {c: {v: i for i, v in enumerate(sorted(df[c].dropna().unique()))} for c in self.cat}
        return self
    def transform(self, df):
        num = df[self.num].fillna(self.med).astype("float32")
        cat = pd.DataFrame({c: df[c].map(self.maps[c]).fillna(-1).astype("float32") for c in self.cat}, index=df.index)
        return pd.concat([num, cat], axis=1)[self.num + self.cat]

def split_summary(parts, label):
    return {k: {"n": int(len(v)), "fraud": int(v[label].sum()), "rate": float(v[label].mean())} for k, v in parts.items()}
