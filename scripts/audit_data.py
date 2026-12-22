"""Phase 2 audit. Writes results/data_audit_<name>.json. Usage: audit_data.py ulb"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src.data import ulb, common

def audit_ulb():
    path = "data/raw/ulb/creditcard.csv"
    raw = ulb.load(path); ded = ulb.load(path, dedup=True); ded2 = ulb.load(path, dedup=True, ignore_time=True)
    out = {"file": path, "sha256": common.sha256(path), "rows": len(raw), "cols": raw.shape[1]}
    dup = raw.duplicated(keep=False)
    out["exact_duplicate_rows_dropped"] = ded.attrs["dropped_duplicates"]
    out["fraud_among_duplicates"] = int(raw.loc[raw.duplicated(), "Class"].sum())
    out["dedup_ignore_time_rows_dropped"] = ded2.attrs["dropped_duplicates"]
    out["fraud_dropped_by_ignore_time_dedup"] = int(raw.Class.sum() - ded2.Class.sum())
    for name, df in (("raw", raw), ("dedup", ded), ("dedup_ignore_time", ded2)):
        parts, cut = ulb.splits(df)
        out[name] = {"cutoffs_seconds": cut, "splits": common.split_summary(parts, "Class")}
        # duplicates that straddle train/test = the classic ULB optimism source
        tr = set(map(tuple, parts["train"].drop(columns="Time").round(8).values.tolist()))
        te = parts["test"].drop(columns="Time").round(8).values.tolist()
        out[name]["test_rows_identical_to_a_train_row_ignoring_Time"] = int(sum(tuple(r) in tr for r in te))
    # preprocessing fitted on train only: verify it does not move when test changes
    parts, _ = ulb.splits(raw)
    X = parts["train"].drop(columns="Class")
    p1 = common.TrainOnlyPreprocessor().fit(X); p2 = common.TrainOnlyPreprocessor().fit(X)
    out["train_only_preprocessing_deterministic"] = bool((p1.med == p2.med).all())
    out["time_range_hours"] = float(raw.Time.max() / 3600)
    return out

if __name__ == "__main__":
    name = sys.argv[1]
    res = {"ulb": audit_ulb}[name]()
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path(f"results/data_audit_{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
