import numpy as np, pandas as pd, pytest
from src.data import common, baf, ulb

def synth(n=1000, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"Time": np.sort(r.integers(0, 500, n)), "a": r.normal(size=n),
                         "c": r.choice(["x", "y", "z"], n), "Class": (r.random(n) < .05).astype(int)})

def test_temporal_split_is_out_of_time_and_ties_do_not_straddle():
    parts, _ = common.temporal_split(synth(), "Time")
    common.assert_out_of_time(parts, "Time")
    assert sum(len(p) for p in parts.values()) == 1000
    assert max(parts["train"].Time) < min(parts["val"].Time)  # strict, ties stay together

def test_leakage_assertion_fires():
    d = synth(); parts = {"train": d.tail(100), "val": d.head(100), "test": d.iloc[100:200]}
    with pytest.raises(AssertionError):
        common.assert_out_of_time(parts, "Time")

def test_preprocessor_uses_train_statistics_only():
    d = synth(); tr = d.iloc[:500]
    p = common.TrainOnlyPreprocessor().fit(tr.drop(columns="Class"))
    te = d.iloc[500:].drop(columns="Class").copy(); te.loc[te.index[0], "c"] = "NEVER_SEEN"
    X = p.transform(te)
    assert X.iloc[0]["c"] == -1 and p.med["a"] == tr["a"].median()

def test_baf_month_split_disjoint_and_ordered():
    df = pd.DataFrame({"month": np.repeat(range(8), 5), "fraud_bool": 0}); df[baf.TIME] = (df.month + np.tile((np.arange(5) + .5) / 5, 8)) * baf.MONTH_SECONDS
    parts, _ = baf.splits(df)
    ms = [set(parts[k].month) for k in ("train", "val", "test")]
    assert not (ms[0] & ms[1]) and not (ms[1] & ms[2]) and max(ms[0]) < min(ms[1]) < min(ms[2])

def test_ulb_ignore_time_dedup(tmp_path):
    d = pd.DataFrame({"Time": [1, 2, 2], "V1": [.5, .5, .7], "Class": [0, 0, 0]}); f = tmp_path / "c.csv"; d.to_csv(f, index=False)
    assert len(ulb.load(str(f), dedup=True)) == 3
    assert len(ulb.load(str(f), dedup=True, ignore_time=True)) == 2

def test_baf_loader_on_schema_fixture(tmp_path):
    """BAF files are not available in this build; the loader is exercised on a schema-faithful FIXTURE only."""
    import numpy as np, pandas as pd
    from src.data import baf
    n = 80; df = pd.DataFrame({"fraud_bool": np.tile([0, 0, 0, 1], 20), "month": np.repeat(range(8), 10),
                               "customer_age": 30, "employment_status": "CA", "income": 0.5})
    (tmp_path / "Base.csv").write_text(df.to_csv(index=False)); d = baf.load("Base", str(tmp_path)); parts, cut = baf.splits(d)
    assert set(baf.PROTECTED) <= set(d.columns) and cut["test"] == [4, 5, 6, 7] and sum(len(v) for v in parts.values()) == n
    with pytest.raises(AssertionError): baf.load("Base", str(tmp_path)).drop(columns="month").pipe(lambda x: baf.splits(x))

def test_baf_synthetic_time_stays_inside_month_and_is_seeded(tmp_path):
    n = 400; d = pd.DataFrame({"fraud_bool": np.arange(n) % 2, "month": np.repeat(range(8), n // 8), "customer_age": 30, "employment_status": "CA", "income": .5})
    d.to_csv(tmp_path / "Base.csv", index=False); a, b = baf.load("Base", str(tmp_path)), baf.load("Base", str(tmp_path))
    assert (a[baf.TIME].to_numpy() == b[baf.TIME].to_numpy()).all()                      # reproducible
    assert (np.floor(a[baf.TIME] / baf.MONTH_SECONDS) == a.month).all()                 # never leaves its month
    assert a[baf.TIME].is_monotonic_increasing and baf.LABEL not in baf.features(a).columns and baf.TIME not in baf.features(a).columns
