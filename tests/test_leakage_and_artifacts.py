import json, pathlib, pytest, numpy as np, pandas as pd
R = pathlib.Path("results")

def test_decision_policies_use_only_matured_labels():
    from src.decision import policies as P
    t = np.arange(100.0); y = (t % 10 == 0).astype(int); s = np.random.default_rng(0).random(100)
    st = P.Stream(s[:50], y[:50], t[:50], np.ones(50), s[50:], y[50:], t[50:], np.ones(50), window=10, delay=20)
    for w in range(st.nw):
        idx, lab = st.matured(w); T = st.t0 + w * st.W
        assert (st.t[idx] + st.delay <= T).all()            # nothing unmatured enters the pool
        assert (lab == st.y[idx]).all()
    idx, lab = st.matured(2, naive=True); assert (lab[st.t[idx] + st.delay > st.t0 + 2 * st.W] == 0).all()

def test_two_threshold_respects_capacity():
    from src.decision import policies as P
    r = np.random.default_rng(1); s = r.random(2000); y = (r.random(2000) < s ** 4).astype(int); a = r.uniform(10, 200, 2000)
    tr, tb = P.two_thresholds(s, y, a, 0.05, 2.0, 0.02); assert tb >= tr and ((s >= tr) & (s < tb)).sum() <= 0.02 * 2000 + 1

def test_conformal_set_logic():
    from src.decision import policies as P
    p = np.array([0.0, 0.3, 0.5, 1.0])
    u = P.uncertain({"q": {0: 0.02, 1: 0.5}}, p); assert not u[0] and not u[3] and u[1]   # p=0.3: neither class in set (empty) -> uncertain
    u = P.uncertain({"q": {0: 0.6, 1: 0.9}}, p); assert u[2] and not u[3]                # p=0.5: both classes in set -> uncertain

@pytest.mark.skipif(not (R / "data_audit_ulb.json").exists(), reason="audit not run")
def test_audit_artifacts_consistent():
    a = json.load(open(R / "data_audit_ulb.json")); assert a["rows"] == 284807 and len(a["sha256"]) == 64
    log = json.load(open(R / "ulb_twin_and_split_log.json")); sc = log["split_comparison"]; log = {**log, **sc}; s = sc["adopted_60_20_20"]
    assert sum(v["n"] for v in s.values()) == 284807 and sum(v["fraud"] for v in s.values()) == 492
    assert log["adopted_60_20_20_dedup_nt"]["test"]["fraud"] + log["adopted_60_20_20_dedup_nt"]["val"]["fraud"] + log["adopted_60_20_20_dedup_nt"]["train"]["fraud"] == 492 - log["fraud_dropped_ignore_time_dedup"]

@pytest.mark.skipif(not (R / "baselines_ieee.csv").exists(), reason="baselines not run")
def test_ieee_scores_match_split_sizes_and_no_time_overlap():
    from src.data import ieee
    df = ieee.load(); parts, cut = ieee.splits(df)
    assert parts["train"].TransactionDT.max() < parts["val"].TransactionDT.min() and parts["val"].TransactionDT.max() < parts["test"].TransactionDT.min()
    z = np.load("results/scores/ieee__lgbm__s0.npz"); assert len(z["val"]) == len(parts["val"]) and len(z["test"]) == len(parts["test"])
    assert len(df) == 590540 and int(df.isFraud.sum()) == 20663

def test_label_shuffle_sanity_on_scores():
    """AUPRC against shuffled labels must be ~prevalence (guards the metric code, not the data)."""
    from src.eval import metrics as M
    r = np.random.default_rng(0); y = (r.random(20000) < .03).astype(int); s = r.random(20000)
    assert abs(M.ap(y, s) - y.mean()) < 0.01
