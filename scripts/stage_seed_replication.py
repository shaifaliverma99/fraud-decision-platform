"""Seed replication of the headline comparison (Amendment A8/A8b). Primary scorer = best mean val AP on the track (same rule as stage_decision.py).
Seed 0 is recomputed and must reproduce results/decision_headline_<track>.csv exactly (guards against environment/scorer mismatch). Usage: stage_seed_replication.py <ieee|ulb_dedup_nt>"""
import sys, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep
from src.decision import policies as P
cfg = yaml.safe_load(open("configs/default.yaml")); track = sys.argv[1]
dc = cfg["delay"][{"ieee": "ieee", "baf": "baf"}.get(track, "ulb")]; FP, CR, K = cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"], 0.02
best = pd.read_csv(f"results/baselines_{track}.csv").groupby("model").val_ap.mean().sort_values(ascending=False).index[0]; print("primary scorer:", best)
D = prep.build(track, tuple(cfg["splits"])); va, te = D["val"], D["test"]; OTHERS = ["P2T", "P2R", "P3", "P0T"]; rows = []
for seed in (0, 1, 2):
    z = np.load(f"results/scores/{track}__{best}__s{seed}.npz")
    for dl in dc["grid"]:
        st = P.Stream(z["val"], va["y"], va["t"], va["amt"], z["test"], te["y"], te["t"], te["amt"], dc["window_seconds"], dl * dc["unit_seconds"])
        idx, y = st.matured(0); t0 = P.two_thresholds(st.s[idx], y, st.a[idx], FP, CR, K) if y.sum() >= P.MIN_POS else (np.inf, np.inf); cache = {}; w = {}
        for pol in ["P4"] + OTHERS:
            act, _ = P.run_policy(st, pol, K, FP, CR, t0, cal_cache=cache); _, w[pol] = P.summarize(act, te["y"], te["amt"], st.win, st.nw, K, FP, CR)
        for o in OTHERS:
            d = w["P4"] - w[o]; nb = len(d); rng = np.random.default_rng(cfg["seed"])
            bs = np.array([d[rng.integers(0, nb, nb)].sum() for _ in range(cfg["bootstrap_reps"])])
            rows.append(dict(track=track, scorer=best, seed=seed, delay=dl, other=o, diff=float(d.sum()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975))))
        print(track, seed, dl, flush=True)
R = pd.DataFrame(rows); H = pd.read_csv(f"results/decision_headline_{track}.csv"); H = H[(H.K == 0.02) & H.b.isin(OTHERS)].rename(columns={"b": "other"})
M = R[R.seed == 0].merge(H, on=["delay", "other"], suffixes=("_re", "_orig")); err = float(np.abs(M.diff_re - M.diff_orig).max())
print("seed-0 reproduction max |diff|:", err); assert err < 1e-6, "seed 0 does not reproduce the stored headline: wrong scorer or environment (use the project .venv)"
R[R.seed > 0].to_csv(f"results/seed_replication_{track}.csv", index=False)
