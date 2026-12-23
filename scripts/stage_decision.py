"""Decision-layer experiments. Usage: stage_decision.py <track:ieee|ulb_dedup_nt> """
import sys, json, pathlib, itertools, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep
from src.decision import policies as P
from src.eval import metrics as M
cfg = yaml.safe_load(open("configs/default.yaml")); track = sys.argv[1]
dkey = {"ieee": "ieee", "baf": "baf"}.get(track, "ulb"); dc = cfg["delay"][dkey]
FP, CR = cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"]; K_LIST = cfg["capacity_K"]; K0 = 0.02
MAIN = ["P0", "P0R", "P0T", "P2", "P2R", "P2T", "P1R", "P3", "P4"]; ABL = ["P4_nocal", "P4_nogate", "P4_static", "P4_naive", "P4_oracle"]
D = prep.build(track, tuple(cfg["splits"])); va, te = D["val"], D["test"]
base = pd.read_csv(f"results/baselines_{track}.csv"); mean_val = base.groupby("model").val_ap.mean().sort_values(ascending=False)
best = mean_val.index[0]; print("best by val AP:", best, mean_val.to_dict(), flush=True)

def stream(scorer, delay_units):
    z = np.load(f"results/scores/{track}__{scorer}__s0.npz")
    return P.Stream(z["val"], va["y"], va["t"], va["amt"], z["test"], te["y"], te["t"], te["amt"], dc["window_seconds"], delay_units * dc["unit_seconds"])

def tau0_of(st, fp, K):
    idx, y = st.matured(0); return P.two_thresholds(st.s[idx], y, st.a[idx], fp, CR, K) if y.sum() >= P.MIN_POS else (np.inf, np.inf)

rows, wins = [], {}
def run(scorer, dl, K, pols, fp=FP, cr=CR, st=None, cache=None, tag="main"):
    st = st or stream(scorer, dl); cache = {} if cache is None else cache; t0 = tau0_of(st, fp, K); out = {}
    for pol in pols:
        act, cold = P.run_policy(st, pol, K, fp, cr, t0, cal_cache=cache)
        r, ws = P.summarize(act, te["y"], te["amt"], st.win, st.nw, K, fp, cr)
        rows.append(dict(track=track, scorer=scorer, delay=dl, K=K, fp_frac=fp, review_cost=cr, policy=pol, cold_windows=cold, n_windows=st.nw, tag=tag, **r)); out[pol] = ws
    return out

# 1) main grid: every scorer (seed 0), every delay, every K, main policies + ablations
for scorer in mean_val.index:
    for dl in dc["grid"]:
        st = stream(scorer, dl); cache = {}
        for K in K_LIST:
            w = run(scorer, dl, K, MAIN + ABL, st=st, cache=cache)
            if scorer == best: wins[(dl, K)] = w
        print(track, scorer, dl, "done", flush=True)
pd.DataFrame(rows).to_csv(f"results/decision_main_{track}.csv", index=False)

# 2) headline paired comparisons (best scorer): window-block bootstrap; Holm over K=2% family
rng_reps = cfg["bootstrap_reps"]; comps = []
for (dl, K), w in wins.items():
    for other in ["P2T", "P2R", "P3", "P0T", "P4_oracle", "P4_naive", "P4_nogate", "P4_nocal", "P4_static"]:
        d = w["P4"] - w[other]; nb = len(d); rng = np.random.default_rng(cfg["seed"])
        bs = np.array([d[rng.integers(0, nb, nb)].sum() for _ in range(rng_reps)])
        p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / (rng_reps + 1))
        comps.append(dict(track=track, scorer=best, delay=dl, K=K, a="P4", b=other, diff=float(d.sum()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), p=float(p), n_windows=nb))
C = pd.DataFrame(comps); fam = (C.K == K0) & C.b.isin(["P2T", "P2R", "P3", "P0T"])
C["p_holm"] = np.nan; C.loc[fam, "p_holm"] = M.holm(C.loc[fam, "p"].tolist())
C.to_csv(f"results/decision_headline_{track}.csv", index=False)
np.savez_compressed(f"results/decision_windows_{track}.npz", **{f"d{dl}_K{K}_{p}": v for (dl, K), w in wins.items() for p, v in w.items()})

# 3) cost sensitivity (best scorer, mid delay, K0)
mid = dc["grid"][2]; rows_before = len(rows); st = stream(best, mid)
for fp, cr in itertools.product(cfg["cost_grid"]["fp_frac"], cfg["cost_grid"]["review_cost"]):
    run(best, mid, K0, ["P2T", "P2R", "P3", "P4"], fp=fp, cr=cr, st=st, tag="cost_sens")
pd.DataFrame(rows[rows_before:]).to_csv(f"results/cost_sensitivity_{track}.csv", index=False)
print("decision stage complete")
