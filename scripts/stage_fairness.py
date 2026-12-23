"""BAF subgroup analysis (PREREG A10; descriptive, no hypothesis test). Usage: stage_fairness.py
(a) score threshold fixed on validation for 5% overall FPR, applied to test: per-group TPR/FPR, min/max FPR ratio;
(b) decision layer at K=2%, mid delay: per-group share of legit applicants alerted (review|block) and frauds caught, P2T vs P4.
Intervals: bootstrap over decision batches (windows)."""
import sys, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep, baf
from src.decision import policies as P
cfg = yaml.safe_load(open("configs/default.yaml")); dc = cfg["delay"]["baf"]; FP, CR, K = cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"], 0.02; REPS = cfg["bootstrap_reps"]
D = prep.build("baf", tuple(cfg["splits"])); va, te = D["val"], D["test"]
raw = baf.splits(baf.load())[0]["test"]; assert len(raw) == len(te["y"]) and (raw[baf.LABEL].to_numpy() == te["y"]).all(), "row order mismatch"
best = pd.read_csv("results/baselines_baf.csv").groupby("model").val_ap.mean().sort_values(ascending=False).index[0]; print("primary scorer:", best)
z = np.load(f"results/scores/baf__{best}__s0.npz"); sv, st_ = z["val"], z["test"]; y = te["y"]
thr = np.quantile(sv[va["y"] == 0], 0.95); flag = st_ >= thr; print("val threshold for 5% FPR:", thr, "| test overall FPR", flag[y == 0].mean().round(4), "TPR", flag[y == 1].mean().round(4))
win = ((te["t"] - te["t"].min()) // dc["window_seconds"]).astype(int); nw = win.max() + 1
groups = {"age": np.where(raw.customer_age.to_numpy() >= 50, "age>=50", "age<50"), "income": np.where(raw.income.to_numpy() >= 0.5, "income>=0.5", "income<0.5"), "employment": raw.employment_status.astype(str).to_numpy()}
groups["employment"] = np.where(pd.Series(groups["employment"]).map(pd.Series(groups["employment"]).value_counts()).to_numpy() >= 1000, groups["employment"], "other(<1000)")
st = P.Stream(sv, va["y"], va["t"], va["amt"], st_, y, te["t"], te["amt"], dc["window_seconds"], dc["grid"][1] * dc["unit_seconds"])
t0 = P.two_thresholds(*(lambda i, yy: (st.s[i], yy, st.a[i]))(*st.matured(0)), FP, CR, K) if st.matured(0)[1].sum() >= P.MIN_POS else (np.inf, np.inf); cache = {}
alert = {"score@5%FPR": flag}
for pol in ("P2T", "P4"):
    act, _ = P.run_policy(st, pol, K, FP, CR, t0, cal_cache=cache); alert[pol] = (act == P.REVIEW) | (act == P.BLOCK)
rng = np.random.default_rng(cfg["seed"]); picks = [rng.integers(0, nw, nw) for _ in range(REPS)]; rows = []
def per_win(mask, a, cond):   # counts per window of (a & mask) among cond
    return np.bincount(win[cond & mask], weights=a[cond & mask], minlength=nw), np.bincount(win[cond & mask], minlength=nw)
for attr, g in groups.items():
    for meth, a in alert.items():
        for k, ix in (("tpr", 1), ("fpr", 0)):
            for grp in sorted(set(g)):
                num, den = per_win(g == grp, a.astype(float), y == ix); pt = num.sum() / den.sum()
                bs = np.array([num[p].sum() / max(den[p].sum(), 1) for p in picks])
                rows.append(dict(attribute=attr, group=grp, method=meth, metric=k, value=pt, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n=int((g == grp).sum()), n_fraud=int(((g == grp) & (y == 1)).sum())))
R = pd.DataFrame(rows); R.to_csv("results/fairness_baf.csv", index=False)
ratio = []
for (attr, meth), s in R[R.metric == "fpr"].groupby(["attribute", "method"]):
    cnt = {}
    for grp in s.group:
        num, den = per_win(groups[attr] == grp, alert[meth].astype(float), y == 0); cnt[grp] = (num, den)
    f = lambda sel: (lambda v: v.min() / v.max())(np.array([cnt[gp][0][sel].sum() / max(cnt[gp][1][sel].sum(), 1) for gp in cnt]))
    full = np.arange(nw); bs = np.array([f(p) for p in picks]); ratio.append(dict(attribute=attr, method=meth, fpr_min_over_max=f(full), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
pd.DataFrame(ratio).to_csv("results/fairness_baf_ratio.csv", index=False); print(pd.DataFrame(ratio).round(3).to_string(index=False))
