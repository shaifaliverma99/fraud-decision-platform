"""Calibration, drift (PSI vs AUPRC decay) and perturbation-evasion stress tests. Usage: stage_analysis.py <track>"""
import sys, json, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from src.data import prep
from src.decision import policies as P
from src.models import scorers as S
from src.eval import metrics as M
cfg = yaml.safe_load(open("configs/default.yaml")); track = sys.argv[1]; dkey = {"ieee": "ieee", "baf": "baf"}.get(track, "ulb"); dc = cfg["delay"][dkey]
D = prep.build(track, tuple(cfg["splits"])); tr, va, te = D["train"], D["val"], D["test"]
base = pd.read_csv(f"results/baselines_{track}.csv"); best = base.groupby("model").val_ap.mean().idxmax()

# ---- calibration: raw vs Platt vs isotonic, fit on val, evaluated on test (all scorers, seed 0)
rows = []; rel = []
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
for m in base.model.unique():
    z = np.load(f"results/scores/{track}__{m}__s0.npz"); sv, st = z["val"], z["test"]
    plat = LogisticRegression(alpha=1e-6).fit(logit(sv)[:, None], va["y"]); iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(sv, va["y"])
    for name, p in (("raw", st), ("platt", plat.predict_proba(logit(st)[:, None])[:, 1]), ("isotonic", iso.predict(st))):
        rows.append(dict(track=track, model=m, calibration=name, ece=M.ece(te["y"], p), brier=M.brier(te["y"], p), ap=M.ap(te["y"], p)))
        if m == best:
            for i, (mp, fr) in enumerate(M.reliability(te["y"], p)): rel.append(dict(track=track, model=m, calibration=name, bin=i, mean_pred=mp, frac_pos=fr))
pd.DataFrame(rows).to_csv(f"results/calibration_{track}.csv", index=False); pd.DataFrame(rel).to_csv(f"results/reliability_{track}.csv", index=False)

# ---- drift: PSI (score & features, vs val reference) and per-window AUPRC for the best scorer
z = np.load(f"results/scores/{track}__{best}__s0.npz"); st = z["test"]; W = dc["window_seconds"] * 2
win = ((te["t"] - te["t"].min()) // W).astype(int); Xr = va["X"]; var = Xr.std(0) > 0; cols = np.where(var)[0]
rng = np.random.default_rng(0); samp = rng.choice(cols, min(60, len(cols)), replace=False)      # feature-PSI over a fixed random 60-feature sample
ref_ap = M.ap(va["y"], z["val"]); d = []
for w in range(win.max() + 1):
    i = np.where(win == w)[0]
    if len(i) < 200 or te["y"][i].sum() < 3: continue
    d.append(dict(track=track, scorer=best, window=w, n=len(i), frauds=int(te["y"][i].sum()), psi_score=M.psi(z["val"], st[i]),
                  psi_feat_mean=float(np.mean([M.psi(Xr[:, c], te["X"][i, c]) for c in samp])), ap=M.ap(te["y"][i], st[i]), ref_ap_val=ref_ap))
dr = pd.DataFrame(d); dr.to_csv(f"results/drift_{track}.csv", index=False)
rho = {k: spearmanr(dr[k], dr["ap"]) for k in ("psi_score", "psi_feat_mean")}
json.dump({k: dict(rho=float(v[0]), p=float(v[1]), n_windows=len(dr)) for k, v in rho.items()}, open(f"results/drift_corr_{track}.json", "w"), indent=2)

if dkey == "baf": print("evasion skipped: BAF has no transaction-amount feature (A10)"); sys.exit(0)
# ---- evasion stress tests (random perturbations of FRAUD rows only; weaker than an adaptive attacker)
(sv, st0), model = S.fit_predict(best, tr["X"], tr["y"], [va["X"], te["X"]], cfg["seed"], cfg["threads"])
amt_col = D["features"].index("TransactionAmt" if dkey == "ieee" else "Amount"); sd = tr["X"].std(0); mid = dc["grid"][2]; ev = []
def decision(st_scores, tag, sigma):
    out = {}
    st_ = P.Stream(sv, va["y"], va["t"], va["amt"], st_scores, te["y"], te["t"], te["amt"], dc["window_seconds"], mid * dc["unit_seconds"])
    idx, y = st_.matured(0); t0 = P.two_thresholds(st_.s[idx], y, st_.a[idx], cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"], 0.02); cache = {}
    for pol in ("P2T", "P3", "P4"):
        act, _ = P.run_policy(st_, pol, 0.02, cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"], t0, cal_cache=cache)
        out[pol] = P.summarize(act, te["y"], te["amt"], st_.win, st_.nw, 0.02, cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"])[0]["net_savings"]
    return out
def record(tag, sigma, Xp):
    s = model.predict_proba(Xp)[:, 1] if hasattr(model, "predict_proba") else None
    ev.append(dict(track=track, scorer=best, attack=tag, strength=sigma, ap=M.ap(te["y"], s), rec_fpr1=M.recall_at_fpr(te["y"], s, .01), **{f"savings_{k}": v for k, v in decision(s, tag, sigma).items()}))
if best in ("mlp", "lr", "lr_balanced", "lr_smote"):
    raise SystemExit("best scorer needs scaler-aware perturbation path (not implemented); rerun with a tree model")
record("none", 0.0, te["X"]); fr = te["y"] == 1; r2 = np.random.default_rng(1)
for sig in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
    Xp = te["X"].copy(); Xp[fr] += (sig * sd * r2.standard_normal((fr.sum(), Xp.shape[1]))).astype("float32"); record("gaussian_noise_sigma_x_trainstd", sig, Xp)
for f in (0.75, 0.5, 0.25):
    Xp = te["X"].copy(); Xp[fr, amt_col] *= f; record("amount_scale", f, Xp)
pd.DataFrame(ev).to_csv(f"results/evasion_{track}.csv", index=False)
print(best, "analysis complete"); print(pd.DataFrame(ev).round(3).to_string())
