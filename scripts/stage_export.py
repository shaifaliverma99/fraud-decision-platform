"""Export serving artifacts for the IEEE-CIS best scorer: model, preprocessor, policy state, curves, samples, model card."""
import sys, json, pathlib, hashlib, datetime, yaml, joblib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sklearn.metrics import roc_curve, precision_recall_curve
from src.data import prep, ieee
from src.decision import policies as P
from src.models import scorers as S
from src.eval import metrics as M
cfg = yaml.safe_load(open("configs/default.yaml")); track = "ieee"; dc = cfg["delay"]["ieee"]; FP, CR, K = cfg["cost"]["fp_frac"], cfg["cost"]["review_cost"], 0.02
D = prep.build(track, tuple(cfg["splits"])); tr, va, te = D["train"], D["val"], D["test"]
best = pd.read_csv(f"results/baselines_{track}.csv").groupby("model").val_ap.mean().idxmax(); assert best in ("lgbm", "xgb", "catboost", "rf", "lgbm_weighted"), best
(sv, st), model = S.fit_predict(best, tr["X"], tr["y"], [va["X"], te["X"]], cfg["seed"], cfg["threads"])
mid = 14; stream = P.Stream(sv, va["y"], va["t"], va["amt"], st, te["y"], te["t"], te["amt"], dc["window_seconds"], mid * dc["unit_seconds"])
state = P.calibrate_state(stream, stream.nw, 0)       # state "now" = end of test period, matured labels only (delay 14 d)
idx, yy = stream.matured(stream.nw); p_pool = P.apply_cal(state, stream.s[idx])
p_cap = float(np.quantile(p_pool, 1 - K)); tau0 = P.two_thresholds(stream.s[idx], yy, stream.a[idx], FP, CR, K)
pol = dict(iso=state["iso"], q=state["q"], p_cap=p_cap, fp_frac=FP, review_cost=CR, K=K, delay_days=mid, matured_n=int(len(idx)), matured_frauds=int(yy.sum()), tau_raw=tau0)
out = pathlib.Path("models"); out.mkdir(exist_ok=True)
joblib.dump(model, out / "model.joblib"); joblib.dump(D["pre"], out / "preprocessor.joblib"); joblib.dump(pol, out / "policy_state.joblib")
np.save(out / "ref_scores.npy", sv.astype("float32"))
# feature metadata for the sandbox: top features by gain
imp = pd.Series(model.booster_.feature_importance("gain") if hasattr(model, "booster_") else model.feature_importances_, index=D["features"]).sort_values(ascending=False)
meta = dict(features=D["features"], medians={k: float(v) for k, v in D["pre"].med.items()}, categorical=D["pre"].cat, cat_levels={c: list(m) for c, m in D["pre"].maps.items()},
            top_features=imp.index[:12].tolist(), amount_feature=ieee.AMT)
json.dump(meta, open(out / "feature_meta.json", "w")); json.dump(meta["top_features"], open("app/static/top_features.json", "w"))
# samples with true labels (for the sandbox / delay simulation); real test rows, includes frauds
rng = np.random.default_rng(0); fr = np.where(te["y"] == 1)[0]; lg = np.where(te["y"] == 0)[0]
pick = np.concatenate([rng.choice(fr, 15, replace=False), rng.choice(lg, 35, replace=False)]); raw = ieee.load()
tpart, _ = ieee.splits(raw); tdf = tpart["test"].reset_index(drop=True)
json.dump([dict(sample_id=int(i), true_label=int(te["y"][i]), amount=float(te["amt"][i]), features={k: (None if pd.isna(v) else (v if isinstance(v, str) else float(v))) for k, v in tdf.iloc[i].drop(["isFraud", "TransactionDT"]).items()}) for i in pick], open(out / "samples.json", "w"))
# curves + confusion for best scorer
curves = {}
for m in ["lgbm", "xgb", "catboost", "rf", "mlp", "lr"]:
    s = np.load(f"results/scores/{track}__{m}__s0.npz")["test"]; f, t, _ = roc_curve(te["y"], s); pr, rc, _ = precision_recall_curve(te["y"], s); sub = lambda a: a[np.linspace(0, len(a) - 1, min(len(a), 300)).astype(int)].tolist()
    curves[m] = dict(fpr=sub(f), tpr=sub(t), precision=sub(pr), recall=sub(rc), ap=M.ap(te["y"], s), auroc=M.auroc(te["y"], s))
act, _ = P.run_policy(stream, "P4", K, FP, CR, tau0); y = te["y"]
conf = {k: int(((act == a) & (y == l)).sum()) for k, (a, l) in {"approve_legit": (0, 0), "approve_fraud": (0, 1), "review_legit": (1, 0), "review_fraud": (1, 1), "block_legit": (2, 0), "block_fraud": (2, 1)}.items()}
json.dump(dict(curves=curves, p4_confusion=conf, scorer=best), open("results/curves_ieee.json", "w"))
card = dict(model=best, dataset="IEEE-CIS (OpenML 46858 mirror)", trained_on="first 60% by TransactionDT", n_train=int(len(tr["y"])), n_val=int(len(va["y"])), n_test=int(len(te["y"])),
            test_ap=M.ap(y, st), test_auroc=M.auroc(y, st), test_recall_at_1pct_fpr=M.recall_at_fpr(y, st, .01), hyperparameters="fixed defaults, no tuning (see src/models/scorers.py)",
            decision_policy=dict(name="P4 delay-aware cost/capacity-calibrated", fp_frac=FP, review_cost=CR, capacity_K=K, label_delay_days=mid, calibrator="isotonic on matured labels", conformal_alpha=cfg["conformal_alpha"], matured_pool=pol["matured_n"], matured_frauds=pol["matured_frauds"]),
            intended_use="research/education demonstration; NOT validated for production decisions", limitations=["public anonymised benchmark data (OpenML mirror of the Kaggle IEEE-CIS train set), not the deployer's own transactions", "BAF was evaluated separately in the paper (not with this served model); the served model is IEEE-CIS only, and BAF subgroup gaps are descriptive only", "costs are assumed, not observed", "delay simulated"],
            artifact_sha256={f: hashlib.sha256(open(out / f, "rb").read()).hexdigest() for f in ("model.joblib", "preprocessor.joblib", "policy_state.joblib")},
            generated=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), seed=cfg["seed"])
json.dump(card, open(out / "model_card.json", "w"), indent=2); print(json.dumps(card, indent=2)[:900])
