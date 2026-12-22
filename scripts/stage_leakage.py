"""ULB duplicate-leakage inflation: raw vs exact-dedup vs time-agnostic dedup (same chronological 60/20/20 protocol)."""
import sys, json, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep, ulb
from src.eval import metrics as M
cfg = yaml.safe_load(open("configs/default.yaml")); reps = 300; NB = 20
MODELS = ["lr", "lr_balanced", "rf", "lgbm", "xgb", "catboost", "mlp"]; TR = ["ulb_raw", "ulb_dedup", "ulb_dedup_nt"]
FN = {"ap": M.ap, "auroc": M.auroc, "rec_fpr1": lambda y, s: M.recall_at_fpr(y, s, .01)}

def seedmean_scores(track, model):
    fs = sorted(pathlib.Path("results/scores").glob(f"{track}__{model}__s*.npz")); return [np.load(f)["test"] for f in fs]

def boot(y, S, fn, seed):
    """Block bootstrap over NB contiguous time blocks; metric = mean over seeds of fn."""
    blocks = np.array_split(np.arange(len(y)), NB); rng = np.random.default_rng(seed); v = []
    for _ in range(reps):
        i = np.concatenate([blocks[j] for j in rng.integers(0, NB, NB)])
        if y[i].sum() == 0 or y[i].sum() == len(i): v.append(np.nan); continue
        v.append(np.mean([fn(y[i], s[i]) for s in S]))
    return np.array(v)


def one_model(m):
    data = {t: prep.build(t) for t in TR}; rows = []; B = {}
    for t in TR:
        y = data[t]["test"]["y"]; S = seedmean_scores(t, m)
        B[t] = {k: boot(y, S, f, 7) for k, f in FN.items()}
        for k, f in FN.items():
            pt = float(np.mean([f(y, s) for s in S]))
            rows.append(dict(model=m, track=t, metric=k, value=pt, lo=float(np.nanquantile(B[t][k], .025)), hi=float(np.nanquantile(B[t][k], .975)),
                             n_test=len(y), n_fraud=int(y.sum()), n_seeds=len(S)))
    val = lambda t, k: [r["value"] for r in rows if r["track"] == t and r["metric"] == k][0]
    for other in ["ulb_dedup", "ulb_dedup_nt"]:
        for k in FN:
            d = B["ulb_raw"][k] - B[other][k]; d = d[np.isfinite(d)]    # independent resampling of the two (different) test sets
            rows.append(dict(model=m, track=f"inflation_raw_minus_{other}", metric=k, value=val("ulb_raw", k) - val(other, k), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)), n_test=np.nan, n_fraud=np.nan, n_seeds=np.nan))
    return rows

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(len(MODELS)) as ex: rows = [r for rs in ex.map(one_model, MODELS) for r in rs]
    pd.DataFrame(rows).to_csv("results/leakage_inflation_ulb.csv", index=False)

    # twin analysis on the raw 60/20/20 split: test rows identical (ex-Time) to a train row
    raw = ulb.load(); parts, cut = ulb.splits(raw)
    key = lambda d: list(map(tuple, d.drop(columns=["Time", "Class"]).round(8).values.tolist()))
    tr_keys = set(key(parts["train"])); tw = np.array([k in tr_keys for k in key(parts["test"])]); yt = parts["test"]["Class"].to_numpy()
    raw_nt = ulb.load(dedup=True, ignore_time=True); pn, cn = ulb.splits(raw_nt)
    orig, _ = ulb.splits(raw, (0.6, 0.1, 0.3))
    out = dict(raw_test_rows=len(yt), test_rows_with_train_twin=int(tw.sum()), frauds_with_train_twin=int(yt[tw].sum()), frauds_total_test=int(yt.sum()),
               rows_dropped_ignore_time_dedup=int(len(raw) - len(raw_nt)), fraud_dropped_ignore_time_dedup=int(raw.Class.sum() - raw_nt.Class.sum()),
               split_comparison={"original_60_10_30": {k: dict(n=len(v), fraud=int(v.Class.sum())) for k, v in orig.items()},
                                 "adopted_60_20_20": {k: dict(n=len(v), fraud=int(v.Class.sum())) for k, v in parts.items()},
                                 "adopted_60_20_20_dedup_nt": {k: dict(n=len(v), fraud=int(v.Class.sum())) for k, v in pn.items()}})
    pathlib.Path("results/ulb_twin_and_split_log.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
    r = pd.DataFrame(rows); print(r[(r.metric == "ap") & r.track.str.startswith("inflation")].round(4).to_string())
