"""Post-hoc balanced accuracy with time-block bootstrap (Amendment A9). Usage: stage_balacc.py"""
import sys, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep
from sklearn.metrics import roc_curve
cfg = yaml.safe_load(open("configs/default.yaml")); rows = []
def bacc(y, pred):
    p, n = (y == 1), (y == 0); return 0.5 * (pred[p].mean() + (~pred[n]).mean())
for track in ["ieee", "ulb_dedup_nt"]:
    dc = cfg["delay"]["ieee" if track == "ieee" else "ulb"]; D = prep.build(track, tuple(cfg["splits"])); yv, yt = D["val"]["y"], D["test"]["y"]
    win = ((D["test"]["t"] - D["test"]["t"].min()) // dc["window_seconds"]).astype(int); blocks = [np.where(win == w)[0] for w in np.unique(win)]
    for sc, seeds in [("lgbm", (0, 1, 2)), ("lr_balanced", (0,))]:
        preds = []
        for s in seeds:
            z = np.load(f"results/scores/{track}__{sc}__s{s}.npz"); fpr, tpr, th = roc_curve(yv, z["val"]); t = th[np.argmax(tpr - fpr)]; preds.append(z["test"] >= t)
        f = lambda idx: np.mean([bacc(yt[idx], p[idx]) for p in preds]); pt = f(np.arange(len(yt)))
        rng = np.random.default_rng(cfg["seed"]); nb = len(blocks); bs = []
        for _ in range(cfg["bootstrap_reps"]):
            idx = np.concatenate([blocks[i] for i in rng.integers(0, nb, nb)])
            if yt[idx].sum() and (yt[idx] == 0).sum(): bs.append(f(idx))
        rows.append(dict(track=track, scorer=sc, n_seeds=len(seeds), bal_acc=pt, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n_blocks=nb, n_fraud=int(yt.sum())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/balanced_accuracy.csv", index=False)
