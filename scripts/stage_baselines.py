"""Train every scorer x seed on every track; save val/test scores. Usage: stage_baselines.py <track> [scorer...]"""
import sys, time, json, pathlib, yaml, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import prep
from src.models import scorers as S
from src.eval import metrics as M
cfg = yaml.safe_load(open("configs/default.yaml"))
track = sys.argv[1]; names = sys.argv[2:] or S.SCORERS
out = pathlib.Path("results/scores"); out.mkdir(parents=True, exist_ok=True)
D = prep.build(track, tuple(cfg["splits"])); tr, va, te = D["train"], D["val"], D["test"]
rows = []
for name in names:
    for seed in ([0] if name in S.DETERMINISTIC else range(cfg["n_seeds"])):
        f = out / f"{track}__{name}__s{seed}.npz"
        t0 = time.time()
        (sv, st), _ = S.fit_predict(name, tr["X"], tr["y"], [va["X"], te["X"]], cfg["seed"] + seed, cfg["threads"])
        np.savez_compressed(f, val=sv.astype("float32"), test=st.astype("float32"))
        r = dict(track=track, model=name, seed=seed, secs=round(time.time() - t0, 1),
                 val_ap=M.ap(va["y"], sv), test_ap=M.ap(te["y"], st), test_auroc=M.auroc(te["y"], st),
                 test_rec_fpr1=M.recall_at_fpr(te["y"], st, .01), test_rec_fpr5=M.recall_at_fpr(te["y"], st, .05),
                 test_p_at_1pct=M.precision_at_k(te["y"], st, .01))
        print(json.dumps(r), flush=True); rows.append(r)
import pandas as pd
pd.DataFrame(rows).to_csv(f"results/baselines_{track}.csv", index=False)
