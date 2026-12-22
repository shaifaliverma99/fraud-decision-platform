"""Base scorers. Fixed hyperparameters (NO tuning): a stated limitation, applied equally to all models.
All inputs are TrainOnlyPreprocessor outputs (float32, no NaN)."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

class _Std:
    def fit(self, X): self.m, self.s = X.mean(0), X.std(0) + 1e-6; return self
    def __call__(self, X): return np.clip((X - self.m) / self.s, -10, 10).astype("float32")

def _smote_train(X, y, seed, cap=100_000):
    from imblearn.over_sampling import SMOTE
    rng = np.random.default_rng(seed); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    if len(neg) > cap: neg = rng.choice(neg, cap, replace=False)   # SMOTE kNN is O(n^2)-ish; cap negatives (documented)
    idx = np.concatenate([pos, neg]); return SMOTE(random_state=seed, k_neighbors=5).fit_resample(X[idx], y[idx])

def fit_predict(name, Xtr, ytr, Xs, seed, threads=32):
    """Returns list of score arrays (one per matrix in Xs), probability-like in [0,1]."""
    pw = (ytr == 0).sum() / max(1, (ytr == 1).sum())
    if name in ("lr", "lr_balanced", "lr_smote", "mlp"):
        sc = _Std().fit(Xtr); A = sc(Xtr); B = [sc(x) for x in Xs]
    if name == "lr":
        m = LogisticRegression(max_iter=300).fit(A, ytr)
    elif name == "lr_balanced":
        m = LogisticRegression(max_iter=300, class_weight="balanced").fit(A, ytr)
    elif name == "lr_smote":
        a2, y2 = _smote_train(A, ytr, seed); m = LogisticRegression(max_iter=300).fit(a2, y2)
    elif name == "rf":
        m = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=threads, random_state=seed).fit(Xtr, ytr); B = Xs
    elif name == "lgbm":
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, min_child_weight=1.0, reg_lambda=5.0, n_jobs=threads, random_state=seed, verbose=-1).fit(Xtr, ytr); B = Xs
    elif name == "lgbm_weighted":
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, min_child_weight=1.0, reg_lambda=5.0, scale_pos_weight=pw, n_jobs=threads, random_state=seed, verbose=-1).fit(Xtr, ytr); B = Xs
    elif name == "xgb":
        m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.7,
                              tree_method="hist", n_jobs=threads, random_state=seed).fit(Xtr, ytr); B = Xs
    elif name == "catboost":
        m = CatBoostClassifier(iterations=500, learning_rate=0.08, depth=6, random_seed=seed, thread_count=threads, verbose=0).fit(Xtr, ytr); B = Xs
    elif name == "mlp":
        return _mlp(A, ytr, B, seed)
    else:
        raise ValueError(name)
    return [m.predict_proba(b)[:, 1] for b in B], m

def _mlp(A, y, B, seed, epochs=8):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(A, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), generator=g).to(dev)
        for i in range(0, len(perm), 2048):
            b = perm[i:i + 2048]; opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return [torch.sigmoid(net(torch.tensor(b, device=dev)).squeeze(1)).cpu().numpy() for b in B], net

SCORERS = ["lr", "lr_balanced", "lr_smote", "rf", "lgbm", "lgbm_weighted", "xgb", "catboost", "mlp"]
DETERMINISTIC = {"lr", "lr_balanced"}
