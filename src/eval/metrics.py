import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, brier_score_loss

def ap(y, s): return float(average_precision_score(y, s))
def auroc(y, s): return float(roc_auc_score(y, s))

def recall_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[np.searchsorted(fpr, fpr_target, side="right") - 1])

def precision_at_k(y, s, k_frac):
    k = max(1, int(round(k_frac * len(y))))
    return float(np.asarray(y)[np.argsort(-s, kind="stable")[:k]].mean())

def ece(y, p, bins=15):
    y, p = np.asarray(y), np.asarray(p)
    b = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for i in range(bins):
        m = b == i
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)

def brier(y, p): return float(brier_score_loss(y, p))

def reliability(y, p, bins=10):
    """Equal-mass bins (equal-width is empty for rare events)."""
    o = np.argsort(p); out = []
    for ch in np.array_split(o, bins):
        out.append((float(np.mean(p[ch])), float(np.mean(np.asarray(y)[ch]))))
    return out

def psi(ref, cur, bins=10, eps=1e-6):
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    r = np.histogram(ref, qs)[0] / len(ref) + eps; c = np.histogram(cur, qs)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))

def block_bootstrap_ci(metric_fn, n_blocks_idx, reps=1000, seed=0, alpha=0.05):
    """n_blocks_idx: list of index arrays (one per time block). Resamples blocks with replacement."""
    rng = np.random.default_rng(seed); nb = len(n_blocks_idx); vals = []
    for _ in range(reps):
        pick = rng.integers(0, nb, nb)
        vals.append(metric_fn(np.concatenate([n_blocks_idx[i] for i in pick])))
    v = np.array(vals); return float(np.nanmean(v)), float(np.nanquantile(v, alpha / 2)), float(np.nanquantile(v, 1 - alpha / 2))

def paired_block_bootstrap(metric_fn, blocks, reps=1000, seed=0):
    """metric_fn(idx)->(a,b); returns mean diff a-b, 95% CI, two-sided bootstrap p (resampling whole time blocks)."""
    rng = np.random.default_rng(seed); nb = len(blocks); d = []
    for _ in range(reps):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, nb, nb)])
        a, b = metric_fn(idx); d.append(a - b)
    d = np.array(d); d = d[np.isfinite(d)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean()); p = min(1.0, max(p, 1 / (len(d) + 1)))
    return dict(diff=float(d.mean()), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)), p=float(p))

def holm(pvals):
    o = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * pvals[i]); adj[i] = min(1.0, run)
    return adj.tolist()
