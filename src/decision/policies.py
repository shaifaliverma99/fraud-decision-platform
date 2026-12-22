"""Delay-aware decision policies over a time-ordered stream.
Actions: 0 AUTO_APPROVE, 1 MANUAL_REVIEW, 2 AUTO_BLOCK.
Cost model per row (a = amount, y = fraud): approve: y*a | block: (1-y)*fp*a | review: c_R (label resolved).
Decision time for every row in window w is the window start T_w; only labels with t_i + delay <= T_w are used."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

APPROVE, REVIEW, BLOCK = 0, 1, 2
MIN_POS = 20      # cold-start rule: fewer matured frauds than this -> fall back to the static policy state

def best_threshold(s, y, a, fp):
    """Block iff score >= tau, tau minimising cost on (s,y,a). Cuts only between distinct scores."""
    if len(s) == 0: return np.inf
    o = np.argsort(-s, kind="stable"); s, y, a = s[o], y[o], a[o]
    cost = np.concatenate([[0.0], np.cumsum((1 - y) * fp * a)]) + (np.sum(y * a) - np.concatenate([[0.0], np.cumsum(y * a)]))
    valid = np.concatenate([[True], s[:-1] > s[1:], [True]])      # position m = number blocked
    cost = np.where(valid, cost, np.inf); m = int(np.argmin(cost))
    return np.inf if m == 0 else float(s[m - 1])

def row_cost(act, y, a, fp, cr):
    return np.where(act == APPROVE, y * a, np.where(act == BLOCK, (1 - y) * fp * a, cr))

def two_thresholds(s, y, a, fp, cr, cap_frac):
    """Cost-optimal (tau_review, tau_block) on labelled data using RAW scores, with review band size <= cap_frac * n
    (capacity-aware: v1 of this baseline ignored capacity and was a strawman). approve s<tr, review tr<=s<tb, block s>=tb."""
    import pandas as pd
    n = len(s)
    if n == 0: return np.inf, np.inf
    o = np.argsort(-s, kind="stable"); s, y, a = s[o], y[o], a[o]; m = np.arange(n + 1); cap = max(0, int(cap_frac * n))
    Fb = np.concatenate([[0.0], np.cumsum((1 - y) * fp * a)]); Y = np.concatenate([[0.0], np.cumsum(y * a)])
    valid = np.concatenate([[True], s[:-1] > s[1:], [True]])
    g = np.where(valid, Fb - cr * m, np.inf); h = np.where(valid, cr * m - Y, np.inf)
    gmin = pd.Series(g).rolling(cap + 1, min_periods=1).min().to_numpy()          # min over mb in [mr-cap, mr]
    mr = int(np.argmin(gmin + h)); lo = max(0, mr - cap); mb = lo + int(np.argmin(g[lo:mr + 1]))
    return (np.inf if mr == 0 else float(s[mr - 1])), (np.inf if mb == 0 else float(s[mb - 1]))

class Stream:
    """val rows then test rows, time-ordered; windows are over the test period."""
    def __init__(self, sv, yv, tv, av, st, yt, tt, at, window, delay):
        self.s = np.concatenate([sv, st]); self.y = np.concatenate([yv, yt]); self.t = np.concatenate([tv, tt]).astype(float)
        self.a = np.concatenate([av, at]).astype(float); self.nv = len(sv); self.delay = float(delay)
        self.t0 = float(tt.min()); self.win = ((tt - self.t0) // window).astype(int); self.W = window
        self.nw = int(self.win.max()) + 1; self.widx = [np.where(self.win == w)[0] for w in range(self.nw)]

    def matured(self, w, delay=None, naive=False):
        d = self.delay if delay is None else delay; T = self.t0 + w * self.W
        if naive:   # BUG-MODEL ablation: everything already seen is in the pool; unmatured labels read as 0
            n = np.searchsorted(self.t, T, side="left"); y = np.where(self.t[:n] + d <= T, self.y[:n], 0)
            return np.arange(n), y
        n = np.searchsorted(self.t, T - d, side="right"); return np.arange(n), self.y[:n]

def calibrate_state(st, w, seed, delay=None, naive=False, alpha=0.1):
    """Isotonic calibrator (70% of matured pool) + class-conditional split-conformal quantiles (30%)."""
    idx, y = st.matured(w, delay, naive)
    if len(idx) < 200 or y.sum() < MIN_POS: return None
    rng = np.random.default_rng(seed * 100003 + w); perm = rng.permutation(len(idx)); k = int(0.7 * len(idx))
    fi, ci = perm[:k], perm[k:]
    if y[fi].sum() < 5 or y[ci].sum() < 3: return None
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip", increasing=True).fit(st.s[idx][fi], y[fi])
    pc = iso.predict(st.s[idx][ci]); q = {}
    for c in (0, 1):
        sc = np.sort(1 - (pc if c == 1 else 1 - pc)[y[ci] == c]); n = len(sc)
        q[c] = float(sc[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]) if n >= 5 else 1.0
    return dict(iso=iso, q=q)

def apply_cal(state, s):
    return np.clip(state["iso"].predict(s), 0, 1) + 1e-9 * s     # tie-break keeps score order inside isotonic plateaus

def uncertain(state, p):
    """Conformal prediction set: class c is in the set iff 1 - p_c <= q_c. Uncertain = set size 0 or 2."""
    in1 = (1 - p) <= state["q"][1]; in0 = p <= state["q"][0]
    return ~(in1 ^ in0)

def review_queue(prio, capacity, mask=None):
    """Indices (into prio) of up to `capacity` highest-priority rows among mask."""
    cand = np.where(mask)[0] if mask is not None else np.arange(len(prio))
    if capacity <= 0 or len(cand) == 0: return np.array([], int)
    return cand[np.argsort(-prio[cand], kind="stable")[:capacity]]

def _p4_state(st, policy, w, seed, alpha, cache):
    """Calibration state for P4 variants. None => cold start. Cached per (variant-kind, window)."""
    kind = {"P4_oracle": "oracle", "P4_naive": "naive", "P4_static": "static", "P4_nocal": "nocal"}.get(policy, "std")
    key = (kind, 0 if kind == "static" else w)
    if cache is not None and key in cache: return cache[key]
    if policy == "P4_nocal":                                     # no calibrator: only the matured-count cold-start rule
        idx, y = st.matured(w); out = {} if y.sum() >= MIN_POS else None
    else:
        out = calibrate_state(st, key[1], seed, delay=0.0 if kind == "oracle" else None, naive=(kind == "naive"), alpha=alpha)
    if cache is not None: cache[key] = out
    return out

def run_policy(st, policy, K, fp, cr, tau0, seed=0, alpha=0.1, cal_cache=None):
    """Returns (actions over test rows, n_cold_windows). tau0 = (tau_review, tau_block): static state tuned on labels matured at deployment."""
    ntest = len(st.s) - st.nv; act = np.zeros(ntest, int); cold = 0
    for w in range(st.nw):
        wi = st.widx[w]; s = st.s[st.nv + wi]; a = st.a[st.nv + wi]; R = int(K * len(wi)); A = np.zeros(len(wi), int)
        if policy in ("P0T", "P2T"):
            if policy == "P2T":
                idx, y = st.matured(w); ok = y.sum() >= MIN_POS; cold += int(not ok)
            tr, tb = two_thresholds(st.s[idx], y, st.a[idx], fp, cr, K) if (policy == "P2T" and ok) else tau0
            A[s >= tb] = BLOCK; band = np.where((s >= tr) & (s < tb))[0]
            A[band[review_queue(s[band], R)]] = REVIEW
        if policy in ("P0", "P0R"):
            tau = tau0[1]
        elif policy in ("P2", "P2R", "P1R"):
            d = 0.0 if policy == "P1R" else None; idx, y = st.matured(w, d)
            tau = best_threshold(st.s[idx], y, st.a[idx], fp) if y.sum() >= MIN_POS else tau0[1]
            cold += int(y.sum() < MIN_POS)
        if policy in ("P0", "P2"):
            A[s >= tau] = BLOCK
        elif policy in ("P0R", "P2R", "P1R"):
            A[s >= tau] = BLOCK; q = review_queue(s, R, A != BLOCK); A[q] = REVIEW
        elif policy == "P3":
            A[review_queue(s, R)] = REVIEW
        elif policy.startswith("P4"):
            stt = _p4_state(st, policy, w, seed, alpha, cal_cache)
            if stt is None:                                        # cold start -> static P0R behaviour
                cold += 1; A[s >= tau0[1]] = BLOCK; A[review_queue(s, R, A != BLOCK)] = REVIEW
            else:
                p = np.clip(s, 0, 1) if policy == "P4_nocal" else apply_cal(stt, s)
                c_app, c_blk = p * a, (1 - p) * fp * a; ben = np.minimum(c_app, c_blk) - cr
                A[:] = np.where(c_blk < c_app, BLOCK, APPROVE)
                unc = uncertain(stt, p) if policy not in ("P4_nogate", "P4_nocal") else np.zeros(len(p), bool)
                A[review_queue(ben + unc * 1e12, R, ben > 0)] = REVIEW   # uncertain rows first, then by benefit
        act[wi] = A
    return act, cold

def summarize(act, y, a, win, nw, K, fp, cr):
    base = y * a; cost = row_cost(act, y, a, fp, cr); sav = base - cost
    wsav = np.bincount(win, weights=sav, minlength=nw)
    rev, blk = act == REVIEW, act == BLOCK; alerts = rev | blk; caught = (alerts & (y == 1)).sum()
    cap = sum(int(K * (win == w).sum()) for w in range(nw))
    return dict(net_savings=float(sav.sum()), baseline_loss=float(base.sum()), review_n=int(rev.sum()), block_n=int(blk.sum()),
                frauds=int(y.sum()), fraud_caught=int(caught), fraud_blocked=int((blk & (y == 1)).sum()),
                alerts_per_true_fraud=float(alerts.sum() / caught) if caught else float("nan"),
                queue_utilization=float(rev.sum() / cap) if cap else float("nan"),
                legit_blocked=int((blk & (y == 0)).sum())), wsav
