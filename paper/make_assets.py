"""Generates paper/figures/*.pdf (vector), paper/tab_*.tex and paper/numbers.tex strictly from results/*. No hand-typed numbers."""
import json, pathlib, sys, yaml, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = pathlib.Path("results"); OUT = pathlib.Path("paper"); (OUT / "figures").mkdir(exist_ok=True)
cfg = yaml.safe_load(open("configs/default.yaml"))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "figure.dpi": 150, "axes.grid": True, "grid.alpha": .25})
C = {"P4": "#2a6fdb", "P2T": "#e08a00", "P2R": "#1f8f5f", "P3": "#c0392b", "P0T": "#7a4fd1", "P4_nocal": "#17a2b8", "P4_nogate": "#8c564b", "P4_static": "#999", "P4_naive": "#e377c2", "P4_oracle": "#000"}
NUM = {}; tex = lambda s: str(s).replace("_", r"\_")
def macro(name, val): NUM[name] = val
def f(x, d=3): return f"{x:.{d}f}"
def money(x): return f"{x:,.0f}"
DS = {"ieee": ("IEEE-CIS", "d", cfg["delay"]["ieee"]), "ulb_dedup_nt": ("ULB (dedup)", "h", cfg["delay"]["ulb"])}

# ---------- data / audit numbers
au = json.load(open(R / "data_audit_ulb.json")); log = json.load(open(R / "ulb_twin_and_split_log.json"))
macro("ulbRows", f"{au['rows']:,}"); macro("ulbSha", au["sha256"][:16]); macro("ulbDupRows", f"{au['exact_duplicate_rows_dropped']:,}"); macro("ulbDupFraud", au["fraud_among_duplicates"])
macro("ulbNtRows", f"{log['rows_dropped_ignore_time_dedup']:,}"); macro("ulbNtFraud", log["fraud_dropped_ignore_time_dedup"]); macro("ulbTwinTest", log["test_rows_with_train_twin"]); macro("ulbTwinFraud", log["frauds_with_train_twin"])
for k, v in log["split_comparison"]["adopted_60_20_20"].items(): macro(f"ulb{k.capitalize()}N", f"{v['n']:,}"); macro(f"ulb{k.capitalize()}F", v["fraud"])
for k, v in log["split_comparison"]["original_60_10_30"].items(): macro(f"ulbOrig{k.capitalize()}F", v["fraud"])
import hashlib
sys.path.insert(0, ".")
from src.data import ieee, common
parts, cut = ieee.splits(ieee.load()); s = common.split_summary(parts, "isFraud")
for k, v in s.items(): macro(f"ieee{k.capitalize()}N", f"{v['n']:,}"); macro(f"ieee{k.capitalize()}F", f"{v['fraud']:,}"); macro(f"ieee{k.capitalize()}Rate", f(100 * v["rate"], 2))
macro("ieeeSha", common.sha256("data/raw/ieee/dataset_46858.pq")[:16]); macro("ieeeTrainEndDay", f(cut["train_end"] / 86400, 1)); macro("ieeeValEndDay", f(cut["val_end"] / 86400, 1))

# ---------- baselines table
def base_table(track):
    d = pd.read_csv(R / f"baselines_{track}.csv"); g = d.groupby("model").agg(ap=("test_ap", "mean"), ap_sd=("test_ap", "std"), auroc=("test_auroc", "mean"), r1=("test_rec_fpr1", "mean"), r5=("test_rec_fpr5", "mean"), p1=("test_p_at_1pct", "mean"), n=("seed", "count")).sort_values("ap", ascending=False)
    return g
lines = [r"\begin{tabular}{llrrrrr}", r"\toprule Dataset & Scorer & AUPRC & (sd) & AUROC & Rec@1\%FPR & seeds \\ \midrule"]
for tr, name in (("ieee", "IEEE-CIS"), ("ulb_dedup_nt", "ULB (dedup)")):
    for m, r in base_table(tr).iterrows(): lines.append(f"{name} & {tex(m)} & {f(r.ap)} & {'--' if np.isnan(r.ap_sd) else f(r.ap_sd)} & {f(r.auroc)} & {f(r.r1)} & {int(r.n)} \\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}"); (OUT / "tab_baselines.tex").write_text("\n".join(lines))
for tr, nm in (("ieee", "Ieee"), ("ulb_dedup_nt", "Ulb")):
    b = base_table(tr); macro(f"best{nm}", tex(b.index[0])); macro(f"best{nm}AP", f(b.ap.iloc[0]))
    v = pd.read_csv(R / f"baselines_{tr}.csv").groupby("model").val_ap.mean().idxmax(); macro(f"bestVal{nm}", tex(v))

# ---------- leakage table + figure
L = pd.read_csv(R / "leakage_inflation_ulb.csv"); infl = L[L.track == "inflation_raw_minus_ulb_dedup_nt"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for a, (k, lab) in zip(ax, (("ap", "AUPRC"), ("auroc", "AUROC"), ("rec_fpr1", "Recall@1%FPR"))):
    d = infl[infl.metric == k].reset_index(drop=True); y = np.arange(len(d))
    a.errorbar(d.value, y, xerr=[d.value - d.lo, d.hi - d.value], fmt="o", color=C["P4"], capsize=2); a.axvline(0, color="k", lw=.8); a.set_yticks(y); a.set_yticklabels(d.model); a.set_xlabel(f"raw $-$ dedup: {lab}")
fig.tight_layout(); fig.savefig(OUT / "figures/fig_leakage.pdf"); plt.close(fig)
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule Scorer & AUPRC raw & AUPRC dedup & $\Delta$AUPRC & 95\% CI & $\Delta$Rec@1\%FPR [CI] \\ \midrule"]
for m in infl.model.unique():
    g = lambda t, k: L[(L.model == m) & (L.track == t) & (L.metric == k)].iloc[0]
    a, b, dd, dr = g("ulb_raw", "ap"), g("ulb_dedup_nt", "ap"), g("inflation_raw_minus_ulb_dedup_nt", "ap"), g("inflation_raw_minus_ulb_dedup_nt", "rec_fpr1")
    lines.append(f"{tex(m)} & {f(a.value)} & {f(b.value)} & {dd.value:+.3f} & [{dd.lo:+.3f}, {dd.hi:+.3f}] & {dr.value:+.3f} [{dr.lo:+.3f}, {dr.hi:+.3f}] \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_leakage.tex").write_text("\n".join(lines))
ia = infl[infl.metric == "ap"]; macro("leakMaxAbsAP", f(ia.value.abs().max())); macro("leakAnyCIexcl0", int(((ia.lo > 0) | (ia.hi < 0)).sum())); macro("leakNModels", len(ia))

# ---------- decision: headline, savings vs delay with window-bootstrap CIs
rng = np.random.default_rng(cfg["seed"]); reps = cfg["bootstrap_reps"]
def level_ci(w):
    nb = len(w); b = np.array([w[rng.integers(0, nb, nb)].sum() for _ in range(reps)]); return w.sum(), np.quantile(b, .025), np.quantile(b, .975)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7)); tabrows = []
for ax, (tr, (nm, unit, dc)) in zip(axs, DS.items()):
    W = np.load(R / f"decision_windows_{tr}.npz"); grid = dc["grid"]
    for pol in ["P4", "P2T", "P2R", "P3", "P0T"]:
        ys = [level_ci(W[f"d{d}_K0.02_{pol}"]) for d in grid]; ax.errorbar(range(len(grid)), [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], label=pol, color=C[pol], marker="o", ms=3, capsize=2, lw=1)
        for d, y in zip(grid, ys): tabrows.append(dict(ds=nm, delay=d, policy=pol, sav=y[0], lo=y[1], hi=y[2]))
    ax.set_xticks(range(len(grid))); ax.set_xticklabels([f"{d}{unit}" for d in grid]); ax.set_xlabel(f"label delay $\\Delta$ ({'days' if unit == 'd' else 'hours'})"); ax.set_ylabel("net savings (currency units)"); ax.set_title(nm)
axs[0].legend(ncol=2, fontsize=6); fig.tight_layout(); fig.savefig(OUT / "figures/fig_savings_delay.pdf"); plt.close(fig)
T = pd.DataFrame(tabrows); T.to_csv(R / "savings_levels_ci.csv", index=False)
lines = [r"\begin{tabular}{llrrr}", r"\toprule Dataset & $\Delta$ & Policy & Net savings & 95\% CI \\ \midrule"]
for nm in T.ds.unique():
    for d in T[T.ds == nm].delay.unique():
        for pol in ["P4", "P2T", "P2R", "P3", "P0T"]:
            r = T[(T.ds == nm) & (T.delay == d) & (T.policy == pol)].iloc[0]; lines.append(f"{nm if pol == 'P4' and d == T[T.ds == nm].delay.iloc[0] else ''} & {d if pol == 'P4' else ''} & {pol} & {money(r.sav)} & [{money(r.lo)}, {money(r.hi)}] \\\\")
        lines.append(r"\addlinespace")
lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}"); (OUT / "tab_savings.tex").write_text("\n".join(lines))

H = pd.concat([pd.read_csv(R / f"decision_headline_{t}.csv").assign(ds=DS[t][0]) for t in DS]); Hk = H[(H.K == 0.02) & H.b.isin(["P2T", "P2R", "P3", "P0T"])]
lines = [r"\begin{tabular}{lrlrrrr}", r"\toprule Dataset & $\Delta$ & P4 $-$ & Diff & 95\% CI & $p$ & $p_{\rm Holm}$ \\ \midrule"]
for _, r in Hk.iterrows(): lines.append(f"{r.ds} & {int(r.delay)} & {r.b} & {money(r['diff'])} & [{money(r.lo)}, {money(r.hi)}] & {r.p:.3f} & {r.p_holm:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_headline.tex").write_text("\n".join(lines))
macro("nFamily", len(Hk) // 2); macro("nHeadline", len(Hk)); macro("nHeadlineSig", int((Hk.p_holm < 0.05).sum()))
for nm, k in (("Ieee", "IEEE-CIS"), ("Ulb", "ULB (dedup)")):
    for b in ("P2T", "P2R", "P3"):
        x = Hk[(Hk.ds == k) & (Hk.b == b)]; macro(f"sig{nm}{b}", int((x.p_holm < .05).sum())); macro(f"n{nm}{b}", len(x)); macro(f"minDiff{nm}{b}", money(x["diff"].min())); macro(f"maxDiff{nm}{b}", money(x["diff"].max()))
# oracle gap (cost of delay): P4 - P4_oracle
O = pd.concat([pd.read_csv(f"results/decision_headline_{t}.csv").assign(ds=DS[t][0]) for t in DS]); O = O[(O.K == 0.02) & (O.b == "P4_oracle")]
lines = [r"\begin{tabular}{lrrr}", r"\toprule Dataset & $\Delta$ & P4 $-$ P4-oracle & 95\% CI \\ \midrule"]
for _, r in O.iterrows(): lines.append(f"{r.ds} & {int(r.delay)} & {money(r['diff'])} & [{money(r.lo)}, {money(r.hi)}] \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_oracle.tex").write_text("\n".join(lines))

# ---------- ablation paired CIs (P4 minus variant; positive = P4 better)
AB = pd.concat([pd.read_csv(R / f"decision_headline_{t}.csv").assign(ds=DS[t][0]) for t in DS]); AB = AB[(AB.K == 0.02) & AB.b.isin(["P4_nogate", "P4_nocal", "P4_static", "P4_naive"])]
lines = [r"\begin{tabular}{llrrr}", r"\toprule Dataset & $\Delta$ & P4 $-$ variant & Diff & 95\% CI \\ \midrule"]
for _, r in AB.iterrows(): lines.append(f"{r.ds} & {int(r.delay)} & {tex(r.b)} & {money(r['diff'])} & [{money(r.lo)}, {money(r.hi)}] \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_ablation_ci.tex").write_text("\n".join(lines))
for k, nm in (("P4_nogate", "NoGate"), ("P4_naive", "Naive")):
    x = AB[(AB.ds == "IEEE-CIS") & (AB.b == k)]; macro(f"abl{nm}IeeeMin", money(x["diff"].min())); macro(f"abl{nm}IeeeMax", money(x["diff"].max()))
x = AB[(AB.ds == "IEEE-CIS") & (AB.b == "P4_naive") & (AB.delay == 30)].iloc[0]; macro("naiveThirtyDiff", money(x["diff"])); macro("naiveThirtyLo", money(x.lo)); macro("naiveThirtyHi", money(x.hi))

for k, nm in (("P4_nogate", "NoGate"), ("P4_nocal", "NoCal"), ("P4_static", "Static"), ("P4_naive", "Naive")):
    for ds, dk in (("IEEE-CIS", "Ieee"), ("ULB (dedup)", "Ulb")):
        x = AB[(AB.ds == ds) & (AB.b == k) & (AB.delay > 0)]; macro(f"excl{nm}{dk}", f"{int(((x.lo > 0) | (x.hi < 0)).sum())}/{len(x)}"); macro(f"pos{nm}{dk}", f"{int((x['diff'] > 0).sum())}/{len(x)}")
O2 = O.copy(); macro("oracleExclIeee", f"{int(((O2[O2.ds == 'IEEE-CIS'].lo > 0) | (O2[O2.ds == 'IEEE-CIS'].hi < 0)).sum())}/3"); macro("oracleMaxIeee", money(O2[O2.ds == "IEEE-CIS"]["diff"].max())); macro("oracleMinIeee", money(O2[(O2.ds == "IEEE-CIS") & (O2.delay > 0)]["diff"].min()))

# ---------- ablations (best scorer, K=2%) and across scorers (mid delay)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7)); abl = ["P4", "P4_nogate", "P4_nocal", "P4_static", "P4_naive", "P4_oracle", "P2T"]
rows_abl = []
for ax, (tr, (nm, unit, dc)) in zip(axs, DS.items()):
    D = pd.read_csv(R / f"decision_main_{tr}.csv"); best = pd.read_csv(R / f"baselines_{tr}.csv").groupby("model").val_ap.mean().idxmax(); B = D[(D.scorer == best) & (D.K == 0.02)]
    for pol in abl:
        v = B[B.policy == pol].sort_values("delay"); ax.plot(range(len(v)), v.net_savings, marker="o", ms=3, label=pol, color=C[pol], lw=1)
        for _, r in v.iterrows(): rows_abl.append(dict(ds=nm, delay=r.delay, policy=pol, sav=r.net_savings, cold=r.cold_windows, nw=r.n_windows))
    ax.set_xticks(range(len(dc["grid"]))); ax.set_xticklabels([f"{d}{unit}" for d in dc["grid"]]); ax.set_title(nm); ax.set_ylabel("net savings"); ax.set_xlabel("label delay")
axs[0].legend(fontsize=6, ncol=2); fig.tight_layout(); fig.savefig(OUT / "figures/fig_ablation.pdf"); plt.close(fig)
A = pd.DataFrame(rows_abl); A.to_csv(R / "ablation_table.csv", index=False)
lines = [r"\begin{tabular}{l" + "r" * 4 + "|" + "r" * 4 + "}", r"\toprule & \multicolumn{4}{c|}{IEEE-CIS ($\Delta$ days)} & \multicolumn{4}{c}{ULB ($\Delta$ hours)} \\"]
gi, gu = DS["ieee"][2]["grid"], DS["ulb_dedup_nt"][2]["grid"]; lines.append("Variant & " + " & ".join(map(str, gi)) + " & " + " & ".join(map(str, gu)) + r" \\ \midrule")
for pol in abl:
    a = A[A.policy == pol]; vi = [money(a[(a.ds == "IEEE-CIS") & (a.delay == d)].sav.iloc[0]) for d in gi]; vu = [money(a[(a.ds == "ULB (dedup)") & (a.delay == d)].sav.iloc[0]) for d in gu]
    lines.append(f"{tex(pol)} & " + " & ".join(vi) + " & " + " & ".join(vu) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_ablation.tex").write_text("\n".join(lines))
cold = A[(A.policy == "P4") & (A.cold > 0)]; macro("p4ColdCells", len(cold))

lines = [r"\begin{tabular}{llrrrrr}", r"\toprule Dataset & Scorer & P0T & P2T & P2R & P4-nocal & P4 \\ \midrule"]; win = {}
for tr, (nm, unit, dc) in DS.items():
    D = pd.read_csv(R / f"decision_main_{tr}.csv"); d = dc["grid"][2]; Dm = D[(D.delay == d) & (D.K == 0.02)]
    for sc in Dm.scorer.unique():
        g = Dm[Dm.scorer == sc].set_index("policy").net_savings; lines.append(f"{nm if sc == Dm.scorer.unique()[0] else ''} & {tex(sc)} & {money(g['P0T'])} & {money(g['P2T'])} & {money(g['P2R'])} & {money(g['P4_nocal'])} & {money(g['P4'])} \\\\")
        win.setdefault(nm, []).append((g["P4"] > g[["P2T", "P2R"]].max(), g["P4"] > g["P4_nocal"]))
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}"); (OUT / "tab_scorers.tex").write_text("\n".join(lines))
for nm, k in (("IEEE-CIS", "Ieee"), ("ULB (dedup)", "Ulb")): macro(f"p4BeatsBaselinesScorers{k}", f"{sum(a for a, _ in win[nm])}/{len(win[nm])}"); macro(f"p4BeatsNocalScorers{k}", f"{sum(b for _, b in win[nm])}/{len(win[nm])}")

# ---------- cost sensitivity
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4)); cs_rows = []
for ax, tr in zip(axs, DS):
    c = pd.read_csv(R / f"cost_sensitivity_{tr}.csv"); p = c.pivot_table(index="fp_frac", columns="review_cost", values="net_savings", aggfunc="first", by=None) if False else None
    d4 = c[c.policy == "P4"].set_index(["fp_frac", "review_cost"]).net_savings; dt = c[c.policy == "P2T"].set_index(["fp_frac", "review_cost"]).net_savings; M = (d4 - dt).unstack()
    im = ax.imshow(M.values, cmap="RdBu", vmin=-abs(M.values).max(), vmax=abs(M.values).max(), aspect="auto"); ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns); ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    ax.set_xlabel("review cost $c_R$"); ax.set_ylabel("friction $f_{FP}$"); ax.set_title(DS[tr][0] + ": P4 $-$ P2T"); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, money(M.values[i, j]), ha="center", va="center", fontsize=6)
    macro(f"costPosFrac{'Ieee' if tr == 'ieee' else 'Ulb'}", f"{(M.values > 0).sum()}/{M.size}")
fig.tight_layout(); fig.savefig(OUT / "figures/fig_cost_sens.pdf"); plt.close(fig)

# ---------- calibration (best scorer) reliability + ECE table
cal = pd.read_csv(R / "calibration_ieee.csv"); rel = pd.read_csv(R / "reliability_ieee.csv"); fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.plot([0, 1], [0, 1], "k--", lw=.7)
for k, col in (("raw", C["P2T"]), ("platt", C["P2R"]), ("isotonic", C["P4"])): r = rel[rel.calibration == k]; ax.plot(r.mean_pred, r.frac_pos, marker="o", ms=3, label=k, color=col, lw=1)
ax.set_xlabel("mean predicted risk"); ax.set_ylabel("observed fraud rate"); ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / "figures/fig_reliability.pdf"); plt.close(fig)
lines = [r"\begin{tabular}{llrrrr}", r"\toprule Dataset & Scorer & ECE raw & ECE Platt & ECE isotonic & Brier raw $\to$ isotonic \\ \midrule"]
for tr, nm in (("ieee", "IEEE-CIS"), ("ulb_dedup_nt", "ULB")):
    c = pd.read_csv(R / f"calibration_{tr}.csv")
    for m in c.model.unique():
        g = c[c.model == m].set_index("calibration"); lines.append(f"{nm if m == c.model.unique()[0] else ''} & {tex(m)} & {g.ece['raw']:.4f} & {g.ece['platt']:.4f} & {g.ece['isotonic']:.4f} & {g.brier['raw']:.4f}$\\to${g.brier['isotonic']:.4f} \\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}"); (OUT / "tab_calibration.tex").write_text("\n".join(lines))

# ---------- drift + evasion
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
for tr, nm in (("ieee", "IEEE-CIS"), ("ulb_dedup_nt", "ULB")):
    d = pd.read_csv(R / f"drift_{tr}.csv"); j = json.load(open(R / f"drift_corr_{tr}.json")); k = "Ieee" if tr == "ieee" else "Ulb"
    macro(f"rhoScore{k}", f"{j['psi_score']['rho']:+.2f}"); macro(f"pScore{k}", f"{j['psi_score']['p']:.2f}"); macro(f"rhoFeat{k}", f"{j['psi_feat_mean']['rho']:+.2f}"); macro(f"nWin{k}", j["psi_score"]["n_windows"]); macro(f"maxPsi{k}", f(d.psi_score.max(), 3)); macro(f"maxPsiFeat{k}", f(d.psi_feat_mean.max(), 3))
ax = axs[0]; d = pd.read_csv(R / "drift_ieee.csv"); ax.plot(d.window, d.psi_score, color=C["P4"], label="score PSI"); ax.plot(d.window, d.psi_feat_mean, color=C["P2T"], label="mean feature PSI"); ax.axhline(.25, color="k", ls=":", lw=.7); ax.set_xlabel("2-day window (test period)"); ax.set_ylabel("PSI"); a2 = ax.twinx(); a2.plot(d.window, d.ap, color=C["P3"], label="AUPRC"); a2.set_ylabel("window AUPRC"); a2.grid(False); ax.set_title("IEEE-CIS"); ax.legend(fontsize=6, loc="upper left")
ax = axs[1]; E = pd.read_csv(R / "evasion_ieee.csv"); g = E[E.attack.str.startswith("gaussian")]; ax.plot(g.strength, g.ap, marker="o", ms=3, color=C["P4"], label="AUPRC"); ax.plot(g.strength, g.rec_fpr1, marker="s", ms=3, color=C["P2T"], label="Recall@1%FPR"); ax.set_xlabel("noise $\\sigma$ (x train std) on fraud rows"); ax.set_title("IEEE-CIS evasion"); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "figures/fig_drift_evasion.pdf"); plt.close(fig)
lines = [r"\begin{tabular}{llrrrrr}", r"\toprule Dataset & Perturbation & AUPRC & Rec@1\%FPR & P4 savings & P2T savings & P3 savings \\ \midrule"]
for tr, nm in (("ieee", "IEEE-CIS"), ("ulb_dedup_nt", "ULB")):
    E = pd.read_csv(R / f"evasion_{tr}.csv")
    for _, r in E.iterrows(): lines.append(f"{nm if _ == 0 else ''} & {'none' if r.attack == 'none' else ('noise ' if r.attack.startswith('gauss') else 'amount$\\times$') + str(r.strength)} & {f(r.ap)} & {f(r.rec_fpr1)} & {money(r.savings_P4)} & {money(r.savings_P2T)} & {money(r.savings_P3)} \\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}"); (OUT / "tab_evasion.tex").write_text("\n".join(lines))

# ---------- robustness / calibration macros
for tr, k in (("ieee", "Ieee"), ("ulb_dedup_nt", "Ulb")):
    E = pd.read_csv(R / f"evasion_{tr}.csv"); macro(f"evP4gtP2T{k}", f"{int((E.savings_P4 > E.savings_P2T).sum())}/{len(E)}"); macro(f"evP4gtP3{k}", f"{int((E.savings_P4 > E.savings_P3).sum())}/{len(E)}")
E = pd.read_csv(R / "evasion_ieee.csv"); a = E[E.attack == "amount_scale"].set_index("strength"); macro("evAmtQuarterAP", f(a.ap[0.25])); macro("evNoneAP", f(E[E.attack == "none"].ap.iloc[0])); macro("evNoiseSmallAP", f(E[(E.attack.str.startswith("gauss")) & (E.strength == 0.1)].ap.iloc[0]))
cal = pd.read_csv(R / "calibration_ieee.csv").set_index(["model", "calibration"])
for m, nm in (("lgbm", "Lgbm"), ("lr_balanced", "LrBal"), ("lr_smote", "LrSmote"), ("lgbm_weighted", "LgbmW")):
    macro(f"eceRaw{nm}", f"{cal.ece[(m, 'raw')]:.4f}"); macro(f"eceIso{nm}", f"{cal.ece[(m, 'isotonic')]:.4f}"); macro(f"apRaw{nm}", f(cal.ap[(m, 'raw')])); macro(f"apIso{nm}", f(cal.ap[(m, 'isotonic')]))

# ---------- operational numbers (best scorer, K=2%, mid delay): alerts per true fraud, utilisation
for tr, k in (("ieee", "Ieee"), ("ulb_dedup_nt", "Ulb")):
    D = pd.read_csv(R / f"decision_main_{tr}.csv"); best = pd.read_csv(R / f"baselines_{tr}.csv").groupby("model").val_ap.mean().idxmax(); mid = DS[tr][2]["grid"][2]
    B = D[(D.scorer == best) & (D.K == 0.02) & (D.delay == mid)].set_index("policy")
    for p in ("P4", "P2T", "P2R", "P3"): macro(f"apf{k}{p}", f(B.alerts_per_true_fraud[p], 1)); macro(f"util{k}{p}", f(100 * B.queue_utilization[p], 0)); macro(f"caught{k}{p}", f"{int(B.fraud_caught[p])}")
    macro(f"frauds{k}", int(B.frauds["P4"]))

# ---------- architecture figure
fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.axis("off"); boxes = [("Client /\nDashboard", .02), ("FastAPI\n(auth, rate limit,\nvalidation)", .22), ("Scorer\n(LightGBM)\n+ SHAP", .42), ("Decision layer\niso-calibration, cost,\ncapacity, conformal", .62), ("SQLite/Postgres\npredictions, labels\n(delayed)", .84)]
for t, x in boxes: ax.add_patch(plt.Rectangle((x, .2), .15, .6, fill=False, lw=1)); ax.text(x + .075, .5, t, ha="center", va="center", fontsize=6.5)
for a, b in zip([.17, .37, .57, .77], [.22, .42, .62, .84]): ax.annotate("", (b, .5), (a, .5), arrowprops=dict(arrowstyle="->", lw=1))
ax.annotate("matured labels only (t$_i$+$\\Delta$ $\\leq$ t)", (.84 + .075, .2), (.62 + .075, .2), arrowprops=dict(arrowstyle="<-", lw=1, connectionstyle="arc3,rad=-.4"), fontsize=6, ha="center", va="top")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); fig.savefig(OUT / "figures/fig_architecture.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- serving overhead from model card / tests (latency measured live below if available)
card = json.load(open("models/model_card.json")); macro("serveModel", tex(card["model"])); macro("serveMatured", f"{card['decision_policy']['matured_pool']:,}"); macro("serveMaturedFr", f"{card['decision_policy']['matured_frauds']:,}")
if pathlib.Path(R / "latency.json").exists():
    lj = json.load(open(R / "latency.json")); [macro("lat" + "".join(w.capitalize() for w in k.replace("_ms", "").replace("_per_s", "PerS").split("_")), f(v, 1)) for k, v in lj.items()]

# ---------- seed replication (A8), counts derived from CSVs
rep = {t: pd.read_csv(R / f"seed_replication_{t}.csv") for t in ("ieee", "ulb_dedup_nt")}
for t, tag in (("ieee", "Ieee"), ("ulb_dedup_nt", "Ulb")):
    r = rep[t]; h = pd.read_csv(R / f"decision_headline_{t}.csv"); h = h[(h.K == 0.02) & h.b.isin(["P2T", "P2R", "P3", "P0T"])]
    key = lambda d, o: (d, o); r = r.assign(pos=r["diff"] > 0, sig=(r.lo > 0) | (r.hi < 0)); macro(f"rep{tag}Cells", len(r))
    macro(f"rep{tag}SigPos", int((r.pos & r.sig).sum()))
    p2 = r[r.other == "P2T"]; macro(f"rep{tag}PTwoTCells", len(p2)); macro(f"rep{tag}PTwoTFlip", int((~p2.pos).sum())); macro(f"rep{tag}PTwoTSigPos", int((p2.pos & p2.sig).sum()))
    ot = r[r.other.isin(["P2R", "P3"])]; macro(f"rep{tag}OtherPos", int(ot.pos.sum())); macro(f"rep{tag}OtherCells", len(ot)); macro(f"rep{tag}OtherSigPos", int((ot.pos & ot.sig).sum()))
macro("nTests", __import__("re").search(r"(\d+) passed", open("docs/test_results.txt").read()).group(1))
from src.data import prep as _prep
_D = _prep.build("ulb_dedup_nt", tuple(cfg["splits"])); macro("ulbValSpanH", f((_D["val"]["t"].max() - _D["val"]["t"].min()) / 3600, 1))
_Di = _prep.build("ieee", tuple(cfg["splits"])); macro("nFeatIeee", len(_Di["features"]))
# ---------- BAF (Amendment A10): self-contained tables and macros, all from results/*_baf*.csv|json|npz
BD = cfg["delay"]["baf"]; bb = pd.read_csv(R / "baselines_baf.csv"); bbest = bb.groupby("model").val_ap.mean().idxmax(); macro("bafBest", tex(bbest))
from src.data import baf as _baf
_bp, _bc = _baf.splits(_baf.load()); _raw = pd.concat(_bp.values())
macro("bafRows", f"{len(_raw):,}"); macro("bafFrauds", f"{int(_raw[_baf.LABEL].sum()):,}"); macro("bafRate", f(100 * _raw[_baf.LABEL].mean(), 2)); macro("bafSha", common.sha256("data/raw/baf/Base.csv")[:16])
for k in ("train", "val", "test"): macro(f"baf{k.capitalize()}N", f"{len(_bp[k]):,}"); macro(f"baf{k.capitalize()}F", f"{int(_bp[k][_baf.LABEL].sum()):,}"); macro(f"baf{k.capitalize()}Rate", f(100 * _bp[k][_baf.LABEL].mean(), 2))
g = bb.groupby("model").agg(val=("val_ap", "mean"), ap=("test_ap", "mean"), sd=("test_ap", "std"), auc=("test_auroc", "mean"), r5=("test_rec_fpr5", "mean"), n=("seed", "size")).sort_values("val", ascending=False)
L = [r"\begin{tabular}{lrrrrr}", r"\toprule Scorer & Seeds & Val AUPRC & Test AUPRC & AUROC & Recall@5\%FPR \\ \midrule"]
for m, r in g.iterrows(): L.append(f"{tex(m)} & {int(r.n)} & {f(r.val)} & {f(r.ap)} & {f(r.auc)} & {f(r.r5)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_baf_scorers.tex").write_text("\n".join(L))
bh = pd.read_csv(R / "decision_headline_baf.csv"); bh = bh[bh.K == 0.02]; bm = pd.read_csv(R / "decision_main_baf.csv"); bw = np.load(R / "decision_windows_baf.npz")
cold = bm[(bm.K == 0.02) & (bm.scorer == bbest) & (bm.policy == "P4")].set_index("delay").cold_windows
L = [r"\begin{tabular}{rlrcrr}", r"\toprule $\Delta$ (mo.) & Baseline & P4 $-$ baseline [95\% CI] & Holm $p$ & after cold start & cold windows \\ \midrule"]
for dl in BD["grid"]:
    for o in ["P2T", "P2R", "P3", "P0T"]:
        r = bh[(bh.delay == dl) & (bh.b == o)].iloc[0]; nc = int(cold[dl]); post = (bw[f"d{dl}_K0.02_P4"] - bw[f"d{dl}_K0.02_{o}"])[nc:].sum()
        L.append(f"{dl} & {o} & {money(r['diff'])} [{money(r.lo)}, {money(r.hi)}] & {r.p_holm:.3f} & {money(post)} & {nc} \\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}"); (OUT / "tab_baf_headline.tex").write_text("\n".join(L))
for o, tg in (("P2R", "PTwoR"), ("P2T", "PTwoT"), ("P3", "PThree"), ("P0T", "PZeroT")):
    d_ = bh[bh.b == o]["diff"]; macro(f"bafMin{tg}", money(d_.min())); macro(f"bafMax{tg}", money(d_.max())); macro(f"bafSig{tg}", int((bh[bh.b == o].p_holm < 0.05).sum())); macro(f"bafSigPos{tg}", int(((bh[bh.b == o].p_holm < 0.05) & (bh[bh.b == o]["diff"] > 0)).sum()))
macro("bafNDelays", len(BD["grid"])); macro("bafNWin", int(bm.n_windows.iloc[0])); macro("bafColdTwo", int(cold[BD["grid"][2]])); macro("bafColdOne", int(cold[BD["grid"][1]]))
nc2 = int(cold[BD["grid"][2]]); macro("bafPostColdPTwoT", money((bw["d2_K0.02_P4"] - bw["d2_K0.02_P2T"])[nc2:].sum())); macro("bafFirstMonthPTwoT", money(bw["d2_K0.02_P2T"][:nc2].sum())); macro("bafFirstMonthPFour", money(bw["d2_K0.02_P4"][:nc2].sum()))
macro("bafPostColdPTwoR", money((bw["d2_K0.02_P4"] - bw["d2_K0.02_P2R"])[nc2:].sum()))
mid = BD["grid"][1]; w_ = bm[(bm.K == 0.02) & (bm.delay == mid)].pivot(index="scorer", columns="policy", values="net_savings"); macro("bafBeatsBestScorers", f"{int((w_.P4 > w_[['P2T', 'P2R']].max(axis=1)).sum())}/{len(w_)}"); macro("bafBeatsP2TScorers", f"{int((w_.P4 > w_.P2T).sum())}/{len(w_)}")
q = bm[(bm.K == 0.02) & (bm.delay == mid) & (bm.scorer == bbest)].set_index("policy"); macro("bafApfPFour", f(q.loc["P4", "alerts_per_true_fraud"], 1)); macro("bafApfPTwoR", f(q.loc["P2R", "alerts_per_true_fraud"], 1)); macro("bafApfPTwoT", f(q.loc["P2T", "alerts_per_true_fraud"], 1)); macro("bafCaughtPFour", f"{int(q.loc['P4', 'fraud_caught']):,}"); macro("bafCaughtPTwoR", f"{int(q.loc['P2R', 'fraud_caught']):,}"); macro("bafFraudsTest", f"{int(q.loc['P4', 'frauds']):,}"); macro("bafSavPZeroT", money(q.loc["P0T", "net_savings"]))
for v, tg in (("P4_nogate", "NoGate"), ("P4_nocal", "NoCal"), ("P4_naive", "Naive"), ("P4_static", "Static")): macro(f"bafAbl{tg}", money(bh[(bh.b == v) & (bh.delay == mid)]["diff"].iloc[0])); macro(f"bafAbl{tg}Lo", money(bh[(bh.b == v) & (bh.delay == mid)].lo.iloc[0])); macro(f"bafAbl{tg}Hi", money(bh[(bh.b == v) & (bh.delay == mid)].hi.iloc[0]))
rb = pd.read_csv(R / "seed_replication_baf.csv"); r2 = rb[rb.other == "P2R"]; macro("bafRepP2RNegSig", int(((r2["diff"] < 0) & (r2.hi < 0)).sum())); macro("bafRepP2RCells", len(r2)); r3 = rb[rb.other == "P2T"]; macro("bafRepP2TCells", len(r3)); macro("bafRepP2TPos", int((r3["diff"] > 0).sum()))
cs = pd.read_csv(R / "cost_sensitivity_baf.csv").pivot_table(index=["fp_frac", "review_cost"], columns="policy", values="net_savings"); macro("bafCostP2T", f"{int((cs.P4 > cs.P2T).sum())}/{len(cs)}"); macro("bafCostP2R", f"{int((cs.P4 > cs.P2R).sum())}/{len(cs)}")
dj = json.load(open(R / "drift_corr_baf.json")); dd = pd.read_csv(R / "drift_baf.csv"); macro("bafRhoScore", f(dj["psi_score"]["rho"], 2)); macro("bafPScore", f(dj["psi_score"]["p"], 3)); macro("bafNWinDrift", dj["psi_score"]["n_windows"]); macro("bafMaxPsi", f(dd.psi_score.max(), 3)); macro("bafMaxPsiFeat", f(dd.psi_feat_mean.max(), 3))
macro("nFamilyBaf", int(bh[bh.b.isin(["P2T", "P2R", "P3", "P0T"])].shape[0])); fr = pd.read_csv(R / "fairness_baf.csv"); fq = pd.read_csv(R / "fairness_baf_ratio.csv")
for at, tg in (("age", "Age"), ("income", "Income"), ("employment", "Emp")):
    for me, mt in (("score@5%FPR", "Score"), ("P2T", "PTwoT"), ("P4", "PFour")):
        r = fq[(fq.attribute == at) & (fq.method == me)].iloc[0]; macro(f"baf{tg}Ratio{mt}", f(r.fpr_min_over_max, 2)); macro(f"baf{tg}Ratio{mt}Lo", f(r.lo, 2)); macro(f"baf{tg}Ratio{mt}Hi", f(r.hi, 2))
L = [r"\begin{tabular}{llrrcc}", r"\toprule Attribute & Group & Test rows & Frauds & TPR [95\% CI] & FPR [95\% CI] \\ \midrule"]
for at in ("age", "income", "employment"):
    for grp in sorted(fr[(fr.attribute == at)].group.unique()):
        t_ = fr[(fr.attribute == at) & (fr.group == grp) & (fr.method == "score@5%FPR") & (fr.metric == "tpr")].iloc[0]; fp_ = fr[(fr.attribute == at) & (fr.group == grp) & (fr.method == "score@5%FPR") & (fr.metric == "fpr")].iloc[0]
        L.append(f"{at} & {tex(grp).replace('>=', r'$\\geq$').replace('<', r'$<$')} & {int(t_.n):,} & {int(t_.n_fraud):,} & {f(t_.value)} [{f(t_.lo)}, {f(t_.hi)}] & {f(fp_.value, 4)} [{f(fp_.lo, 4)}, {f(fp_.hi, 4)}] \\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}"); (OUT / "tab_baf_fair.tex").write_text("\n".join(L).replace("$\\\\geq$", "$\\geq$"))
# ---------- post-hoc balanced accuracy (Amendment A9)
if pathlib.Path(R / "balanced_accuracy.csv").exists():
    ba = pd.read_csv(R / "balanced_accuracy.csv"); L = [r"\begin{tabular}{llrcr}", r"\toprule", r"Dataset & Scorer & Seeds & Balanced acc. [95\% CI] & Test frauds \\", r"\midrule"]
    for _, r in ba.iterrows(): L.append(f"{'IEEE-CIS' if r.track == 'ieee' else 'ULB (dedup)'} & {tex(r.scorer)} & {int(r.n_seeds)} & {f(r.bal_acc)} [{f(r.lo)}, {f(r.hi)}] & {int(r.n_fraud):,} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; (OUT / "tab_balacc.tex").write_text("\n".join(L))
DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
sane = lambda k: "".join(DIG.get(c, c) for c in k)
(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{sane(k)}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n"); print(len(NUM), "macros;", len(list((OUT / 'figures').glob('*.pdf'))), "figures")
