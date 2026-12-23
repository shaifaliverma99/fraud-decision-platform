"""Single entry point reproducing every CSV/JSON in results/ from scratch (fixed seeds in configs/default.yaml).
Order: data audit -> baselines (all tracks) -> leakage study -> decision layer -> analysis -> export -> paper assets."""
import argparse, subprocess, sys, pathlib
PY = sys.executable; ROOT = pathlib.Path(__file__).resolve().parents[1]
TRACKS = ["ulb_raw", "ulb_dedup", "ulb_dedup_nt", "ieee", "baf"]
STAGES = {
    "data": [[PY, "scripts/audit_data.py", "ulb"]],
    "audit": [[PY, "-m", "pytest", "-q", "tests/test_data.py"]],
    "baselines": [[PY, "scripts/stage_baselines.py", t] for t in TRACKS] + [[PY, "scripts/stage_leakage.py"]],
    "decision": [[PY, "-W", "error::FutureWarning", "scripts/stage_decision.py", t] for t in ("ulb_dedup_nt", "ieee", "baf")],
    "ablations": [[PY, "scripts/stage_analysis.py", t] for t in ("ulb_dedup_nt", "ieee", "baf")],   # calibration, drift, evasion (ablations of P4 are inside `decision`)
    "extras": [[PY, "scripts/stage_seed_replication.py", t] for t in ("ieee", "ulb_dedup_nt", "baf")] + [[PY, "scripts/stage_balacc.py"], [PY, "scripts/stage_fairness.py"]],   # A8 seed replication, A9 post-hoc balanced accuracy
    "export": [[PY, "scripts/stage_export.py"]],
    "paper": [[PY, "paper/make_assets.py"]],
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all"); a = ap.parse_args()
    todo = list(STAGES) if a.stage == "all" else [a.stage]
    for s in todo:
        for cmd in STAGES[s]:
            print(f"[{s}] {' '.join(cmd)}", flush=True); r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode: sys.exit(f"stage {s} failed: {' '.join(cmd)}")
