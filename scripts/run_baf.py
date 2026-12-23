"""BAF pipeline (PREREG A10). Refuses to run without the real file (no synthetic fallback); verifies the SHA-256 first."""
import sys, pathlib, subprocess
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import common
EXPECTED_BASE_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"   # equals the hash supplied by the user and the downloaded Kaggle file
f = ROOT / "data/raw/baf/Base.csv"
if not f.exists(): sys.exit("BAF not found: download Base.csv from Kaggle into data/raw/baf/ (CC BY-NC-SA 4.0). Not fabricating results.")
h = common.sha256(f); print("Base.csv sha256", h)
if h != EXPECTED_BASE_SHA256: sys.exit("hash DIFFERS from the expected Base.csv: verify the source before running")
PY = sys.executable
for cmd in ([PY, "scripts/stage_baselines.py", "baf"], [PY, "-W", "error::FutureWarning", "scripts/stage_decision.py", "baf"], [PY, "scripts/stage_analysis.py", "baf"],
            [PY, "scripts/stage_seed_replication.py", "baf"], [PY, "scripts/stage_fairness.py"]):
    print(">>", " ".join(cmd), flush=True); subprocess.run(cmd, cwd=ROOT, check=True)
