"""Drop-in BAF execution. Refuses to run without the real files (no synthetic fallback)."""
import sys, pathlib, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import baf, common
EXPECTED_BASE_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"   # user-supplied; NOT independently verified
f = pathlib.Path("data/raw/baf/Base.csv")
if not f.exists(): sys.exit("BAF not found: download Base.csv (+ variants) from Kaggle into data/raw/baf/ (CC BY-NC-SA 4.0). Not fabricating results.")
h = common.sha256(f); print("Base.csv sha256", h, "MATCHES user-supplied hash" if h == EXPECTED_BASE_SHA256 else "DIFFERS from user-supplied hash (verify source)")
df = baf.load("Base"); parts, cut = baf.splits(df); print(common.split_summary(parts, baf.LABEL), cut)
print("Next: extend src/data/prep.TRACKS with a 'baf' entry, then run stage_baselines/stage_decision/stage_analysis for it; fairness over", baf.PROTECTED)
