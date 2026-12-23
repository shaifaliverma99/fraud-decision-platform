# Delay-aware, cost- and capacity-calibrated decision control for fraud detection

Research code for an M.Tech dissertation study. Question: given any fixed fraud scorer, does a decision layer that uses only *matured* labels
(label delay Δ), expected monetary cost and a review budget K beat equally budget-constrained, simpler policies?

**Read first:** `paper/main.tex` / `paper/main.pdf` (every number is generated from `results/` by `paper/make_assets.py`) and
`results/PREREG_PROTOCOL.md` (protocol plus dated amendments, including post-hoc ones).

## Status / honest caveats
- Datasets run: **IEEE-CIS** (OpenML 46858 mirror) and **ULB** (with raw / exact-dedup / time-agnostic-dedup tracks).
- **BAF (NeurIPS 2022) was run on the real Base.csv** (SHA-256 verified against the supplied hash; data not redistributed, CC BY-NC-SA 4.0): `make run-baf`. Month-level split, synthetic sub-month batches and a fixed assumed loss (PREREG A10). Result: P4 is significantly *worse* than the simple rolling baseline P2R at every delay; descriptive subgroup gaps in `results/fairness_baf*.csv`. Costs are not monetary.
- ULB test set has 74-75 frauds: wide intervals. On ULB the proposed layer is not significantly better than the strongest cost-aware baseline after Holm correction.
- Ablation: the uncertainty gate lowers savings on IEEE-CIS; calibration helps robustness to badly calibrated scorers but costs a little for well-calibrated ones.
- Costs (friction 5% of amount, review cost 2) are assumed; delay is simulated (fixed Δ); the scorer is frozen.
- Docker / compose / Render manifests are provided but were **not built** here (no container runtime); only the application itself was run and tested.
- The two 2026 references were read at abstract level only; bibliographic metadata was web-checked on 2026-12-23 where noted in `paper/refs.bib`; page ranges that could not be confirmed are omitted and need a manual check before camera-ready.

## Layout
`src/` data, scorers, decision policies, metrics · `scripts/` pipeline stages (`run_all.py`) · `app/` FastAPI service and dashboard (`/dashboard/`) ·
`tests/` 32 pytest tests (10 need the locally built sample bank `models/samples.json`, which is not distributed: run `make export`) (`docs/test_results.txt`) · `results/` every CSV/JSON · `models/` serving artifacts (joblib: only load files you trust) · `paper/` LaTeX + figure/table generator.

## Reproduce
```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.in
# data: ULB csv -> data/raw/ulb/creditcard.csv ; IEEE-CIS parquet -> data/raw/ieee/dataset_46858.pq (https://data.openml.org/datasets/0004/46858/dataset_46858.pq)
python scripts/run_all.py --stage all        # long: trains every scorer on every track
python paper/make_assets.py && make pdf
```
Note: `run_all.py` stages were run individually while building; the all-in-one chain was only smoke-tested for the `data` and `audit` stages.

## Serve (full deployment guide: README_APP.md)
```bash
API_KEY=choose-a-key uvicorn app.main:app      # dashboard: http://localhost:8000/dashboard/
docker compose up --build                      # needs .env (see .env.example); UNVERIFIED here
```
