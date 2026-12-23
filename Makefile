PY ?= python3
.PHONY: venv lock data audit baselines decision ablations all test serve paper
venv:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip pip-tools && pip install -r requirements.in
lock:
	pip-compile --generate-hashes -o requirements.lock requirements.in
data:        ; $(PY) scripts/run_all.py --stage data
audit:       ; $(PY) scripts/run_all.py --stage audit
baselines:   ; $(PY) scripts/run_all.py --stage baselines
decision:    ; $(PY) scripts/run_all.py --stage decision
ablations:   ; $(PY) scripts/run_all.py --stage ablations
all:         ; $(PY) scripts/run_all.py --stage all
test:        ; pytest -q
serve:       ; uvicorn app.main:app --reload

export:      ; $(PY) scripts/run_all.py --stage export
paper-assets:; $(PY) scripts/run_all.py --stage paper
pdf:         ; cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
# BAF run: needs Base.csv from Kaggle (CC BY-NC-SA 4.0) in data/raw/baf/; verifies its hash, then runs every BAF stage.
run-baf:     ; $(PY) scripts/run_baf.py
