import io, time, uuid, json, pathlib, threading, collections, logging
import numpy as np, pandas as pd
from fastapi import FastAPI, Depends, Header, HTTPException, Request, UploadFile, File, Query
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from sqlalchemy import select, func
from fastapi.middleware.cors import CORSMiddleware
from .config import get_settings, normalize_db_url
from .db import make_session_factory, Prediction, Label
from .service import Engine
from .schemas import PredictRequest, PredictResponse, LabelIn, SimulateIn
from src.eval import metrics as M

TABLES = {"baselines": "baselines_ieee.csv", "calibration": "calibration_ieee.csv", "reliability": "reliability_ieee.csv", "drift": "drift_ieee.csv",
          "headline": "decision_headline_ieee.csv", "decision": "decision_main_ieee.csv", "cost_sensitivity": "cost_sensitivity_ieee.csv", "evasion": "evasion_ieee.csv",
          "leakage": "leakage_inflation_ulb.csv", "baselines_ulb": "baselines_ulb_dedup_nt.csv", "headline_ulb": "decision_headline_ulb_dedup_nt.csv"}

def create_app(settings=None, engine=None, db_url=None):
    s = settings or get_settings(); eng = engine or Engine(s.models_dir); Session = make_session_factory(normalize_db_url(db_url or s.database_url))
    logging.basicConfig(level=getattr(logging, s.log_level.upper(), logging.INFO), format="%(asctime)s %(levelname)s %(name)s %(message)s"); log = logging.getLogger("fraud-api"); datadir = pathlib.Path(s.data_dir)
    app = FastAPI(title="Delay-aware fraud decision API", version="1.0.0")
    res = pathlib.Path(s.results_dir); buckets = collections.defaultdict(collections.deque); lock = threading.Lock(); lat = []; t_start = time.time()

    def auth(x_api_key: str | None = Header(None)):
        import hmac
        if not x_api_key or not hmac.compare_digest(x_api_key, s.api_key): raise HTTPException(401, "invalid or missing X-API-Key")
        return x_api_key

    def read_auth(x_api_key: str | None = Header(None)):
        """GET routes: open in DEMO_MODE, otherwise same as auth."""
        return None if s.demo_mode else auth(x_api_key)

    def ready():
        if not all(eng.integrity.values()): raise HTTPException(503, f"artifacts failed integrity check: {eng.integrity}")

    if s.cors_origins.strip():
        app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.cors_origins.split(",") if o.strip()], allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def limiter(request: Request, call_next):
        if request.url.path.startswith(("/predict", "/labels", "/monitoring", "/metrics", "/results", "/model-card", "/samples")):
            k = request.headers.get("x-api-key") or request.client.host; now = time.time()
            with lock:
                q = buckets[k]
                while q and now - q[0] > 60: q.popleft()
                if len(q) >= s.rate_limit_per_min: return JSONResponse({"detail": "rate limit exceeded"}, 429, headers={"Retry-After": "60"})
                q.append(now)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def _val(request, exc): return JSONResponse({"detail": "validation error", "errors": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]}, 422)
    @app.exception_handler(Exception)
    async def _any(request, exc):
        log.exception("unhandled error on %s %s", request.method, request.url.path)     # details go to the log, not the client
        return JSONResponse({"detail": "internal error", "type": type(exc).__name__}, 500)

    def _score(rows: list[dict], amounts, with_explain=False):
        X = eng.vectorize(pd.DataFrame(rows)); raw = eng.raw_scores(X); p, unc, band, ca, cb = eng.decide(raw, amounts); return X, raw, p, unc, band, ca, cb

    @app.get("/health")
    def health():
        """Liveness + readiness: artifacts match the model card and the database answers."""
        checks = dict(eng.integrity)
        try:
            with Session() as db: db.execute(select(1)); checks["database"] = True
        except Exception: checks["database"] = False
        ok = all(checks.values())
        return JSONResponse({"status": "ok" if ok else "unavailable", "checks": checks, "model_version": eng.version, "uptime_s": round(time.time() - t_start, 1), "demo_mode": s.demo_mode}, 200 if ok else 503)

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(auth), Depends(ready)])
    def predict(req: PredictRequest):
        t0 = time.perf_counter(); bad = eng.unknown(req.features)
        if bad: raise HTTPException(422, f"unknown features: {bad[:10]}")
        amt = req.amount if req.amount is not None else req.features.get(eng.meta["amount_feature"])
        if amt is None or isinstance(amt, str): raise HTTPException(422, "amount missing: pass `amount` or numeric features.TransactionAmt")
        X, raw, p, unc, band, ca, cb = _score([req.features], [amt])
        expl = eng.explain(X) if req.explain else []; tid = req.transaction_id or uuid.uuid4().hex[:16]; ms = (time.perf_counter() - t0) * 1000
        with Session() as db:
            db.add(Prediction(transaction_id=tid, created=time.time(), amount=float(amt), raw_score=float(raw[0]), risk=float(p[0]), decision=str(band[0]), uncertain=bool(unc[0]), latency_ms=ms, sample_id=req.sample_id)); db.commit()
        lat.append(ms); del lat[:-2000]
        return PredictResponse(transaction_id=tid, raw_score=float(raw[0]), risk=float(p[0]), decision=str(band[0]), uncertain=bool(unc[0]), expected_cost_approve=float(ca[0]), expected_cost_block=float(cb[0]),
                               review_cost=eng.pol["review_cost"], explanation=expl, model_version=eng.version, latency_ms=ms)

    @app.post("/predict/batch", dependencies=[Depends(auth), Depends(ready)])
    async def batch(file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > s.max_upload_mb * 2**20: raise HTTPException(413, "file too large")
        try: df = pd.read_csv(io.BytesIO(data))
        except Exception: raise HTTPException(422, "could not parse CSV")
        if len(df) == 0 or len(df) > s.max_batch_rows: raise HTTPException(422, f"rows must be in 1..{s.max_batch_rows}")
        y = df.pop("isFraud") if "isFraud" in df.columns else None; ids = df.pop("TransactionID").astype(str) if "TransactionID" in df.columns else pd.Series(range(len(df))).astype(str)
        df = df.drop(columns=[c for c in ("TransactionDT",) if c in df.columns]); bad = eng.unknown(df.columns)
        if bad: raise HTTPException(422, f"unknown columns: {bad[:10]}")
        am = eng.meta["amount_feature"]
        if am not in df.columns: raise HTTPException(422, f"missing column {am}")
        amounts = pd.to_numeric(df[am], errors="coerce").fillna(0).to_numpy()
        X = eng.vectorize(df); raw = eng.raw_scores(X); p, unc, band, ca, cb = eng.decide(raw, amounts); bid = uuid.uuid4().hex[:12]
        out = pd.DataFrame({"TransactionID": ids.to_numpy(), "amount": amounts, "raw_score": raw, "risk": p, "decision": band, "uncertain": unc})
        if y is not None: out["isFraud"] = y.to_numpy()
        (datadir / "batches").mkdir(parents=True, exist_ok=True); out.to_csv(datadir / "batches" / f"{bid}.csv", index=False)
        with Session() as db:
            now = time.time(); db.add_all([Prediction(transaction_id=f"{bid}:{i}", created=now, amount=float(a), raw_score=float(r), risk=float(q), decision=str(b), uncertain=bool(u), batch_id=bid) for i, (a, r, q, b, u) in enumerate(zip(amounts, raw, p, band, unc))]); db.commit()
        summ = {"rows": len(out), "bands": out.decision.value_counts().to_dict(), "uncertain": int(unc.sum()), "mean_risk": float(p.mean())}
        if y is not None and y.nunique() == 2:
            yy = y.to_numpy(); summ["labelled"] = dict(ap=M.ap(yy, raw), auroc=M.auroc(yy, raw), fraud_rate=float(yy.mean()),
                net_savings=float((yy * amounts).sum() - np.where(band == "AUTO_APPROVE", yy * amounts, np.where(band == "AUTO_BLOCK", (1 - yy) * eng.pol["fp_frac"] * amounts, eng.pol["review_cost"])).sum()))
        flagged = out[out.decision != "AUTO_APPROVE"].sort_values("risk", ascending=False).head(100)
        return {"batch_id": bid, "summary": summ, "flagged": json.loads(flagged.to_json(orient="records")), "download": f"/predict/batch/{bid}/download"}

    @app.get("/predict/batch/{bid}/download", dependencies=[Depends(read_auth)])
    def download(bid: str):
        if not bid.isalnum(): raise HTTPException(400, "bad id")
        f = datadir / "batches" / f"{bid}.csv"
        if not f.exists(): raise HTTPException(404, "unknown batch")
        return FileResponse(f, media_type="text/csv", filename=f"scored_{bid}.csv")

    @app.post("/labels", dependencies=[Depends(auth)])
    def add_label(x: LabelIn):
        with Session() as db:
            if not db.scalar(select(func.count()).select_from(Prediction).where(Prediction.transaction_id == x.transaction_id)): raise HTTPException(404, "no logged prediction with that transaction_id")
            db.add(Label(transaction_id=x.transaction_id, label=x.label, arrival=time.time() + x.delay_hours * 3600, source="api")); db.commit()
        return {"status": "recorded", "matures_in_hours": x.delay_hours}

    @app.post("/labels/simulate", dependencies=[Depends(auth)])
    def simulate(x: SimulateIn):
        """Delayed-feedback simulation: logged predictions that came from the labelled sample bank receive their TRUE label after `delay_hours`."""
        truth = {sm["sample_id"]: sm["true_label"] for sm in eng.samples}; n = 0
        with Session() as db:
            done = set(db.scalars(select(Label.transaction_id)).all()); rng = np.random.default_rng(0)
            for p in db.scalars(select(Prediction).where(Prediction.sample_id.is_not(None))).all():
                if p.transaction_id in done or rng.random() > x.fraction: continue
                db.add(Label(transaction_id=p.transaction_id, label=truth[p.sample_id], arrival=p.created + x.delay_hours * 3600, source="sim")); n += 1
            db.commit()
        return {"labels_created": n, "delay_hours": x.delay_hours}

    def _joined(db):
        now = time.time(); rows = db.execute(select(Prediction, Label).join(Label, Label.transaction_id == Prediction.transaction_id, isouter=True)).all(); return now, rows

    @app.get("/samples", dependencies=[Depends(read_auth)])
    def samples(n: int = Query(10, ge=1, le=50)):
        if not eng.samples: return []     # sample bank is not distributed (data licence); the dashboard falls back to manual entry
        rng = np.random.default_rng(int(time.time()) % 10_000); idx = rng.choice(len(eng.samples), min(n, len(eng.samples)), replace=False)
        return [eng.samples[i] for i in idx]

    @app.get("/metrics", dependencies=[Depends(read_auth)])
    def metrics():
        with Session() as db:
            now, rows = _joined(db); n = len(rows); bands = collections.Counter(p.decision for p, _ in rows)
            mat = [(p, l) for p, l in rows if l is not None and l.arrival <= now]; sav = None
            if mat:
                y = np.array([l.label for _, l in mat]); a = np.array([p.amount for p, _ in mat]); b = np.array([p.decision for p, _ in mat])
                cost = np.where(b == "AUTO_APPROVE", y * a, np.where(b == "AUTO_BLOCK", (1 - y) * eng.pol["fp_frac"] * a, eng.pol["review_cost"])); sav = float((y * a).sum() - cost.sum())
        lt = np.array(lat) if lat else np.array([0.0]); head = None
        f = res / "decision_headline_ieee.csv"
        return {"live": dict(predictions=n, bands=dict(bands), review_queue_utilization=(bands.get("MANUAL_REVIEW", 0) / (eng.pol["K"] * n)) if n >= 50 else None, labelled_matured=len(mat),
                             realised_net_savings_on_matured=sav, latency_ms_p50=float(np.percentile(lt, 50)), latency_ms_p95=float(np.percentile(lt, 95))),
                "policy": {k: eng.pol[k] for k in ("fp_frac", "review_cost", "K", "delay_days", "p_cap")}, "model_version": eng.version}

    @app.get("/monitoring/drift", dependencies=[Depends(read_auth)])
    def drift():
        off = pd.read_csv(res / "drift_ieee.csv").to_dict("records") if (res / "drift_ieee.csv").exists() else []
        with Session() as db: sc = np.array(db.scalars(select(Prediction.raw_score).order_by(Prediction.id.desc()).limit(5000)).all())
        live = M.psi(eng.ref, sc) if len(sc) >= 50 else None
        status = "INSUFFICIENT_DATA" if live is None else ("ALERT" if live > 0.25 else "WATCH" if live > 0.1 else "OK")
        return {"live_score_psi": live, "status": status, "n_live": int(len(sc)), "thresholds": {"watch": 0.1, "alert": 0.25}, "offline_windows": off}

    @app.get("/monitoring/delay", dependencies=[Depends(read_auth)])
    def delay():
        with Session() as db:
            now, rows = _joined(db); lab = [(p, l) for p, l in rows if l is not None]; mat = [x for x in lab if x[1].arrival <= now]
            real = [l.arrival - p.created for p, l in lab]
        off = pd.read_csv(res / "decision_main_ieee.csv"); best = pd.read_csv(res / "baselines_ieee.csv").groupby("model").val_ap.mean().idxmax()
        off = off[(off.scorer == best) & (off.K == 0.02) & off.policy.isin(["P4", "P2T", "P2R", "P4_oracle", "P4_naive"])][["delay", "policy", "net_savings"]]
        return {"predictions": len(rows), "labelled": len(lab), "matured": len(mat), "pending": len(lab) - len(mat), "unlabelled": len(rows) - len(lab),
                "mean_delay_hours": float(np.mean(real) / 3600) if real else None, "policy_delay_days": eng.pol["delay_days"], "offline_savings_vs_delay": off.to_dict("records")}

    @app.get("/model-card")
    def model_card(): return eng.card

    @app.get("/results/curves", dependencies=[Depends(read_auth)])
    def curves(): return json.load(open(res / "curves_ieee.json"))

    @app.get("/results/{name}", dependencies=[Depends(read_auth)])
    def table(name: str, limit: int = Query(2000, le=5000)):
        if name not in TABLES: raise HTTPException(404, f"unknown table; choose from {sorted(TABLES)}")
        f = res / TABLES[name]
        if not f.exists(): raise HTTPException(404, "table not generated")
        return json.loads(pd.read_csv(f).head(limit).to_json(orient="records"))

    @app.get("/")
    def root(): return RedirectResponse("/dashboard/")
    static = pathlib.Path(__file__).parent / "static"; app.mount("/dashboard", StaticFiles(directory=static, html=True), name="dashboard")
    return app

app = create_app()      # fails fast with a clear error if serving artifacts are missing (run `make export`)
