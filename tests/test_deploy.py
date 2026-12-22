import json, pathlib, pytest, numpy as np
from fastapi.testclient import TestClient
need = pytest.mark.skipif(not (pathlib.Path("models/model.joblib").exists() and pathlib.Path("models/samples.json").exists()), reason="needs built artifacts + local sample bank")
K = {"X-API-Key": "k"}

def app_with(**kw):
    from app.main import create_app; from app.config import Settings
    return create_app(Settings(api_key="k", rate_limit_per_min=100000, **kw), db_url="sqlite:///:memory:")

def test_db_url_normalisation():
    from app.config import normalize_db_url as n
    assert n("postgres://u:p@h/db") == "postgresql+psycopg2://u:p@h/db" and n("postgresql://u:p@h/db") == "postgresql+psycopg2://u:p@h/db"
    assert n("sqlite:///x.db") == "sqlite:///x.db" and n("postgresql+psycopg2://a") == "postgresql+psycopg2://a"

def test_env_driven_settings(monkeypatch):
    from app.config import get_settings
    for k, v in dict(APP_ENV="development", LOG_LEVEL="DEBUG", CORS_ORIGINS="https://a.example", DEMO_MODE="true", DATA_DIR="/var/x", RATE_LIMIT_PER_MIN="7").items(): monkeypatch.setenv(k, v)
    s = get_settings(); assert (s.log_level, s.cors_origins, s.demo_mode, s.data_dir, s.rate_limit_per_min) == ("DEBUG", "https://a.example", True, "/var/x", 7)

@need
def test_health_reports_readiness_and_degrades_on_integrity_failure():
    c = TestClient(app_with()); j = c.get("/health").json()
    assert j["status"] == "ok" and j["checks"]["database"] and all(j["checks"].values())
    from app.main import create_app; from app.config import Settings; from app.service import Engine
    eng = Engine("models"); eng.integrity["model.joblib"] = False
    c2 = TestClient(create_app(Settings(api_key="k"), engine=eng, db_url="sqlite:///:memory:")); r = c2.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "unavailable"
    s = json.load(open("models/samples.json"))[0]
    assert c2.post("/predict", json={"features": s["features"], "amount": s["amount"]}, headers=K).status_code == 503   # refuses to score from inconsistent artifacts

@need
def test_demo_mode_is_read_only():
    c = TestClient(app_with(demo_mode=True))
    assert c.get("/metrics").status_code == 200 and c.get("/monitoring/drift").status_code == 200 and c.get("/results/headline").status_code == 200
    assert c.post("/predict", json={"features": {"TransactionAmt": 5}}).status_code == 401
    assert c.post("/labels", json={"transaction_id": "x", "label": 1}).status_code == 401
    assert TestClient(app_with()).get("/metrics").status_code == 401        # default: everything needs a key

@need
def test_no_cors_by_default_and_opt_in():
    h = {"Origin": "https://evil.example"}
    assert "access-control-allow-origin" not in TestClient(app_with()).get("/health", headers=h).headers
    r = TestClient(app_with(cors_origins="https://ok.example")).get("/health", headers={"Origin": "https://ok.example"})
    assert r.headers.get("access-control-allow-origin") == "https://ok.example"

@need
def test_malformed_inputs_give_structured_errors(tmp_path):
    c = TestClient(app_with(data_dir=str(tmp_path)))
    r = c.post("/predict", content=b"{not json", headers={**K, "content-type": "application/json"}); assert r.status_code == 422 and "detail" in r.json()
    assert c.post("/predict", json={"features": {"TransactionAmt": "abc"}}, headers=K).status_code == 422       # string where amount must be numeric
    assert c.post("/predict/batch", files={"file": ("b.csv", b"", "text/csv")}, headers=K).status_code == 422
    assert c.post("/predict/batch", files={"file": ("b.bin", bytes(range(256)), "text/csv")}, headers=K).status_code == 422
    assert c.get("/predict/batch/..%2Fetc/download", headers=K).status_code in (400, 404)                          # no path traversal
    assert c.get("/predict/batch/abc123/download", headers=K).status_code == 404

@need
def test_unhandled_error_does_not_leak_details(monkeypatch):
    from app.main import create_app; from app.config import Settings; from app.service import Engine
    eng = Engine("models"); monkeypatch.setattr(eng, "raw_scores", lambda X: (_ for _ in ()).throw(ValueError("secret internals /srv/models")))
    c = TestClient(create_app(Settings(api_key="k", rate_limit_per_min=10**6), engine=eng, db_url="sqlite:///:memory:"), raise_server_exceptions=False)
    s = json.load(open("models/samples.json"))[0]; r = c.post("/predict", json={"features": s["features"], "amount": s["amount"]}, headers=K)
    assert r.status_code == 500 and "secret" not in r.text and "/srv" not in r.text

@need
def test_builtin_treeshap_matches_shap_package():
    shap = pytest.importorskip("shap")
    from app.service import Engine; import warnings
    eng = Engine("models"); s = json.load(open("models/samples.json"))[:3]
    import pandas as pd; X = eng.vectorize(pd.DataFrame([x["features"] for x in s]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); ref = shap.TreeExplainer(eng.model).shap_values(X); ref = np.asarray(ref[1] if isinstance(ref, list) else ref)
    mine = np.asarray(eng.model.booster_.predict(X, pred_contrib=True))[:, :-1]
    assert np.allclose(ref, mine, atol=1e-6)

@need
def test_artifacts_load_without_pyarrow_or_research_packages():
    """Serving image has no pyarrow/shap/torch/xgboost/catboost: unpickling must not need them."""
    import subprocess, sys
    code = ("import sys, importlib.abc\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path, target=None):\n"
            "        if name.split('.')[0] in {'pyarrow','shap','torch','xgboost','catboost','matplotlib'}: raise ModuleNotFoundError(name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "from app.service import Engine\ne = Engine('models'); assert all(e.integrity.values()); print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-600:]
