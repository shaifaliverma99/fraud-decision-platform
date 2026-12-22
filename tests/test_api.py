import io, json, pathlib, pytest, numpy as np, pandas as pd
from fastapi.testclient import TestClient
ART = pathlib.Path("models/model.joblib")
SAMPLES = pathlib.Path("models/samples.json")   # not committed (IEEE-CIS data licence); built by `make export`
pytestmark = pytest.mark.skipif(not (ART.exists() and SAMPLES.exists()), reason="serving artifacts / sample bank not built (make export)")
H = {"X-API-Key": "test-key"}

@pytest.fixture(scope="module")
def client():
    from app.main import create_app
    from app.config import Settings
    return TestClient(create_app(Settings(api_key="test-key", rate_limit_per_min=100000), db_url="sqlite:///:memory:"))

@pytest.fixture(scope="module")
def sample(client): return json.load(open("models/samples.json"))[0]

def test_health_open(client): assert client.get("/health").json()["status"] == "ok"
def test_auth_required(client):
    assert client.post("/predict", json={"features": {"TransactionAmt": 10}}).status_code == 401
    assert client.post("/predict", json={"features": {"TransactionAmt": 10}}, headers={"X-API-Key": "bad"}).status_code == 401
def test_schema_validation(client):
    assert client.post("/predict", json={"features": {}}, headers=H).status_code == 422
    assert client.post("/predict", json={"features": {"not_a_feature": 1, "TransactionAmt": 5}}, headers=H).status_code == 422
    assert client.post("/predict", json={"features": {"TransactionAmt": 5}, "amount": -3}, headers=H).status_code == 422
    assert client.post("/predict", json={"features": {"TransactionAmt": 5}, "transaction_id": "bad id!"}, headers=H).status_code == 422
def test_predict_contract_and_determinism(client, sample):
    body = {"features": sample["features"], "amount": sample["amount"]}
    a = client.post("/predict", json=body, headers=H).json(); b = client.post("/predict", json=body, headers=H).json()
    assert a["decision"] in {"AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_BLOCK"} and 0 <= a["risk"] <= 1
    assert a["raw_score"] == b["raw_score"] and a["risk"] == b["risk"] and a["decision"] == b["decision"]
    assert len(a["explanation"]) == 8 and {"feature", "value", "contribution"} <= set(a["explanation"][0])
def test_batch_roundtrip(client):
    s = (lambda a: a[:6] + a[-6:])(json.load(open("models/samples.json")))
    df = pd.DataFrame([{**x["features"], "isFraud": x["true_label"]} for x in s]); buf = io.StringIO(); df.to_csv(buf, index=False)
    r = client.post("/predict/batch", files={"file": ("b.csv", buf.getvalue(), "text/csv")}, headers=H); assert r.status_code == 200, r.text
    j = r.json(); assert j["summary"]["rows"] == 12 and "labelled" in j["summary"]
    d = client.get(j["download"], headers=H); assert d.status_code == 200 and len(pd.read_csv(io.StringIO(d.text))) == 12
    assert client.post("/predict/batch", files={"file": ("b.csv", "TransactionAmt,bogus\n1,2\n", "text/csv")}, headers=H).status_code == 422
def test_labels_delay_and_monitoring(client, sample):
    body = {"features": sample["features"], "amount": sample["amount"], "transaction_id": "t-delay-1", "sample_id": sample["sample_id"]}
    assert client.post("/predict", json=body, headers=H).status_code == 200
    assert client.post("/labels", json={"transaction_id": "nope", "label": 1}, headers=H).status_code == 404
    assert client.post("/labels", json={"transaction_id": "t-delay-1", "label": 1, "delay_hours": 48}, headers=H).status_code == 200
    d = client.get("/monitoring/delay", headers=H).json(); assert d["pending"] >= 1
    assert client.post("/labels/simulate", json={"delay_hours": 0}, headers=H).status_code == 200
    assert client.get("/monitoring/drift", headers=H).json()["status"] in {"OK", "WATCH", "ALERT", "INSUFFICIENT_DATA"}
    m = client.get("/metrics", headers=H).json(); assert m["live"]["predictions"] >= 1
def test_model_card_consistent_with_results(client):
    card = client.get("/model-card").json(); base = pd.read_csv("results/baselines_ieee.csv")
    r = base[(base.model == card["model"]) & (base.seed == 0)].iloc[0]
    assert abs(card["test_ap"] - r.test_ap) < 0.01           # refit vs saved scores: threading may differ in the last digits
    for f, h in card["artifact_sha256"].items():
        import hashlib; assert hashlib.sha256(open(f"models/{f}", "rb").read()).hexdigest() == h
def test_dashboard_smoke(client):
    html = client.get("/dashboard/").text
    for vid in ("overview", "sandbox", "bulk", "models", "monitor", "c_shap", "c_psi"): assert f'id="{vid}"' in html
    assert client.get("/dashboard/app.js").status_code == 200 and client.get("/dashboard/vendor/chart.umd.min.js").status_code == 200
    assert client.get("/results/headline", headers=H).status_code == 200 and client.get("/results/nope", headers=H).status_code == 404
def test_rate_limit():
    from app.main import create_app; from app.config import Settings
    c = TestClient(create_app(Settings(api_key="k", rate_limit_per_min=3), db_url="sqlite:///:memory:"))
    codes = [c.get("/metrics", headers={"X-API-Key": "k"}).status_code for _ in range(5)]; assert codes[:3] == [200] * 3 and 429 in codes[3:]
def test_production_requires_real_key():
    from app.config import Settings, get_settings
    import os; os.environ["APP_ENV"] = "production"; os.environ["API_KEY"] = "dev-key-change-me"
    try:
        with pytest.raises(RuntimeError): get_settings()
    finally: os.environ["APP_ENV"] = "development"; os.environ["API_KEY"] = "test-key"
