"""Measures serving overhead against a RUNNING server: python scripts/measure_latency.py http://127.0.0.1:8000 <api_key>"""
import sys, json, time, io, numpy as np, pandas as pd, httpx
base, key = sys.argv[1], sys.argv[2]; H = {"X-API-Key": key}; s = json.load(open("models/samples.json")); c = httpx.Client(base_url=base, headers=H, timeout=60)
assert c.get("/health").json()["status"] == "ok"
def t(explain, n=150):
    out = []
    for i in range(n):
        x = s[i % len(s)]; t0 = time.perf_counter(); r = c.post("/predict", json={"features": x["features"], "amount": x["amount"], "explain": explain}); out.append((time.perf_counter() - t0) * 1000); assert r.status_code == 200, r.text
    return np.percentile(out, 50), np.percentile(out, 95)
t(False, 10); p50n, p95n = t(False); p50e, p95e = t(True)
ts = json.load(open("models/samples.json")); rows = [x["features"] for x in ts] * 100; df = pd.DataFrame(rows); buf = io.StringIO(); df.to_csv(buf, index=False)
t0 = time.perf_counter(); r = c.post("/predict/batch", files={"file": ("b.csv", buf.getvalue(), "text/csv")}); dt = time.perf_counter() - t0; assert r.status_code == 200, r.text
res = dict(single_noexplain_p50_ms=p50n, single_noexplain_p95_ms=p95n, single_shap_p50_ms=p50e, single_shap_p95_ms=p95e, batch_rows=len(df), batch_rows_per_s=len(df) / dt)
json.dump(res, open("results/latency.json", "w"), indent=2); print(res)
