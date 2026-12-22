"""Inference engine: preprocessing -> model -> calibrated risk -> decision band -> SHAP explanation."""
import json, pathlib, time
import joblib, numpy as np, pandas as pd

class Engine:
    def __init__(self, models_dir="models"):
        d = pathlib.Path(models_dir)
        self.model = joblib.load(d / "model.joblib"); self.model.set_params(n_jobs=1); self.pre = joblib.load(d / "preprocessor.joblib"); self.pol = joblib.load(d / "policy_state.joblib")
        self.meta = json.load(open(d / "feature_meta.json")); self.card = json.load(open(d / "model_card.json"))
        self.samples = json.load(open(d / "samples.json")) if (d / "samples.json").exists() else []; self.ref = np.load(d / "ref_scores.npy")
        self.features = self.meta["features"]; self.fset = set(self.features); self._expl = None
        self.version = self.card["artifact_sha256"]["model.joblib"][:12]

    def unknown(self, keys): return sorted(set(keys) - self.fset)

    def vectorize(self, df: pd.DataFrame) -> np.ndarray:
        df = df.reindex(columns=self.features)
        df = pd.concat([df[self.pre.num].apply(pd.to_numeric, errors="coerce"), df[self.pre.cat].astype("object")], axis=1)
        return self.pre.transform(df).to_numpy()

    def raw_scores(self, X): return self.model.predict_proba(X)[:, 1]

    def decide(self, raw, amount):
        """Vectorised online decision rule (see paper Sec. method): expected-cost action + capacity gate p_cap + conformal uncertainty escalation."""
        from src.decision import policies as P
        pol = self.pol; raw = np.asarray(raw, float); a = np.asarray(amount, float)
        p = P.apply_cal({"iso": pol["iso"]}, raw); unc = P.uncertain({"q": pol["q"]}, p)
        c_app, c_blk = p * a, (1 - p) * pol["fp_frac"] * a; ben = np.minimum(c_app, c_blk) - pol["review_cost"]
        review = (ben > 0) & ((p >= pol["p_cap"]) | unc)
        band = np.where(review, "MANUAL_REVIEW", np.where(c_blk < c_app, "AUTO_BLOCK", "AUTO_APPROVE"))
        return p, unc, band, c_app, c_blk

    def explain(self, X, top=8):
        import shap
        if self._expl is None: self._expl = shap.TreeExplainer(self.model)
        import warnings
        with warnings.catch_warnings():     # shap notes that LightGBM output is now a list; handled on the next line
            warnings.filterwarnings("ignore", message="LightGBM binary classifier")
            sv = self._expl.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = np.asarray(sv)[0]; o = np.argsort(-np.abs(sv))[:top]
        return [dict(feature=self.features[i], value=float(X[0, i]), contribution=float(sv[i])) for i in o]
