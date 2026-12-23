"""Builds (and caches) fitted-on-train feature matrices for every dataset track."""
import numpy as np, pandas as pd, pathlib, json
from . import ulb, ieee, baf
from .common import TrainOnlyPreprocessor

TRACKS = {"ulb_raw": ("ulb", dict()), "ulb_dedup": ("ulb", dict(dedup=True)),
          "ulb_dedup_nt": ("ulb", dict(dedup=True, ignore_time=True)), "ieee": ("ieee", dict()), "baf": ("baf", dict())}

def build(track, fracs=(0.6, 0.2, 0.2)):
    ds, kw = TRACKS[track]; mod = {"ulb": ulb, "ieee": ieee, "baf": baf}[ds]
    df = mod.load(**kw); parts, cut = mod.splits(df, fracs)
    pre = TrainOnlyPreprocessor().fit(mod.features(parts["train"]))
    out = {"cut": cut, "pre": pre, "label": mod.LABEL}
    for k, p in parts.items():
        out[k] = dict(X=pre.transform(mod.features(p)).to_numpy(), y=p[mod.LABEL].to_numpy(),
                      t=p[mod.TIME].to_numpy(), amt=mod.amount(p))
    out["features"] = list(pre.num + pre.cat)
    return out
