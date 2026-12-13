"""One common input for Qwen versions. Rebuild the exact occurrence order, before merging text variants."""

import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from functools import lru_cache

ROOT = Path(os.environ.get("CODE8", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "round6"))
from six import data, call, metrics, save, align, oof, scored as choose, audit, VERTICALS
from split import load
from expanded import message_candidates
from nested import partition
from sensitivity import clustered

__all__ = [
    "build",
    "call",
    "metrics",
    "save",
    "align",
    "oof",
    "choose",
    "audit",
    "VERTICALS",
    "load",
    "partition",
    "clustered",
]
W = Path(os.environ.get("PRIVATE", "private"))
DS = Path(os.environ.get("DATA", "data"))


@lru_cache(maxsize=3)
def source(mode, part):
    train = load(DS / "train.csv").drop(columns="target")
    val = load(DS / "val.csv").drop(columns="target")
    docs = (
        (train if mode == "eval" else pd.concat([train, val], ignore_index=True))
        if part == "oof"
        else (val if mode == "eval" else load(DS / "test.csv"))
    )
    rows = [
        (cid, c.text, c.msg_idx, c.start, c.value, int(bool(c.unit)))
        for cid, raw in docs[["chat_id", "payload"]].itertuples(index=False)
        for i, m in enumerate(json.loads(raw))
        if not m["side"]
        for c in message_candidates(m["text"], i)
    ]
    t = pd.DataFrame(rows, columns=["chat_id", "cand", "im", "iks", "value", "unit8"])
    a = np.load(W / "round8" / f"qwen_{mode}_s0.npz", allow_pickle=False)
    r = np.load(W / "round6" / "new" / f"tf_{mode}_4_ruRoberta-large.npz", allow_pickle=False)
    assert len(rows) == len(a[part]) == len(r[part])
    t["raw"] = np.exp(a[part].astype(float))
    t["nil"] = a[part + "_none"].astype(float)
    assert t.groupby("chat_id").nil.nunique().max() == 1
    norm = t.groupby("chat_id").raw.transform("sum") + t.nil
    if part == "oof":
        assert np.max(abs(norm - 1)) < 0.0001
    t["peak"] = t.raw / norm
    t["none8"] = t.nil / norm
    t["xr"] = expit(r[part].astype(float))
    t["new"] = t.groupby(["chat_id", "cand"]).peak.transform("sum")
    t["rep8"] = t.groupby(["chat_id", "cand"]).peak.transform("size")
    t["xr"] = t.groupby(["chat_id", "cand"]).xr.transform("max")
    t = t.sort_values("peak", ascending=False, kind="stable").drop_duplicates(["chat_id", "cand"])
    assert np.max(abs(t.groupby("chat_id")["new"].sum() + t.groupby("chat_id").none8.first() - 1)) < 1e-6
    return t.drop(columns=["raw", "nil"])


def build(k):
    d, z = data(W, k)
    t = source("final" if k in ("test", "fit_final") else "eval", "ev" if k in ("val", "test") else "oof")
    z = z.merge(t[t.chat_id.isin(d.chat_id)], on=["chat_id", "cand"], how="outer", validate="one_to_one")
    assert z.new.notna().all()
    z["added"] = z.rx.isna()
    assert np.allclose(z.loc[~z.added, "rx"], z.loc[~z.added, "xr"])
    for a, b in [("base", "xr"), ("rx", "xr"), ("msg_idx", "im"), ("k_start", "iks")]:
        z[a] = z[a].fillna(z[b])
    z["vertical"] = z.chat_id.map(d.set_index("chat_id").vertical)
    z["msg_idx"] = z.msg_idx.astype(int)
    z["k_start"] = z.k_start.astype(int)
    z = z.drop(columns=["fold"], errors="ignore").fillna(0.0)
    z["mix8"] = 0.4 * z.base + 0.6 * z.new
    d["fresh"] = choose(d, z, z.mix8)
    top = (
        z.sort_values(["mix8", "cand"], ascending=[False, True])
        .drop_duplicates("chat_id")
        .set_index("chat_id")
    )
    d["s8"] = d.chat_id.map(top.mix8).fillna(0.0)
    d["top8"] = d.chat_id.map(top.cand).fillna("NONE")
    d["none8"] = d.chat_id.map(top.none8).fillna(1.0)
    d["count8"] = d.chat_id.map(z.groupby("chat_id").size()).fillna(0).astype(int)
    return d, z
