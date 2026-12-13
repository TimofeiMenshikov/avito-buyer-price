"""Combine both dialogue models with the original and extended candidate lists."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from expanded import message_candidates
from forms import align, read
from split import load

W = Path(os.environ.get("PRIVATE", "private"))
DS = Path(os.environ.get("DATA", "data"))


def inputs(w, k):
    d, c = read(w / "candidates", k)
    extra = w / "dialog" / "llm" / (k + ".csv")
    if not extra.exists():
        raise FileNotFoundError(extra)
    else:
        t = pd.read_csv(extra, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        assert t[["chat_id", "cand"]].equals(c[["chat_id", "cand"]])
        c[["dlg", "dnone", "dmax"]] = t[["dlg", "dnone", "dmax"]]
    f = w / "candidates" / "forms" / (k + ".csv")
    if k == "fit_final":
        import boundary
        import price_words
        from forms import choose

        form = d.base.to_numpy(copy=True)
        for i in sorted(d.fold.unique()):
            m = d.fold == i
            n = c.fold == i
            fit = d[~m].reset_index(drop=True)
            query = d[m].drop(columns="target").reset_index(drop=True)
            tc = c[~n].reset_index(drop=True)
            qc = c[n].reset_index(drop=True)
            form[m] = choose(
                query.base.to_numpy(),
                boundary.predict(fit, tc, query, qc),
                np.asarray(price_words.predict(None, None, query, qc)),
            )
        d["form"] = form
    else:
        d["form"] = align(f, d)
    return d, c


def scored(q, z, score, threshold=0.40):
    """Select the winning fragment, retaining earlier adjustments by default."""
    fr = (
        z.assign(value=np.asarray(score))
        .sort_values(["value", "cand"], ascending=[False, True])
        .drop_duplicates("chat_id")
        .set_index("chat_id")
    )
    val = q.chat_id.map(fr.value).fillna(0.0).to_numpy()
    best = q.chat_id.map(fr.cand).fillna("NONE").to_numpy()
    return np.where(q.form != q.base, q.form, np.where(val >= threshold, best, "NONE"))


def winning(q, z):
    t = z.assign(score=0.4 * z.base + 0.6 * z.dlg).sort_values(["score", "cand"], ascending=[False, True])
    w = t.drop_duplicates("chat_id").set_index("chat_id").reindex(q.chat_id).reset_index()
    w["count"] = w.chat_id.map(z.groupby("chat_id").size()).fillna(0)
    return w


def enrich(q, z):
    q = q.copy()
    z = z.copy()
    w = winning(q, z)
    q["anchor"] = scored(q, z, 0.4 * z.base + 0.6 * z.dlg)
    q["top"] = w.cand.fillna("NONE")
    q["s"] = w.score.fillna(0.0)
    q["count_c"] = w["count"].astype(int)
    q["none_p"] = w.dnone.fillna(1.0)
    z["mix"] = 0.4 * z.base + 0.6 * z.dlg
    return q, z


def data(w, part):
    q, z = enrich(*inputs(w, part))
    f = w / "extended" / "new"
    kw = dict(dtype={"chat_id": str, "cand": str, "lgb_top": str}, keep_default_na=False)
    ext = pd.read_csv(f / (part + ".csv"), **kw)
    keys = ["chat_id", "cand"]
    assert z[keys].equals(ext[keys]) and ext.rx.between(0, 1).all()
    z["rx"] = ext.rx
    extra = pd.read_csv(f / (part + "_extra.csv"), **kw).drop_duplicates("chat_id").set_index("chat_id")
    q["rx_extra"] = q.chat_id.map(extra.rx).fillna(0.0)
    q["text_extra"] = q.chat_id.map(extra.cand).fillna("NONE")
    return q, z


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
    a = np.load(W / "dialog_extended" / f"qwen_{mode}_s0.npz", allow_pickle=False)
    r = np.load(W / "extended" / "new" / f"tf_{mode}_4_ruRoberta-large.npz", allow_pickle=False)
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
    d["fresh"] = scored(d, z, z.mix8)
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
