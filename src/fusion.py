"""Combine independently scored spans with candidate probabilities. No input from review files."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from bench import VERTICALS, metrics, prepare, report, save, top, trees
from split import buckets, load


def read_logits(path):
    t = pd.read_csv(path, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
    assert np.isfinite(t.logit).all()
    return t.groupby(["chat_id", "cand"], sort=False).logit.max()


def add_spans(train, ev, a):
    root = a.span
    for e in [1, 2]:
        fit = []
        vs = []
        for f in ["fold0", "fold12", "fold34"]:
            fit.append(read_logits(root / f / f"control_{e}.csv"))
            vs.append(read_logits(root / f / f"val_{e}.csv"))
        vs = pd.concat(vs, axis=1).mean(axis=1)
        if a.mode == "final":
            fit.append(vs)
            vs = read_logits(root / "final" / f"test_{e}.csv")
        joined = pd.concat(fit, verify_integrity=True)
        for df, scores in [(train, joined), (ev, vs)]:
            keys = pd.MultiIndex.from_frame(df[["chat_id", "cand"]])
            assert scores.index.isin(keys).all()
            x = scores.reindex(keys).to_numpy()
            df[f"s{e}"] = x
            df[f"s{e}_rel"] = df[f"s{e}"] - df.groupby("chat_id")[f"s{e}"].transform("max")
    for df in (train, ev):
        df["span_change"] = df.s2 - df.s1
        if "mean_logit" in df:
            df["disagreement"] = (df.s2 - df.mean_logit).abs()
        df["span_known"] = df.s2.notna().astype(int)


def fixed(fit, ev, u, v, name, dst, t0):
    # Constant decision boundary leaves no threshold to tune on validation.
    r = {}
    for df, f, suffix, key in [(fit, u, "_cross", "cross"), (ev, v, "", "val")]:
        c, z = top(df, f, f[name].to_numpy())
        p = np.where(z >= 0.4, c, "NONE")
        save(df, p, dst / (name + suffix + ".csv"))
        if "target" in df:
            r[key] = metrics(df, p)
        if key == "cross":
            r["folds"] = {
                str(i): dict(metrics=metrics(df[df.fold == i], p[df.fold == i])) for i in range(5)
            }
    r["thresholds"] = {v: 0.4 for v in VERTICALS}
    r["elapsed"] = time.monotonic() - t0
    (dst / (name + ".json")).write_text(json.dumps(r, indent=2))
    print(
        name,
        round(r["cross"]["macro"], 5),
        round(r.get("val", {}).get("macro", 0), 5),
        [round(r["folds"][str(k)]["metrics"]["Services"]["F1"], 3) for k in range(5)],
        flush=True,
    )
    return r


def run(a):
    t0 = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    fit = load(a.data / "train.csv")
    if a.mode == "final":
        fit = (
            pd.concat([fit, load(a.data / "val.csv")], ignore_index=True)
            .drop_duplicates("chat_id")
            .reset_index(drop=True)
        )
    ev = load(a.data / ("val.csv" if a.mode == "eval" else "test.csv"))
    fit["fold"] = buckets(fit)
    tr, te = prepare(fit, ev.drop(columns="target", errors="ignore"), a)
    add_spans(tr, te, a)
    u, v = [
        pd.read_csv(a.bench / name, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        for name in ["oof.csv", "scores.csv"]
    ]
    for df, fr, school in zip([u, v], [tr, te], trees(tr, te)):
        assert (df.chat_id == fr.chat_id).all() and (df.cand == fr.cand).all()
        df["boost"] = school
        df["span"] = expit(fr.s2).fillna(df.trees)
        df["equal"] = (df.trees + df.span) / 2
        df["fixed_half"] = df.equal
        df["fixed_tree"] = df.trees
        df["fixed_span"] = expit(fr.s2).fillna(0.0)
        df["ensemble"] = (df.trees + df.boost + df.span) / 3
        df["regularized"] = (df.trees + df.boost) / 2
    # Fold 0: a diagnostic fit on 80% of train and a direct full-training analogue for test.
    if a.mode == "eval":
        zz = read_logits(a.span / "fold0" / "val_2.csv")
    else:
        zz = read_logits(a.span / "final" / "test_2.csv")
    ss = zz.reindex(pd.MultiIndex.from_frame(v[["chat_id", "cand"]])).to_numpy()
    v["single"] = 0.5 * (v.trees + expit(pd.Series(ss)).fillna(v.trees))
    cand, z = top(ev, v, v.single.to_numpy())
    save(ev, np.where(z >= 0.4, cand, "NONE"), a.out / "single.csv")
    u.to_csv(a.out / "oof.csv", index=False)
    v.to_csv(a.out / "scores.csv", index=False)
    scores = {}
    for k in ["fixed_tree", "fixed_span", "fixed_half"]:
        scores[k] = fixed(fit, ev, u, v, k, a.out, t0)
    for k in ["boost", "equal", "ensemble", "regularized"]:
        scores[k] = report(fit, ev, u.assign(score=u[k]), v.assign(score=v[k]), k, a.out, t0)
    # Selection is by training cross-predictions only, locked before final.
    ranking = ["boost", "equal", "ensemble", "regularized", "fixed_half"]
    winner = max(ranking, key=lambda k: scores[k]["cross"]["macro"])
    if a.mode == "final":
        if not a.lock:
            raise ValueError("Specify --lock pointing at the eval selection.json")
        winner = json.loads(a.lock.read_text())["method"]
        assert winner in ranking
    (a.out / "selection.json").write_text(
        json.dumps(dict(method=winner, seconds=time.monotonic() - t0), indent=2)
    )
    (a.out / "answer.csv").write_bytes((a.out / (winner + ".csv")).read_bytes())
    print("OOF choice", winner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "final"])
    for k in ["data", "cache", "out", "bench", "span"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--lock", type=Path)
    run(p.parse_args())
