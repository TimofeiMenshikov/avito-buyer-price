"""Rescore original top-level algorithm under identical meta-folds, test regularization and rank averaging."""

import argparse
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from bench import top, save, tune, metrics, decide
from split import load, buckets
from screen import logits
from price_extractor.features import build_frame
from price_extractor.model import Ranker
from run import add_tf_scores


def report(fit, ev, u, v, name, dst, early):
    cu, su = top(fit, u, u.score.to_numpy())
    ce, se = top(ev, v, v.score.to_numpy())
    splits = {}
    cross = np.full(len(fit), "NONE", dtype=object)
    for k in range(5):
        test = fit.fold.to_numpy() == k
        theta = tune(fit[~test], cu[~test], su[~test])
        cross[test] = decide(fit[test], cu[test], su[test], theta)
        splits[k] = dict(t=theta, metrics=metrics(fit[test], cross[test]))
    theta = tune(fit, cu, su)
    result = decide(ev, ce, se, theta)
    save(ev, result, dst / (name + ".csv"))
    save(fit, cross, dst / (name + "_cross.csv"))
    data = dict(thresholds=theta, folds=splits, cross=metrics(fit, cross), elapsed=time.monotonic() - early)
    if "target" in ev:
        data["val"] = metrics(ev, result)
    print(
        name,
        round(data["cross"]["macro"], 5),
        round(data.get("val", {}).get("macro", 0), 5),
        [round(data["folds"][k]["metrics"]["Services"]["F1"], 3) for k in range(5)],
        theta,
        round(data["elapsed"], 2),
        flush=True,
    )
    (dst / (name + ".json")).write_text(json.dumps(data, indent=2))
    return data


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
    tr, te = build_frame(fit, True), build_frame(ev.drop(columns="target", errors="ignore"), False)
    for key, x, y in zip(["q", "r"], logits(a.cache, a.mode, "oof"), logits(a.cache, a.mode, "ev")):
        add_tf_scores(tr, te, key, x, y)
    fold = tr.chat_id.map(fit.set_index("chat_id").fold).values
    u, v = [
        pd.read_csv(a.bench / name, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        for name in ["oof.csv", "scores.csv"]
    ]
    for ar, br in [(tr, u), (te, v)]:
        assert (ar.chat_id == br.chat_id).all() and (ar.cand == br.cand).all()
    for name, n, kw in [
        ("strong", 700, {}),
        ("smooth", 350, dict(num_leaves=31, lambda_l2=3.0, min_child_samples=35, seed=17)),
    ]:
        y = np.zeros(len(tr))
        preds = []
        for k in range(5):
            ix = fold == k
            m = Ranker(params=kw, n_rounds=n).fit(tr[~ix])
            y[ix] = m.predict(tr[ix])
            preds.append(m.predict(te))
        u[name] = y
        v[name] = np.mean(preds, axis=0)
        report(fit, ev, u.assign(score=u[name]), v.assign(score=v[name]), name, a.out, t0)
        u.to_csv(a.out / "oof.csv", index=False)
        v.to_csv(a.out / "scores.csv", index=False)
    for fr in (u, v):
        fr["combined"] = (fr.strong + fr.smooth + fr.trees) / 3
    report(fit, ev, u.assign(score=u.combined), v.assign(score=v.combined), "combined", a.out, t0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "final"])
    for k in ["data", "cache", "out", "bench"]:
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
