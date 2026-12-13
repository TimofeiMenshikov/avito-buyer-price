"""Combine cached cross-encoder logits, with no validation labels in prediction or threshold fitting."""

import argparse
import csv
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from price_extractor.features import VERTICALS, build_frame

NON_FEATURES = {"chat_id", "vertical", "cand", "label", "ctx", "msg_bow", "k_start", "tf_text"}


from split import buckets, load


def logits(cache, mode, part):
    return [
        np.load(cache / f"tf_{mode}_4_{tag}.npz")[part] for tag in ["Qwen3-8B-Base", "ruRoberta-large"]
    ]


def metrics(df, values):
    t = df.target.to_numpy()
    p = np.asarray(values)
    assert len(p) == len(df) and all(isinstance(s, str) and s for s in p)
    report = {}
    for v in VERTICALS:
        m = df.vertical.to_numpy() == v
        P = int((m & (p != "NONE")).sum())
        T = int((m & (t != "NONE")).sum())
        C = int((m & (p == t) & (t != "NONE")).sum())
        report[v] = {
            "P": P,
            "T": T,
            "C": C,
            "F1": 2 * C / max(1, P + T),
            "extra": int((m & (t == "NONE") & (p != "NONE")).sum()),
            "miss": int((m & (p == "NONE") & (t != "NONE")).sum()),
            "wrong": int((m & (t != "NONE") & (p != "NONE") & (p != t)).sum()),
        }
    report["macro"] = sum(r["F1"] for r in report.values()) / 4
    return report


def save(df, p, out):
    assert len(df) == len(p) and df.chat_id.is_unique
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["chat_id", "target_price"])
        w.writerows(zip(df.chat_id, p))


def top(df, fr, z):
    t = fr[["chat_id", "cand"]].assign(score=z)
    t = t.sort_values("score", ascending=False, kind="stable").drop_duplicates("chat_id")
    a = t.set_index("chat_id").reindex(df.chat_id)
    return a.cand.fillna("NONE").to_numpy(), a.score.fillna(-100.0).to_numpy()


def tune(df, c, z):
    # Median of the optima after omitting one training group fold at a time.
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    y = df.target.to_numpy()
    v = df.vertical.to_numpy()
    fold = df.fold.to_numpy()
    result = {}
    for cat in VERTICALS:
        thr = []
        for j in np.unique(fold):
            mask = (v == cat) & (fold != j)
            sorted_idx = np.argsort(-z[mask], kind="stable")
            correct = (c[mask] == y[mask]) & (c[mask] != "NONE")
            counts = np.r_[0, np.cumsum(correct[sorted_idx])]
            k = np.searchsorted(-z[mask][sorted_idx], -grid, side="right")
            fs = 2 * counts[k] / np.maximum(1, k + np.sum(y[mask] != "NONE"))
            thr.append(float(np.median(grid[fs == fs.max()])))
        result[cat] = round(float(np.median(thr)), 4)
    return result


def decide(df, c, z, thr):
    return np.where(z >= df.vertical.map(thr).to_numpy(), c, "NONE")


def prepare(fit, ev, a):
    frames = []
    for d, part in [(fit, "oof"), (ev, "ev")]:
        fr = build_frame(d, with_target=part == "oof")
        q, r = logits(a.cache, a.mode, part)
        assert len(fr) == len(q) == len(r) and np.isfinite(q).all() and np.isfinite(r).all()
        fr["q"] = q
        fr["r"] = r
        for key in ["q", "r"]:
            fr[key + "_rel"] = fr[key] - fr.groupby("chat_id")[key].transform("max")
        fr["mean_logit"] = (q + r) / 2
        fr["delta"] = q - r
        fr["gap"] = abs(q - r)
        fr["m_rel"] = fr.mean_logit - fr.groupby("chat_id").mean_logit.transform("max")
        if part == "oof":
            fr["fold"] = fr.chat_id.map(fit.set_index("chat_id").fold)
        frames.append(fr)
    return frames


def trees(train, ev):
    params = dict(
        objective="binary",
        learning_rate=0.04,
        num_leaves=13,
        min_child_samples=35,
        feature_fraction=0.8,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=2.0,
        verbosity=-1,
        num_threads=4,
        seed=42,
        force_col_wise=True,
        deterministic=True,
    )
    cols = [c for c in train if c not in NON_FEATURES and c != "fold"]
    x = train[cols].to_numpy(dtype=np.float32)
    e = ev[cols].to_numpy(dtype=np.float32)
    z = np.zeros(len(train))
    es = []
    for i in range(5):
        val = train.fold.to_numpy() == i
        model = lgb.train(params, lgb.Dataset(x[~val], train.label.to_numpy()[~val]), 220)
        z[val] = model.predict(x[val], num_threads=4)
        es.append(model.predict(e, num_threads=4))
    return z, np.mean(es, axis=0)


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
    data = dict(
        thresholds=theta, folds=splits, cross=metrics(fit, cross), elapsed=time.monotonic() - early
    )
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
    t = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    fit = load(a.data / "train.csv")
    if a.mode == "final":
        fit = (
            pd.concat([fit, load(a.data / "val.csv")], ignore_index=True)
            .drop_duplicates("chat_id")
            .reset_index(drop=True)
        )
        ev = load(a.data / "test.csv")
    else:
        ev = load(a.data / "val.csv").drop(columns="target")
    fit["fold"] = buckets(fit)
    tr, te = prepare(fit, ev, a)
    print("prep", len(tr), len(te), time.monotonic() - t)
    scores = {}
    for key in ["q", "r", "mean_logit"]:
        scores[key] = (expit(tr[key].to_numpy()), expit(te[key].to_numpy()))
    scores["trees"] = trees(tr, te)
    scores["blend"] = tuple(0.5 * x + 0.5 * y for x, y in zip(scores["trees"], scores["mean_logit"]))
    for frame, idx in [(tr, 0), (te, 1)]:
        detail = frame[["chat_id", "cand", "msg_idx", "k_start"]].copy()
        for key, pair in scores.items():
            detail[key] = pair[idx]
        detail.to_csv(a.out / ("oof.csv" if idx == 0 else "scores.csv"), index=False)
    reports = {}
    for name, (u, v) in scores.items():
        c, z = top(fit, tr, u)
        d, w = top(ev, te, v)
        thr = tune(fit, c, z)
        pred = decide(ev, d, w, thr)
        save(ev, pred, a.out / f"{name}.csv")
        cross = np.full(len(fit), "NONE", dtype=object)
        report = {"thresholds": thr, "folds": {}}
        for j in range(5):
            ix = fit.fold.to_numpy() == j
            th = tune(fit[~ix], c[~ix], z[~ix])
            cross[ix] = decide(fit[ix], c[ix], z[ix], th)
            report["folds"][str(j)] = dict(thresholds=th, metrics=metrics(fit[ix], cross[ix]))
        save(fit, cross, a.out / f"{name}_cross.csv")
        report["cross"] = metrics(fit, cross)
        report["seconds_cumulative"] = time.monotonic() - t
        if a.mode == "eval":
            report["val"] = metrics(load(a.data / "val.csv"), pred)
        reports[name] = report
        print(
            name,
            thr,
            "cross",
            round(report["cross"]["macro"], 5),
            "val",
            round(report.get("val", {}).get("macro", 0), 5),
            [round(report.get("val", {}).get(j, {}).get("F1", 0), 4) for j in VERTICALS],
        )
    (a.out / "report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "final"])
    for k in ["data", "cache", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
