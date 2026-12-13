"""One class for each distinct buyer substring; an additional class for abstaining."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from split import load, buckets
from bench import top, metrics
from rival import candidates, train, CUTOFF
from fusion import add_spans, fixed


def enrich(fr, x):
    for k in ("s1", "s2"):
        val = fr[k].fillna(0.0).clip(-9, 9)
        x[k] = val
        x[k + "_relative"] = fr[k + "_rel"].fillna(0.0).clip(-9, 0)
        x[k + "_sigmoid"] = expit(val)
        ex = np.exp(val) * fr.span_known
        x[k + "_softmax"] = ex / (1 + ex.groupby(fr.chat_id).transform("sum"))
        x[k + "_diff"] = x[k + "_sigmoid"] - fr.prob
    x["covered"] = fr.span_known
    x["move"] = fr.span_change.fillna(0.0).clip(-6, 6)
    return x


def saved(fr, path, key):
    t = pd.read_csv(path, keep_default_na=False, dtype={"chat_id": str, "cand": str})
    z = t.groupby(["chat_id", "cand"], sort=False)[key].max()
    result = z.reindex(pd.MultiIndex.from_frame(fr[["chat_id", "cand"]])).to_numpy()
    assert np.isfinite(result).all()
    return result


def run(a):
    t0 = time.monotonic()
    work = a.private
    a.out.mkdir(exist_ok=True, parents=True)
    fit = load(a.data / "train.csv")
    if a.mode == "final":
        fit = (
            pd.concat([fit, load(a.data / "val.csv")], ignore_index=True)
            .drop_duplicates("chat_id")
            .reset_index(drop=True)
        )
    fit["fold"] = buckets(fit)
    ev = load(work / ("val.csv" if a.mode == "eval" else "test.csv"))
    assert "target" not in ev
    a.span = work / a.span_dir
    b = work / ("bench" if a.mode == "eval" else "bench_final")
    f = work / ("fusion" + a.suffix + ("" if a.mode == "eval" else "_final"))
    u, x = candidates(fit, b / "oof.csv")
    v, y = candidates(ev, b / "scores.csv")
    u["label"] = u.cand == u.chat_id.map(fit.set_index("chat_id").target)
    fold = u.chat_id.map(fit.set_index("chat_id").fold).to_numpy()
    add_spans(u, v, a)
    x, y = enrich(u, x), enrich(v, y)
    assert list(x) == list(y)
    for k in range(5):
        ix = fold == k
        scores = train(u, x, ~ix, u[ix], x[ix])
        u.loc[ix, "pointer_rank"] = scores["mean"]
    v["pointer_rank"] = train(u, x, np.ones(len(u), bool), v, y)["mean"]
    for df, file in [(u, "oof.csv"), (v, "scores.csv")]:
        df["rival"] = saved(df, work / "rival" / a.mode / file, "mean")
        df["boost"] = saved(df, f / file, "boost")
        df["paired_rank"] = (df.pointer_rank + df.rival) / 2
        df["triple"] = (df.pointer_rank + df.rival + df.boost) / 3
        df["span_mix"] = 0.75 * df.rival + 0.25 * expit(df.s2).fillna(df.rival)
        df[["chat_id", "cand", "rival", "pointer_rank", "paired_rank", "triple", "span_mix"]].to_csv(
            a.out / file, index=False
        )
    # Choose the method exclusively on training predictions BEFORE loading validation targets.
    keys = ["rival", "pointer_rank", "paired_rank", "triple", "span_mix"]
    training = {}
    for k in keys:
        c, z = top(fit, u, u[k].to_numpy())
        training[k] = metrics(fit, np.where(z >= CUTOFF, c, "NONE"))["macro"]
    winner = max(keys, key=training.get)
    if a.mode == "final":
        winner = json.loads((work / ("hybrid" + a.suffix) / "selection.json").read_text())["method"]
    result = dict(method=winner, cross=training, seconds=time.monotonic() - t0)
    (a.out / "selection.json").write_text(json.dumps(result, indent=2))
    if a.mode == "eval":
        target = load(a.data / "val.csv").set_index("chat_id").target
        ev["target"] = ev.chat_id.map(target)
    for key in keys:
        fixed(fit, ev, u, v, key, a.out, t0)
    from compare import report

    report(fit, ev, u.assign(score=u.triple), v.assign(score=v.triple), "tuned", a.out, t0)
    (a.out / "answer.csv").write_bytes((a.out / (winner + ".csv")).read_bytes())
    print("Choice", winner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "final"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--private", type=Path, default=Path("private"))
    p.add_argument("--span-dir", default="span")
    p.add_argument("--suffix", default="")
    a = p.parse_args()
    a.out = a.private / ("hybrid" + a.suffix + ("" if a.mode == "eval" else "_final"))
    with threadpool_limits(limits=2):
        run(a)
