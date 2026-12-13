"""Common protocol for candidate re-ranking. Validation labels are kept out of this module."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bench import VERTICALS as VERTICALS
from bench import metrics, save
from bench import top as top
from split import SEED as SEED
from split import load


def read(w, k):
    d = load(w / (k + ".csv"))
    d["prob"] = d.prob.astype(float)
    d["fold"] = d.fold.astype(int)
    c = pd.read_csv(w / (k + "_cand.csv"), dtype={"chat_id": str, "cand": str}, keep_default_na=False)
    return d, c


def run(predict, num, method):
    t = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    p.add_argument("--work", type=Path, default=Path("private/candidates"))
    a = p.parse_args()
    w = a.work
    dst = w / num
    dst.mkdir(parents=True, exist_ok=True)
    d, c = read(w, "fit_final" if a.final else "dev")
    stats = {"method": method}

    def call(tr, tc, q, qc):
        q = q.drop(columns="target", errors="ignore").reset_index(drop=True)
        with threadpool_limits(limits=2):
            pred = np.asarray(
                predict(
                    tr.reset_index(drop=True).copy(),
                    tc.reset_index(drop=True).copy(),
                    q.copy(),
                    qc.reset_index(drop=True).copy(),
                )
            )
        assert pred.shape == (len(q),)
        for r, v in zip(q.itertuples(), pred):
            assert isinstance(v, str) and v and v == v.strip()
            if v != "NONE":
                assert any(not m["side"] and v in m["text"] for m in json.loads(r.payload))
        return pred

    if not a.final:
        assert set(d.fold.astype(int)) == {1, 2, 3, 4}
        d["fold"] = d.fold.astype(int)
        pred = np.full(len(d), "NONE", dtype=object)
        stats["folds"] = {}
        for i in [1, 2, 3, 4]:
            m = d.fold == i
            n = c.fold == i
            pred[m] = call(d[~m], c[~n], d[m], c[n])
            stats["folds"][str(i)] = metrics(d[m], pred[m])
        save(d, pred, dst / "dev.csv")
        stats["base"] = metrics(d, d.base)
        stats["dev"] = metrics(d, pred)
        stats["changes"] = int((pred != d.base).sum())
        print(
            num,
            stats["base"]["macro"],
            stats["dev"]["macro"],
            stats["changes"],
            [round(stats["dev"][v]["F1"], 5) for v in VERTICALS],
            flush=True,
        )
    for k in ["test"] if a.final else ["control", "val"]:
        q, qc = read(w, k)
        pred = call(d, c, q, qc)
        save(q, pred, dst / (k + ".csv"))
        stats[k + "_changes"] = int((pred != q.base).sum())
    stats["seconds"] = time.monotonic() - t
    (dst / ("final.json" if a.final else "report.json")).write_text(
        json.dumps(stats, ensure_ascii=False, indent=2)
    )
    print("done", round(stats["seconds"], 2))


def align(f, d):
    a = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("chat_id")
    assert a.index.is_unique and set(a.index) == set(d.chat_id), f
    return a.target_price.reindex(d.chat_id).to_numpy()


def choose(base, right_edge, expanded):
    return np.where(expanded != base, expanded, right_edge)


def main(w):
    dest = w / "forms"
    dest.mkdir(exist_ok=True, parents=True)
    for k in ("dev", "control", "val", "test"):
        d, _ = read(w, k)
        f = k + ".csv"
        p = choose(d.base.to_numpy(), align(w / "boundary" / f, d), align(w / "price_words" / f, d))
        save(d, p, dest / f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("private/candidates"))
    main(parser.parse_args().work)
