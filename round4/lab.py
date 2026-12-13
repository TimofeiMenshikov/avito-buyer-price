"""One protocol for development and locked evaluation. No access to reader labels."""

import argparse, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))
from common import read, metrics, save, VERTICALS as VERTICALS
from evaluate import align


def inputs(w, k):
    d, c = read(w / "round2", k)
    extra = w / "round4" / "llm" / (k + ".csv")
    if extra.exists():
        t = pd.read_csv(extra, dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        assert t[["chat_id", "cand"]].equals(c[["chat_id", "cand"]])
        c[["dlg", "dnone", "dmax"]] = t[["dlg", "dnone", "dmax"]]
    f = w / "round2" / "forms" / (k + ".csv")
    if k == "fit_final":
        import h04, h07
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
                h04.predict(fit, tc, query, qc),
                np.asarray(h07.predict(None, None, query, qc)),
            )
        d["form"] = form
    else:
        d["form"] = align(f, d)
    return d, c


def check(q, p):
    assert p.shape == (len(q),)
    for i in np.flatnonzero(p != q.form.to_numpy()):
        v = p[i]
        assert isinstance(v, str) and v and v == v.strip(), int(i)
        assert v == "NONE" or any(not m["side"] and v in m["text"] for m in json.loads(q.payload.iat[i])), (
            int(i)
        )
    return p


def call(fn, d, c, q, z):
    args = [
        x.drop(columns=["fold"], errors="ignore").reset_index(drop=True).copy()
        for x in (d, c, q.drop(columns="target", errors="ignore"), z)
    ]
    with threadpool_limits(limits=1):
        p = np.asarray(fn(*args), dtype=object)
    return check(q, p)


def run(fn, num, method):
    t = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private"))
    p.add_argument("--stage", choices=["dev", "control", "val", "test"], default="dev")
    a = p.parse_args()
    w = a.work
    f = w / "round4" / ("m" + num)
    f.mkdir(exist_ok=True, parents=True)
    d, c = inputs(w, "dev" if a.stage != "test" else "fit_final")
    info = {"method": method}
    if a.stage == "dev":
        b = d.form.to_numpy()
        pred = b.copy()
        deltas = []
        for i in [1, 2, 3, 4]:
            m = d.fold == i
            n = c.fold == i
            pred[m] = call(fn, d[~m], c[~n], d[m], c[n])
            deltas.append(metrics(d[m], pred[m])["macro"] - metrics(d[m], b[m])["macro"])
        result = metrics(d, pred)
        delta = result["macro"] - metrics(d, b)["macro"]
        info.update(delta=delta, folds=deltas, stats=result, changes=int((pred != b).sum()))
        q = d
        print(
            num,
            "macro %.6f gain %+.6f" % (result["macro"], delta),
            "edits",
            info["changes"],
            "folds",
            np.round(deltas, 5),
        )
    else:
        q, z = inputs(w, a.stage)
        pred = call(fn, d, c, q, z)
        info["changes"] = int((pred != q.form.to_numpy()).sum())
    save(q, pred, f / (a.stage + ".csv"))
    info["seconds"] = time.monotonic() - t
    (f / (a.stage + ".json")).write_text(json.dumps(info, ensure_ascii=False, indent=2))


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
