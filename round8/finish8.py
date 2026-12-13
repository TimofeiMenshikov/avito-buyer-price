"""Generate the frozen blend directly from the original pipeline and two expanded caches."""

from pathlib import Path
import json, argparse
import numpy as np
from eight import source, W, DS, align, load, save, metrics, clustered, partition
from lab import inputs, scored
from m39 import predict as predict_m39
from verify import check


def predict(k):
    q, z = inputs(W, k)
    test = k in ("test", "fit_final")
    hold = k in ("val", "test")
    p0 = predict_m39(None, None, q, z)
    t = source("final" if test else "eval", "ev" if hold else "oof")
    t = t[t.chat_id.isin(q.chat_id)]
    keys = ["chat_id", "cand"]
    x = z[keys + ["base"]].merge(t[keys + ["new", "xr"]], how="outer", on=keys, validate="one_to_one")
    assert x.new.notna().all()
    x["weight"] = 0.4 * x.base.fillna(x.xr) + 0.6 * x.new

    def score(y):
        return scored(q.drop(columns="target", errors="ignore"), y, y.weight, threshold=0.40)

    p = score(x)
    assert np.array_equal(p, score(x.sample(frac=1.0, random_state=2026)))
    return q, p, p0


def compare(d, p, b):
    y = d.target.to_numpy()
    a = metrics(d, p)
    r = metrics(d, b)
    return dict(
        n=len(d),
        m39=r,
        fresh=a,
        delta=a["macro"] - r["macro"],
        changed=int((p != b).sum()),
        fixed=int(((p == y) & (b != y)).sum()),
        lost=int(((p != y) & (b == y)).sum()),
        ci=clustered(d, b, p, partition(d, "buyer")[0])["delta_interval"],
    )


def run(out, bench, final):
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for k in ("dev", "control", "val"):
        q, p, b = predict(k)
        if bench is not None:
            assert np.array_equal(p, align(bench / "fresh" / (k + ".csv"), q))
            assert np.array_equal(b, align(bench / "anchor" / (k + ".csv"), q))
        if k != "dev":
            targets = load(DS / ("val.csv" if k == "val" else "train.csv")).set_index("chat_id").target
            q["target"] = q.chat_id.map(targets)
            assert not q.target.isna().any()
        stats[k] = compare(q, p, b)
        print(k, round(stats[k]["fresh"]["macro"], 7), flush=True)
    (out / "replay_eval.json").write_text(json.dumps(stats, indent=2))
    if not final:
        return
    d, p, b = predict("fit_final")
    report = compare(d, p, b)
    t, y, old = predict("test")
    assert set(d.chat_id).isdisjoint(t.chat_id) and "target" not in t
    raw = load(DS / "test.csv")
    assert t.chat_id.equals(raw.chat_id)
    report["changes_on_test"] = {
        v: int(((t.vertical == v) & (y != old)).sum()) for v in t.vertical.unique()
    }
    dest = out / "fresh"
    dest.mkdir(exist_ok=True)
    tmp = dest / "pending.csv"
    save(t, y, tmp)
    report["validation"] = check(DS / "test.csv", tmp)
    assert report["validation"]["rows"] == len(t)
    report["oof_gain_positive"] = bool(report["delta"] > 0)
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    final_path = dest / "answer.csv"
    if final_path.exists() and final_path.read_bytes() != tmp.read_bytes():
        raise FileExistsError("Refusing to overwrite an existing different prediction")
    tmp.replace(final_path)
    print("OOF gain", report["delta"], "submission check", report["validation"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bench", type=Path)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    run(a.out, a.bench, a.final)
