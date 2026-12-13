"""Private evaluation, separated from experiments. Closed query files have no targets."""

import argparse
import json
from pathlib import Path
import pandas as pd
from common import metrics, VERTICALS, load, read


def labeled(work, data, k):
    d, _ = read(work, k)
    if k == "test":
        return d
    if k != "dev":
        gold = load(data / ("train.csv" if k == "control" else "val.csv")).set_index("chat_id")
        d["target"] = d.chat_id.map(gold.target)
        assert not d.target.isna().any()
    return d


def align(f, d):
    a = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("chat_id")
    assert a.index.is_unique and set(a.index) == set(d.chat_id), f
    return a.target_price.reindex(d.chat_id).to_numpy()


def score(d, p):
    y = d.target.to_numpy()
    base = d.base.to_numpy()
    fixed = (p == y) & (y != base)
    lost = (p != y) & (y == base)
    s = metrics(d, p)
    return dict(
        **s,
        changes=int((base != p).sum()),
        fixed=int(fixed.sum()),
        lost=int(lost.sum()),
        delta=s["macro"] - metrics(d, base)["macro"],
    )


def assess(a):
    rows = []
    out = {}
    for k in a.parts:
        d = labeled(a.work, a.data, k)
        out[k] = {}
        models = {"base": d.base.to_numpy()}
        for name in a.names:
            f = a.work / name / (k + ".csv")
            if f.exists():
                models[name] = align(f, d)
        for key, p in models.items():
            r = score(d, p)
            out[k][key] = r
            print(
                k,
                key,
                round(r["macro"], 6),
                "delta",
                round(r["delta"], 5),
                "changed/fixed/lost",
                r["changes"],
                r["fixed"],
                r["lost"],
                [round(r[v]["F1"], 5) for v in VERTICALS],
            )
            for v in VERTICALS:
                rows.append(
                    dict(
                        part=k,
                        experiment=key,
                        vertical=v,
                        **r[v],
                        **{kk: r[kk] for kk in ["macro", "delta", "changes", "fixed", "lost"]},
                    )
                )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(a.out.with_suffix(".csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private/round2"))
    p.add_argument("--data", type=Path, default=Path("Avito_results/data"))
    p.add_argument("--parts", nargs="+", default=["dev", "control", "val"])
    p.add_argument("--out", type=Path, default=Path("private/round2/stats"))
    p.add_argument("names", nargs="+")
    assess(p.parse_args())
