"""Check whether both rankers reject all prices in a Services dialogue."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bench import metrics
from ensemble import DS, W
from predict import vertical
from services import matrix
from split import load
from validation import audit, call, file_info, oof


def materialize(part, root):
    q, z = matrix(part)
    stem = "train" if part in ("dev", "control") else part
    keys = ["chat_id", "cand"]
    assert q.chat_id.is_unique and not z.duplicated(keys).any()
    for folder, col in ((root / "original", "lgb"), (root / "expanded", "extra_score")):
        v = pd.read_csv(
            folder / (stem + ".csv"),
            dtype={"chat_id": str, "cand": str},
            keep_default_na=False,
        )
        assert set(v.columns) == set(keys + [col]) and not v.duplicated(keys).any()
        v = v[v.chat_id.isin(q.chat_id)]
        assert v[col].between(0, 1).all()
        before = z[keys].copy()
        z = z.drop(columns=col, errors="ignore").merge(
            v, on=keys, sort=False, how="left", validate="one_to_one"
        )
        assert z[keys].equals(before)
        if col == "lgb":
            # The original reader cannot score newly generated spellings.
            assert z.loc[~z.added, col].notna().all()
            z[col] = z[col].fillna(0.0)
        else:
            assert len(v) == len(z) and z[col].notna().all()
    return q, z


def predict(d, c, q, z):
    p = vertical(d, c, q, z).copy()
    # Discard only previously selected prices seen by both candidate generators.
    best = z.groupby("chat_id")[["lgb", "extra_score"]].max().max(axis=1)
    proposal = pd.Series(p, index=q.chat_id)
    selected = z[z.cand.eq(z.chat_id.map(proposal)) & ~z.added].set_index("chat_id")
    veto = q.vertical.eq("Services") & q.chat_id.map(best).lt(0.10)
    veto &= q.chat_id.map(selected.mix8).lt(0.30)
    p[veto.to_numpy()] = "NONE"
    return p


def make(args):
    d, c = materialize("fit_final", args.rankers)
    q, z = materialize("test", args.rankers)
    assert q.chat_id.equals(load(DS / "test.csv").chat_id) and "target" not in q
    assert set(d.chat_id).isdisjoint(q.chat_id)
    old = call(vertical, d, c, q, z)
    p = call(predict, d, c, q, z)
    changes = q.vertical[p != old].value_counts().to_dict()
    assert set(changes).issubset({"Services"}) and (p[p != old] == "NONE").all()
    checks = audit(predict, d, c, q, z, p)
    assert not any(checks.values()), checks
    info = file_info(q, p, args.out / "answer.csv")
    info.update(
        method="precision",
        max_ranker=0.10,
        max_mix=0.30,
        checks=checks,
        vs_vertical=changes,
    )
    (args.out / "check.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def evaluate(args):
    result = {}
    for part in ["dev", "control", "val", "fit_final"]:
        if part in ["dev", "fit_final"]:
            d, c = materialize(part, args.rankers)
            q = d
            p = oof(predict, d, c, d.fold.to_numpy())
            base = oof(vertical, d, c, d.fold.to_numpy())
        else:
            q, z = materialize(part, args.rankers)
            p = call(predict, d, c, q, z)
            base = call(vertical, d, c, q, z)
            src = load(DS / ("val.csv" if part == "val" else "train.csv")).set_index("chat_id").target
            q["target"] = q.chat_id.map(src)
            assert q.target.notna().all()
        met = metrics(q, p)
        result[part] = dict(
            macro=met["macro"],
            delta=met["macro"] - metrics(q, base)["macro"],
            services=met["Services"],
            changes=int((p != base).sum()),
        )
        print(part, result[part], flush=True)
        (args.out / "scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rankers", type=Path, default=W / "rankers")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    make(args)
    if args.eval:
        evaluate(args)
