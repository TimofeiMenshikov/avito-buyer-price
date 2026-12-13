"""Predict exact buyer prices and evaluate the final system."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench import metrics
from ensemble import DS
from rare_forms import predict as expanded
from services import matrix, recover
from split import load
from validation import audit, call, clustered, file_info, oof, partition, summary


def vertical(d, c, q, z):
    original = expanded(d, c, q, z)
    service = recover(d, c, q, z)
    return np.where(q.vertical.eq("Services"), service, original)


def make(out):
    d, c = matrix("fit_final")
    q, z = matrix("test")
    assert set(d.chat_id).isdisjoint(q.chat_id)
    assert "target" not in q and q.chat_id.equals(load(DS / "test.csv").chat_id)
    p = call(vertical, d, c, q, z)
    checks = audit(vertical, d, c, q, z, p)
    assert not any(checks.values())
    info = file_info(q, p, out / "answer.csv")
    info.update(method="vertical", checks=checks)
    (out / "check.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def evaluate(out):
    report = {}
    for part in ["dev", "control", "val", "fit_final"]:
        if part in ("dev", "fit_final"):
            d, c = matrix(part)
            q = d
            p = oof(vertical, d, c, d.fold.to_numpy())
        else:
            q, z = matrix(part)
            assert "target" not in q and set(q.chat_id).isdisjoint(d.chat_id)
            p = call(vertical, d, c, q, z)
            truth = load(DS / ("val.csv" if part == "val" else "train.csv")).set_index("chat_id").target
            q["target"] = q.chat_id.map(truth)
            assert q.target.notna().all()
        base = q.anchor.to_numpy()
        info = summary(q, base, p)
        info["vs_baseline"] = clustered(q, base, p, partition(q, "buyer")[0])
        if part in ["dev", "fit_final"]:
            info["fold_deltas"] = {}
            for i in sorted(q.fold.unique()):
                m = q.fold.eq(i).to_numpy()
                info["fold_deltas"][str(i)] = (
                    metrics(q[m], p[m])["macro"] - metrics(q[m], base[m])["macro"]
                )
        print(part, info["macro"], info["delta"], info.get("fold_deltas"), flush=True)
        report[part] = info
    (out / "scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    make(args.out)
    if args.eval:
        evaluate(args.out)
