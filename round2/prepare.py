"""Build feature tables from *out-of-fold* or genuinely unlabelled candidate scores."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from span_coverage import covered
from split import load, buckets
from paired import predictions


def table(root, part):
    final = part in ("fit_final", "test")
    test = part in ("val", "test")
    tail = "_final" if final else ""
    file = "scores.csv" if test else "oof.csv"

    def read(name):
        return pd.read_csv(root / name / file, dtype={"chat_id": str, "cand": str}, keep_default_na=False)

    cols = ["chat_id", "cand"]
    a = read("hybrid" + tail)
    b = read("hybrid_long" + tail)
    assert a[cols].equals(b[cols])
    for key in ["pointer_rank", "triple"]:
        a[key + "_long"] = b[key]
    parts = ["train", "val"] if part == "fit_final" else [part]
    extra = set()
    for k in parts:
        extra.update(covered(root, "span_long", k).difference(covered(root, "span", k)).to_list())
    a["extended"] = pd.MultiIndex.from_frame(a[cols]).isin(extra)
    a["base"] = a.triple.where(~a.extended, a.triple_long)

    def join(name, fields, rename):
        t = read(name)
        return a.merge(
            t.groupby(cols, sort=False)[fields].max().reset_index().rename(columns=rename),
            how="left",
            on=cols,
            validate="one_to_one",
        )

    a = join("fusion" + tail, ["q", "r", "trees", "boost", "span"], {})
    a = join("fusion_long" + tail, ["boost", "span"], {"boost": "boost_long", "span": "span_long"})
    a = join(
        "rival/" + ("final" if final else "eval"),
        ["msg_idx", "k_start", "softmax", "trees"],
        {"trees": "rival_tree"},
    )
    assert not a.isna().any().any()
    return a


def prepare(data, work):
    root = work / "round2"
    root.mkdir(exist_ok=True, parents=True)
    train = load(data / "train.csv")
    val = load(data / "val.csv")
    for s in ["train", "val", "test", "fit_final"]:
        d = {
            "train": train,
            "val": val.drop(columns="target"),
            "fit_final": pd.concat([train, val], ignore_index=True),
            "test": load(data / "test.csv"),
        }[s].copy()
        d["fold"] = buckets(d) if s in ["train", "fit_final"] else (-1 if s == "val" else -2)
        c = table(work, s)
        f = (
            c.assign(score=c.base)
            .sort_values("score", ascending=False, kind="stable")
            .drop_duplicates("chat_id")
            .set_index("chat_id")
        )
        d["best"] = d.chat_id.map(f.cand).fillna("NONE")
        d["prob"] = d.chat_id.map(f.score).fillna(0.0)
        d["base"] = d.best.where(d.prob >= 0.40, "NONE")
        ref = (
            work
            / ("coverage_final" if s in ("fit_final", "test") else "coverage")
            / ("by_candidate_cross.csv" if s in ["fit_final", "train"] else "by_candidate.csv")
        )
        assert (d.base.to_numpy() == predictions(ref, d)).all()
        c["fold"] = c.chat_id.map(d.set_index("chat_id").fold)
        c["vertical"] = c.chat_id.map(d.set_index("chat_id").vertical)
        for tag, mask in (
            [("dev", d.fold != 0), ("control", d.fold == 0)] if s == "train" else [(s, np.ones(len(d), bool))]
        ):
            block = d[mask].copy()
            if tag == "control":
                block = block.drop(columns="target")
            block.to_csv(root / f"{tag}.csv", index=False)
            c[c.chat_id.isin(block.chat_id)].to_csv(root / f"{tag}_cand.csv", index=False)
            print(
                tag,
                len(block),
                block[block.prob.between(0.035, 0.90)].vertical.value_counts().to_dict(),
                flush=True,
            )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("Avito_results/data"))
    p.add_argument("--work", type=Path, default=Path("private"))
    a = p.parse_args()
    prepare(a.data, a.work)
