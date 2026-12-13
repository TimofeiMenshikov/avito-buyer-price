"""Use the 512-token ensemble only where a 384-token window loses an eligible buyer span."""

import argparse
import time
from pathlib import Path

import pandas as pd

from fusion import fixed, read_logits
from split import buckets, load


def covered(work, name, part):
    root = work / name
    paths = (
        [root / f / "control_2.csv" for f in ("fold0", "fold12", "fold34")]
        if part == "train"
        else [root / "final" / "test_2.csv"]
        if part == "test"
        else [root / "fold0" / "val_2.csv"]
    )
    return pd.concat([read_logits(path) for path in paths], verify_integrity=True).index


def main(args):
    t0 = time.monotonic()
    work = args.private
    final = args.mode == "final"
    end = "_final" if final else ""
    dst = work / ("coverage" + end)
    dst.mkdir(parents=True, exist_ok=True)
    fit = load(args.data / "train.csv")
    if final:
        fit = pd.concat([fit, load(args.data / "val.csv")], ignore_index=True).drop_duplicates("chat_id")
    fit["fold"] = buckets(fit)
    ev = load(args.data / ("test.csv" if final else "val.csv"))
    frames = []
    for file, parts in [
        ("oof.csv", ["train", "val"] if final else ["train"]),
        ("scores.csv", ["test" if final else "val"]),
    ]:
        keys = ["chat_id", "cand"]
        a, b = [
            pd.read_csv(
                work / (name + end) / file, dtype={"chat_id": str, "cand": str}, keep_default_na=False
            )
            for name in ("hybrid", "hybrid_long")
        ]
        assert a[keys].equals(b[keys])
        extra = set()
        for part in parts:
            extra.update(
                covered(work, "span_long", part).difference(covered(work, "span", part)).to_list()
            )
        gained = pd.MultiIndex.from_frame(a[keys]).isin(extra)
        changed = a.chat_id.isin(a.chat_id[gained])
        a["by_dialog"] = a.triple.where(~changed, b.triple)
        a["by_candidate"] = a.triple.where(~gained, b.triple)
        print(parts, "additional spans", int(gained.sum()), "dialogs", int(a.chat_id[gained].nunique()))
        frames.append(a)
    for k in ("by_dialog", "by_candidate"):
        fixed(fit, ev, *frames, k, dst, t0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "final"])
    p.add_argument("--private", type=Path, default=Path("private"))
    p.add_argument("--data", type=Path, default=Path("data"))
    main(p.parse_args())
