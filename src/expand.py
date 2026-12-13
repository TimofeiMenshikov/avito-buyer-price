"""Align updated ruRoberta logits using the new generator, separate from the old feature space."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from expanded import message_candidates
from split import load


def align(d, arr):
    rows = [
        (id, c.text, c.msg_idx, c.start)
        for id, raw in d[["chat_id", "payload"]].itertuples(index=False)
        for i, m in enumerate(json.loads(raw))
        if not m["side"]
        for c in message_candidates(m["text"], i)
    ]
    assert len(rows) == len(arr) and np.isfinite(arr).all(), (len(rows), len(arr))
    tbl = pd.DataFrame(rows, columns=["chat_id", "cand", "msg_idx", "k_start"])
    tbl["rx"] = expit(arr.astype(float))
    return tbl.sort_values("rx", ascending=False, kind="stable").drop_duplicates(["chat_id", "cand"])


def make(w, data):
    r = w / "extended" / "new"
    train = load(data / "train.csv").drop(columns="target")
    val = load(data / "val.csv").drop(columns="target")
    test = load(data / "test.csv")
    for mode, d, e in [("eval", train, val), ("final", pd.concat([train, val], ignore_index=True), test)]:
        a = np.load(r / f"tf_{mode}_4_ruRoberta-large.npz", allow_pickle=False)
        x = align(d, a["oof"])
        y = align(e, a["ev"])
        for k, t in (
            [("dev", x), ("control", x), ("val", y)]
            if mode == "eval"
            else [("fit_final", x), ("test", y)]
        ):
            ids = load(w / "candidates" / (k + ".csv")).chat_id
            fr = t[t.chat_id.isin(ids)]
            old = pd.read_csv(w / "candidates" / (k + "_cand.csv"), dtype=str, keep_default_na=False)
            keys = ["chat_id", "cand"]
            match = old[keys].merge(fr[keys + ["rx"]], how="left", on=keys, validate="one_to_one")
            extra = fr[~pd.MultiIndex.from_frame(fr[keys]).isin(pd.MultiIndex.from_frame(old[keys]))]
            match.to_csv(r / (k + ".csv"), index=False)
            extra.to_csv(r / (k + "_extra.csv"), index=False)
            print(k, len(match), match.rx.isna().sum(), len(extra), extra.chat_id.nunique(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private"))
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    make(a.work, a.data)
