"""Align saved dialog logits with the existing, unmodified candidate order."""

import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split import load
from price_extractor.features import dialog_candidates


def read(w, k):
    final = k in ("fit_final", "test")
    part = "ev" if k in ("val", "test") else "oof"
    mode = "final" if final else "eval"
    path = w / "round4" / "llm" / f"tf_{mode}_4_dlg_Qwen3.5-9B-Base.npz"
    a = np.load(path, allow_pickle=False)
    file = "scores.csv" if part == "ev" else "oof.csv"
    fr = pd.read_csv(w / ("bench_final" if final else "bench") / file, dtype=str, keep_default_na=False)
    assert len(fr) == len(a[part])
    arr = np.exp(a[part].astype(float))
    none = a[part + "_none"].astype(float)
    assert np.isfinite(arr).all() and (none >= 0).all() and (none <= 1.00001).all()
    fr["raw"] = arr
    fr["none"] = none
    assert (fr.groupby("chat_id").none.nunique() == 1).all()
    norm = fr.groupby("chat_id").raw.transform("sum").to_numpy() + none
    if part == "oof":
        assert np.max(abs(norm - 1)) < 0.0001
    fr["dlg"] = arr / norm
    fr["dnone"] = none / norm
    fr["dmax"] = fr.dlg
    a = (
        fr.groupby(["chat_id", "cand"], sort=False)
        .agg(dlg=("dlg", "sum"), dnone=("dnone", "first"), dmax=("dmax", "max"))
        .reset_index()
    )
    return fr, a


def make(w, data):
    r = w / "round4" / "llm"
    for k in ("train", "val", "fit_final", "test"):
        docs = load(data / ("train.csv" if k == "fit_final" else k + ".csv"))
        if k == "fit_final":
            docs = pd.concat([docs, load(data / "val.csv")], ignore_index=True)
        fr, a = read(w, k)
        expected = [
            (row.chat_id, c.text, str(c.msg_idx), str(c.start))
            for row in docs[["chat_id", "payload"]].itertuples()
            for c in dialog_candidates(row.payload)[1]
        ]
        assert expected == list(
            fr[["chat_id", "cand", "msg_idx", "k_start"]].itertuples(index=False, name=None)
        )
        for tag in ("dev", "control") if k == "train" else [k]:
            old = pd.read_csv(w / "round2" / (tag + "_cand.csv"), dtype=str, keep_default_na=False)
            new = old[["chat_id", "cand"]].merge(
                a, on=["chat_id", "cand"], how="left", validate="one_to_one"
            )
            assert not new.isna().any().any()
            new.to_csv(r / (tag + ".csv"), index=False)
            print(tag, len(new), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private"))
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    make(a.work, a.data)
