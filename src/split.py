"""Reproducible template-disjoint split. No labels enter the hash."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

SEED = 20261212


def load(path):
    return (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        .drop_duplicates("chat_id")
        .reset_index(drop=True)
    )


def template(payload):
    normalized = [
        (m["side"], re.sub(r"\d+", "#", " ".join(re.findall(r"\w+", (m["text"] or "").lower()))))
        for m in json.loads(payload)
    ]
    return hashlib.sha256((str(SEED) + json.dumps(normalized, ensure_ascii=False)).encode()).hexdigest()


def groups(df):
    return df.payload.map(template)


def buckets(df):
    return groups(df).map(lambda s: int(s[:12], 16) % 5)


def make_split(data, out):
    out.mkdir(exist_ok=True, parents=True)
    train = load(data / "train.csv")
    g = groups(train)
    fold = buckets(train)
    assert g[fold == 0].isin(g[fold != 0]).sum() == 0
    d = pd.DataFrame(dict(chat_id=train.chat_id, group=g, fold=fold))
    d.to_csv(out / "folds.csv", index=False)
    print(
        "Split",
        SEED,
        hashlib.sha256((out / "folds.csv").read_bytes()).hexdigest(),
        fold.value_counts().to_dict(),
    )
    train[fold != 0].to_csv(out / "dev.csv", index=False)
    train[fold == 0].drop(columns="target").to_csv(out / "control.csv", index=False)
    for s in ("val", "test"):
        load(data / (s + ".csv")).drop(columns="target", errors="ignore").to_csv(
            out / (s + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("private"))
    a = p.parse_args()
    make_split(a.data, a.out)
