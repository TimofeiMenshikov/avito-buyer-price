"""Train either cross-encoder and save its out-of-fold and holdout logits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from price_extractor import features
from price_extractor.tf_scorer import model_tag, oof_and_holdout
from split import load


def train(mode, expanded):
    root = Path("private")
    if expanded:
        from expanded import message_candidates

        features.message_candidates = message_candidates
        folder = root / "extended/new"
    else:
        folder = root / "encoders/artifacts"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"tf_{mode}_4_{model_tag()}.npz"
    if path.exists():
        raise FileExistsError(path)
    train = load(Path("data/train.csv"))
    val = load(Path("data/val.csv"))
    if mode == "eval":
        d, q = train, val.drop(columns="target")
    else:
        d = pd.concat([train, val], ignore_index=True).drop_duplicates("chat_id").reset_index(drop=True)
        q = load(Path("data/test.csv"))
    assert set(d.chat_id).isdisjoint(q.chat_id) and "target" not in q
    a = features.build_frame(d, with_target=True)
    b = features.build_frame(q, with_target=False)
    x, y = oof_and_holdout(a, b, n_splits=4)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.savez(path, oof=x, ev=y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["eval", "final"])
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    train(args.mode, args.expanded)
