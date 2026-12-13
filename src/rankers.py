"""Estimate candidate scores from two sets of neural encoders and text features."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold

from bench import NON_FEATURES
from ensemble import DS, W
from expanded import message_candidates
from price_extractor import features
from split import load


def tables(mode, family):
    d = load(DS / "train.csv")
    v = load(DS / "val.csv")
    if mode == "final":
        d = pd.concat([d, v], ignore_index=True)
        v = load(DS / "test.csv")
    v = v.drop(columns="target", errors="ignore")
    assert d.chat_id.is_unique and set(d.chat_id).isdisjoint(v.chat_id)
    original = features.message_candidates
    try:
        # The expanded encoder caches use the same generator on both dialogue sides.
        if family == "expanded":
            features.message_candidates = message_candidates
        a = features.build_frame(d, with_target=True)
        b = features.build_frame(v, with_target=False)
    finally:
        features.message_candidates = original
    b = b.drop(columns="label", errors="ignore")
    assert "label" not in b
    enc = W / "encoders" / "artifacts"
    if family == "expanded":
        sources = [
            (W / "extended" / "new" / f"tf_{mode}_4_ruRoberta-large.npz", False),
            (W / "dialog_extended" / f"qwen_{mode}_s0.npz", True),
        ]
    else:
        sources = [
            (enc / f"tf_{mode}_4_Qwen3-8B-Base.npz", False),
            (enc / f"tf_{mode}_4_ruRoberta-large.npz", False),
            (W / "dialog" / "llm" / f"tf_{mode}_4_dlg_Qwen3.5-9B-Base.npz", True),
        ]
    for j, (path, dialogue) in enumerate(sources):
        name = f"encoder_{j}"
        with np.load(path, allow_pickle=False) as scores:
            for frame, part in [(a, "oof"), (b, "ev")]:
                raw = scores[part]
                assert raw.shape == (len(frame),) and np.isfinite(raw).all()
                frame[name] = raw
                frame[name + "_relative"] = frame[name] - frame.groupby("chat_id")[name].transform("max")
                if dialogue:
                    nil = scores[part + "_none"]
                    assert nil.shape == raw.shape and np.isfinite(nil).all()
                    frame[name + "_none"] = nil
    return a, b


def rank(train, query):
    """Fit the two vocabularies and the trees only on the training rows."""
    cols = [key for key in train.columns if key not in NON_FEATURES]
    assert "label" not in cols
    context = CountVectorizer(token_pattern=r"\S+", min_df=5, binary=True, lowercase=False)
    message = CountVectorizer(ngram_range=(1, 2), min_df=10, max_features=20000, binary=True)

    def design(frame, fit):
        dense = sparse.csr_matrix(frame[cols].fillna(0).to_numpy(dtype=np.float32))
        parts = [dense]
        for vec, key in [(context, "ctx"), (message, "msg_bow")]:
            parts.append(vec.fit_transform(frame[key]) if fit else vec.transform(frame[key]))
        return sparse.hstack(parts, format="csr", dtype=np.float32)

    params = dict(
        objective="binary",
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        feature_fraction=0.5,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        verbose=-1,
        seed=42,
        num_threads=8,
    )
    model = lgb.train(params, lgb.Dataset(design(train, True), label=train.label.to_numpy()), 700)
    return model.predict(design(query, False))


def build(mode, family, dest):
    a, b = tables(mode, family)
    name = "extra_score" if family == "expanded" else "lgb"
    keys = ("fit_final", "test") if mode == "final" else ("train", "val")
    folder = dest / family
    folder.mkdir(exist_ok=True, parents=True)

    def store(frame, values, part):
        assert np.isfinite(values).all()
        cols = ["chat_id", "cand"]
        result = frame[cols].assign(**{name: values}).groupby(cols, sort=False, as_index=False).max()
        result.to_csv(folder / (part + ".csv"), index=False)
        print(family, part, len(result), flush=True)

    store(b, rank(a, b), keys[1])
    oof = np.full(len(a), np.nan)
    for tr, ev in GroupKFold(n_splits=5).split(a, groups=a.chat_id):
        assert set(a.chat_id.iloc[tr]).isdisjoint(a.chat_id.iloc[ev])
        oof[ev] = rank(a.iloc[tr], a.iloc[ev])
    store(a, oof, keys[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["eval", "final"])
    parser.add_argument("--out", type=Path, default=W / "rankers")
    args = parser.parse_args()
    for family in ["original", "expanded"]:
        build(args.mode, family, args.out)
