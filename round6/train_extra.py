"""Fit the second ruRoberta on an enlarged pool. Keep the original caches untouched."""

import argparse, sys
from pathlib import Path

# Keep the GPU environment's standard six module available to transformers.
here = Path(__file__).resolve().parent
sys.path[:] = [str(here.parent)] + [p for p in sys.path if Path(p).resolve() != here]
import numpy as np
import pandas as pd
from round6.expanded import message_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from price_extractor import features
from split import load


def train(work, data):
    from price_extractor.tf_scorer import oof_and_holdout, model_tag

    assert model_tag() == "ruRoberta-large"
    features.message_candidates = message_candidates
    dst = work / "round6" / "new"
    dst.mkdir(parents=True, exist_ok=True)
    t, v, e = [load(data / (k + ".csv")) for k in ("train", "val", "test")]
    for mode, d, q in [
        ("eval", t, v.drop(columns="target")),
        ("final", pd.concat([t, v], ignore_index=True), e),
    ]:
        path = dst / f"tf_{mode}_4_ruRoberta-large.npz"
        if path.exists():
            raise FileExistsError(path)
        a, b = features.build_frame(d, with_target=True), features.build_frame(q, with_target=False)
        x, y = oof_and_holdout(a, b, n_splits=4)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.savez(path, oof=x, ev=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private"))
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    train(a.work, a.data)
