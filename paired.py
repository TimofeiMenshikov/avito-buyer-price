"""Paired bootstrap within verticals. Includes NONE/NONE and wrong-price events."""

import argparse
import json
from pathlib import Path
import numpy as np
from bench import load, metrics, VERTICALS


def predictions(file, d):
    p = load(file).set_index("chat_id")
    assert set(p.index) == set(d.chat_id)
    return p[next(k for k in ("target_price", "pred", "prediction") if k in p)].reindex(d.chat_id).to_numpy()


def paired(d, base, candidate, seed=20261212, n=20000):
    rng = np.random.default_rng(seed)
    t = d.target.to_numpy()
    cols = np.column_stack(
        [
            t != "NONE",
            base != "NONE",
            (base == t) & (t != "NONE"),
            candidate != "NONE",
            (candidate == t) & (t != "NONE"),
        ]
    ).astype(int)
    scores = np.zeros((n, 2))
    changes = {}
    for v in VERTICALS:
        mask = d.vertical.to_numpy() == v
        states, count = np.unique(cols[mask], axis=0, return_counts=True)
        sampled = rng.multinomial(int(mask.sum()), count / count.sum(), size=n) @ states
        for j in range(2):
            scores[:, j] += 0.5 * sampled[:, 2 + 2 * j] / np.maximum(1, sampled[:, 0] + sampled[:, 1 + 2 * j])
        changes[v] = dict(
            changed=int((mask & (base != candidate)).sum()),
            fixed=int((mask & (base != t) & (candidate == t)).sum()),
            lost=int((mask & (base == t) & (candidate != t)).sum()),
        )
    result = metrics(d, candidate)
    delta = scores[:, 1] - scores[:, 0]
    return dict(
        result=result,
        changes=changes,
        seed=seed,
        draws=n,
        delta=result["macro"] - metrics(d, base)["macro"],
        delta_95=np.quantile(delta, [0.025, 0.975]).tolist(),
        macro_95=np.quantile(scores[:, 1], [0.025, 0.975]).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("paths", nargs="+", type=Path)
    a = p.parse_args()
    d = load(a.val)
    b = predictions(a.base, d)
    results = {}
    for path in a.paths:
        r = paired(d, b, predictions(path, d))
        print(path, round(r["result"]["macro"], 5), round(r["delta"], 5), np.round(r["delta_95"], 5))
        results[str(path)] = r
    a.out.write_text(json.dumps(results, indent=2))
