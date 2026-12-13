"""Paired bootstrap over groups of buyer messages."""

import pandas as pd
import numpy as np
from bench import VERTICALS

SEED = 98761


def totals(d, p):
    y = d.target.to_numpy()
    a = np.stack([d.vertical.to_numpy() == v for v in VERTICALS], axis=1)
    return np.stack(
        [a & (p != "NONE")[:, None], a & (y != "NONE")[:, None], a & ((p == y) & (p != "NONE"))[:, None]],
        axis=-1,
    ).astype(int)


def score(x):
    return 2 * x[..., 2] / np.maximum(1, x[..., 0] + x[..., 1])


def clustered(d, a, b, groups):
    idx, labels = pd.factorize(groups)
    table = np.stack([totals(d, a), totals(d, b)], axis=1)
    pack = np.zeros((len(labels), 2, 4, 3), int)
    np.add.at(pack, idx, table)
    flat, count = np.unique(pack.reshape(len(pack), -1), axis=0, return_counts=True)
    draws = 20000
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(len(labels), count / count.sum(), size=draws) @ flat
    res = score(sample.reshape(-1, 2, 4, 3))
    diff = res[:, 1] - res[:, 0]
    loo = score(pack.sum(0)[None] - pack).mean(axis=-1)
    orig = score(pack.sum(0)).mean(axis=-1)

    def ci(a):
        return np.quantile(a, [0.025, 0.975]).tolist()

    return dict(
        seed=SEED,
        draws=draws,
        groups=len(pack),
        base=orig[0],
        forms=orig[1],
        delta=orig[1] - orig[0],
        interval=ci(res[:, 1].mean(axis=-1)),
        delta_interval=ci(diff.mean(axis=1)),
        per_vertical={
            v: dict(forms_ci=ci(res[:, 1, i]), delta_ci=ci(diff[:, i])) for i, v in enumerate(VERTICALS)
        },
        drop_one_min=float(np.min(loo[:, 1] - loo[:, 0])),
        drop_one_max=float(np.max(loo[:, 1] - loo[:, 0])),
    )
