"""Out-of-fold scoring and invariance checks."""

import numpy as np
import pandas as pd
from core import call


def audit(fn, d, c, q, z, ref):
    rng = np.random.default_rng(55031)

    def remap(x, y, prefix):
        ids = {old: f"{prefix}{j:08d}" for j, old in zip(rng.permutation(len(x)), x.chat_id)}
        return x.assign(chat_id=x.chat_id.map(ids)), y.assign(chat_id=y.chat_id.map(ids))

    alt = call(fn, *remap(d, c, "a"), *remap(q, z, "b"))
    ix = rng.permutation(len(q))
    perm = call(fn, d, c, q.iloc[ix], z.sample(frac=1.0, random_state=630))
    poisoned = call(fn, d, c, q.assign(target="invalid"), z)
    return dict(
        ids=int((alt != ref).sum()), order=int((perm != ref[ix]).sum()), label=int((poisoned != ref).sum())
    )


def oof(fn, d, c, g):
    cols = d.chat_id
    by = pd.Series(g, index=cols)
    idx = c.chat_id.map(by).to_numpy()
    assert np.isfinite(idx).all()
    pred = np.full(len(d), "", object)
    for i in sorted(set(g)):
        m = g == i
        n = idx == i
        pred[m] = call(fn, d[~m], c[~n], d[m], c[n])
    assert all(pred)
    return pred
