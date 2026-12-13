"""Checks for out-of-fold predictions, file alignment and the change in Macro-F1."""

import hashlib
import json
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bench import VERTICALS, metrics, save
from ensemble import DS
from forms import align
from split import buckets, groups, load
from verify import check as verify_csv


def check(q, p):
    assert p.shape == (len(q),)
    for i in np.flatnonzero(p != q.form.to_numpy()):
        v = p[i]
        assert isinstance(v, str) and v and v == v.strip(), int(i)
        assert v == "NONE" or any(
            not m["side"] and v in m["text"] for m in json.loads(q.payload.iat[i])
        ), int(i)
    return p


def call(fn, d, c, q, z):
    args = [
        x.drop(columns=["fold"], errors="ignore").reset_index(drop=True).copy()
        for x in (d, c, q.drop(columns="target", errors="ignore"), z)
    ]
    with threadpool_limits(limits=1):
        p = np.asarray(fn(*args), dtype=object)
    return check(q, p)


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
        ids=int((alt != ref).sum()),
        order=int((perm != ref[ix]).sum()),
        label=int((poisoned != ref).sum()),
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


def partition(d, spec):
    if spec == "full":
        family = groups(d).to_numpy()
        folds = buckets(d).to_numpy()
    else:

        def key(raw):
            strings = [
                " ".join(re.findall(r"\w+", m["text"].lower())) for m in json.loads(raw) if not m["side"]
            ]
            text = " ".join(re.sub(r"\d+", "#", s) for s in strings).strip()
            if spec == "opening":
                text = " ".join(text.split()[:10])
            return hashlib.sha256((spec + "-4521|" + text).encode()).hexdigest()

        family = d.payload.map(key).to_numpy()
        folds = np.array([int(h[:12], 16) % 5 for h in family])
    assert pd.DataFrame({"fam": family, "fold": folds}).groupby("fam").fold.nunique().max() == 1
    return family, folds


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


def summary(d, b, p):
    y = d.target.to_numpy()
    a = metrics(d, p)
    a.update(
        fixed=int(((b != y) & (p == y)).sum()),
        lost=int(((b == y) & (p != y)).sum()),
        changed=int((b != p).sum()),
        delta=a["macro"] - metrics(d, b)["macro"],
    )
    return a


def file_info(q, p, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert np.array_equal(align(path, q), p)
    save(q, p, path)
    v = verify_csv(DS / "test.csv", path)
    assert q.chat_id.equals(load(path).chat_id) and v["rows"] == len(q)
    for n in ["fresh", "anchor"]:
        v["vs_" + n] = q.vertical[p != q[n]].value_counts().to_dict()
    return v
