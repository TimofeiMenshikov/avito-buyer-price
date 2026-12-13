"""Mechanisms for detecting the presence of a buyer offer on Services."""

from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.special import logit
from start10 import W, read_slots
from split import buckets

FOLDER = Path(os.environ.get("INTENT10", W / "round10/intentdata"))


@lru_cache(maxsize=2)
def read_intent(prefix):
    return pd.concat(
        [
            pd.read_csv(
                FOLDER / (prefix + str(j) + ".csv"),
                dtype={"chat_id": str},
                keep_default_na=False,
            ).assign(fold10=j)
            for j in (range(5) if prefix == "f" else range(1, 5))
        ],
        ignore_index=True,
    )


def append_intent(d, k):
    final = k in ("fit_final", "test")
    prefix = "f" if final else "d"
    t = read_intent(prefix)
    sl = read_slots(prefix)
    ids = d.chat_id[d.vertical == "Services"]
    r = t[t.chat_id.isin(ids)].copy()
    assert (
        not r.duplicated(["chat_id", "fold10"]).any()
        and r.service_prob.between(0, 1).all()
    )
    nil = (
        sl[sl.chat_id.isin(ids)]
        .groupby(["chat_id", "fold10"], as_index=False)
        .nil.first()
    )
    for data in [r, nil]:
        if k in ("fit_final", "dev"):
            assert np.array_equal(buckets(d), d.fold)
            assert not data.chat_id.duplicated().any()
            assert np.array_equal(
                data.fold10, data.chat_id.map(d.set_index("chat_id").fold)
            )
        else:
            assert data.chat_id.value_counts().eq(5 if final else 4).all()
    u = d.assign(
        intent=d.chat_id.map(r.groupby("chat_id").service_prob.mean()),
        positional=1 - d.chat_id.map(nil.groupby("chat_id").nil.mean()),
    )
    eligible = u.vertical.eq("Services") & u.count8.gt(0)
    assert (
        u.intent[eligible].notna().mean() > 0.95
        and u.positional[eligible].notna().mean() > 0.95
    )
    return u


def features(t):
    m = (
        t.vertical.eq("Services")
        & t.intent.notna()
        & t.positional.notna()
        & t.top8.ne("NONE")
        & t.form.eq(t.base)
    )
    r = t[m]
    prior = r.s8.to_numpy().clip(0.001, 0.999)
    presence = (1 - r.none8.to_numpy()).clip(0.001, 0.999)
    service = r.intent.to_numpy().clip(0.001, 0.999)
    where = r.positional.to_numpy().clip(0.001, 0.999)
    certainty = (prior / np.maximum(presence, prior)).clip(0.15, 1) ** 0.5
    x = np.column_stack(
        [
            np.ones(len(r)),
            logit(service) / 3,
            logit(where) / 3,
            service - presence,
            where - presence,
            service - where,
            certainty - 0.7,
            np.minimum(service, where) - prior,
            np.maximum(service, where) - prior,
        ]
    )
    return m, r, prior, service, where, certainty, x


def decision(d, c, q, z, mode):
    p = q.fresh.to_numpy(copy=True)
    mask, r, a, s, w, v, x = features(q)
    if not mask.any():
        return p
    assert mode == "symmetric"
    h = 0.7 * a + 0.15 * v * (s + w)
    p[mask] = np.where(h >= 0.40, r.top8, "NONE")
    return p
