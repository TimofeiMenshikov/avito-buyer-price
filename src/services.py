"""Location detector and offer intent for Services."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from ensemble import W, build
from split import buckets

SLOT = Path(os.environ.get("SLOT_DIR", W / "service/slots"))


@lru_cache(maxsize=2)
def read_slots(prefix):
    sr = range(5) if prefix == "f" else range(1, 5)
    df = pd.concat(
        [
            pd.read_csv(
                SLOT / (prefix + str(j) + ".csv"),
                dtype={"chat_id": str},
                keep_default_na=False,
            ).assign(fold10=j)
            for j in sr
        ],
        ignore_index=True,
    )
    assert df.slot.between(0, 1.00001).all() and df.nil.between(0, 1.00001).all()
    assert not df.duplicated(["chat_id", "im", "iks", "fold10"]).any()
    return df


def inputs(k, family):
    d, z = build(k)
    if family == "gpu":
        final = k in ("fit_final", "test")
        prefix = "f" if final else "d"
        fr = read_slots(prefix)
        fr = fr[fr.chat_id.isin(d.chat_id)].copy()
        keys = ["chat_id", "im", "iks"]
        if k in ("fit_final", "dev"):
            ref = d.chat_id.map(pd.Series(buckets(d).to_numpy(), index=d.chat_id))
            assert np.array_equal(ref, d.fold)
            assert np.array_equal(fr.fold10, fr.chat_id.map(d.set_index("chat_id").fold))
            assert not fr.duplicated(keys).any()
        else:
            assert fr.groupby(keys).size().eq(5 if final else 4).all()
        w = fr.groupby(keys, as_index=False, sort=False)[["slot", "nil"]].mean()
        z = z.merge(w, on=keys, how="left", validate="many_to_one")
        # Long chats are truncated around the ends. A single such chat may lose
        # dozens of candidates. Require coverage at dialogue level and report both.
        present = z.slot.notna()
        have = present.groupby(z.chat_id).any()
        assert have.mean() > 0.95
        assert np.allclose(
            fr.groupby(["chat_id", "fold10"]).slot.sum() + fr.groupby(["chat_id", "fold10"]).nil.first(),
            1,
            atol=2e-5,
        )
        print(
            k,
            "coverage candidates/dialogues",
            round(present.mean(), 5),
            round(have.mean(), 5),
            flush=True,
        )
    return d, z


FOLDER = Path(os.environ.get("INTENT_DIR", W / "service/intentdata"))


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
    assert not r.duplicated(["chat_id", "fold10"]).any() and r.service_prob.between(0, 1).all()
    nil = sl[sl.chat_id.isin(ids)].groupby(["chat_id", "fold10"], as_index=False).nil.first()
    for data in [r, nil]:
        if k in ("fit_final", "dev"):
            assert np.array_equal(buckets(d), d.fold)
            assert not data.chat_id.duplicated().any()
            assert np.array_equal(data.fold10, data.chat_id.map(d.set_index("chat_id").fold))
        else:
            assert data.chat_id.value_counts().eq(5 if final else 4).all()
    u = d.assign(
        intent=d.chat_id.map(r.groupby("chat_id").service_prob.mean()),
        positional=1 - d.chat_id.map(nil.groupby("chat_id").nil.mean()),
    )
    eligible = u.vertical.eq("Services") & u.count8.gt(0)
    assert u.intent[eligible].notna().mean() > 0.95 and u.positional[eligible].notna().mean() > 0.95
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


def decision(q):
    p = q.fresh.to_numpy(copy=True)
    mask, r, a, s, w, v, x = features(q)
    if not mask.any():
        return p
    h = 0.7 * a + 0.15 * v * (s + w)
    p[mask] = np.where(h >= 0.40, r.top8, "NONE")
    return p


def _max(x, g, n):
    t = np.zeros(n)
    np.maximum.at(t, g, x)
    return t


def _parts(q, z):
    """The slot reader assigns one mass to a location even with many spellings."""
    n = len(q)
    j = z.chat_id.map(dict(zip(q.chat_id, range(n)))).to_numpy(dtype=int)
    k = z.groupby(["chat_id", "im", "iks"], sort=False).ngroup().to_numpy(dtype=int)
    m = int(k.max()) + 1 if len(k) else 0
    slots = z.slot.fillna(0.0).to_numpy(dtype=float)
    where = np.empty(m, dtype=int)
    where[k] = j
    total = np.bincount(where, weights=_max(slots, k, m), minlength=n)
    seen = np.bincount(j, weights=np.asarray(z.slot.notna() & z.nil.notna(), float), minlength=n)
    count = np.bincount(j, minlength=n)
    nil = _max(z.nil.fillna(0.0).to_numpy(), j, n)
    # A collapsed repeated surface retains only the best location according to
    # Qwen. Skip comparisons if omitted positions carry substantial mass or
    # truncation prevents the slot reader from covering the other candidates.
    ok = (seen == count) & (count > 0) & (nil + total >= 0.90)
    mix = z.mix8.to_numpy()
    prior = (0.02 + 0.8 * mix + 0.2 * np.where(z.added, z.new, z.dlg)) ** 1.5
    share = prior / np.bincount(k, weights=prior)[k]
    exact = slots * share
    return j, k, nil, ok, exact


def _presence(q, z):
    j, k, nil, ok, p = _parts(q, z)
    base = np.bincount(j, weights=z.base.to_numpy(), minlength=len(q)).clip(0, 1)
    orig = (0.4 * base + 0.6 * (1 - q.none8.to_numpy())).clip(0.002, 0.998)
    sl = (1 - nil).clip(0.002, 0.998)
    service = q.vertical.eq("Services").to_numpy()
    x = np.column_stack(
        [
            np.ones(len(q)),
            logit(sl) / 3,
            logit(orig) / 3,
            sl - orig,
            (sl - orig) * service,
            sl + orig - 1,
            base - orig,
            _max(p, j, len(q)) - q.s8,
        ]
    )
    return x, orig, ok


def presence(d, c, q, z):
    # Fit a residual presence model independent of unit/spelling decisions.
    a, b, tr = _presence(d, c)
    x, r, ok = _presence(q, z)
    if not ok.any() or not tr.any():
        return q.fresh.to_numpy(copy=True)
    a = a[tr]
    offset = logit(b[tr])
    y = d.target.ne("NONE").to_numpy(dtype=float)[tr]

    def loss(w):
        h = offset + a @ w
        return (np.logaddexp(0, h) - y * h).sum() + 20 * w @ w, a.T @ (expit(h) - y) + 40 * w

    fit = minimize(loss, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True)
    pred = expit(logit(r) + x @ fit.x)
    s = q.s8.to_numpy()
    adjusted = s + 0.65 * (pred - r) * np.minimum(s / r, 1.0)
    return np.where(ok & q.form.eq(q.base), np.where(adjusted >= 0.4, q.top8, "NONE"), q.fresh)


def guarded(q):
    p = q.fresh.to_numpy(copy=True)
    lost = q.anchor.ne("NONE") & q.fresh.eq("NONE")
    count = q.intent.lt(0.4).astype(int) + q.positional.lt(0.4).astype(int)
    restore = lost & q.vertical.eq("Services") & (count < 2)
    p[restore] = q.anchor[restore]
    return p


def matrix(k):
    d, z = inputs(k, "gpu")
    return append_intent(d, k), z


def recover(d, c, q, z):
    p = guarded(q)
    proposal = presence(d, c, q, z)
    alternative = decision(q)
    service = q.vertical.eq("Services")
    accept = service & (p == "NONE")
    choice = np.where(proposal == alternative, proposal, "NONE")
    return np.where(accept & (choice != "NONE"), choice, p)
