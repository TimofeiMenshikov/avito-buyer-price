"""Use listwise offer positions as a separate expert, keeping exact spelling conditional."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize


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
    seen = np.bincount(
        j, weights=np.asarray(z.slot.notna() & z.nil.notna(), float), minlength=n
    )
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
        return (np.logaddexp(0, h) - y * h).sum() + 20 * w @ w, a.T @ (
            expit(h) - y
        ) + 40 * w

    fit = minimize(loss, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True)
    pred = expit(logit(r) + x @ fit.x)
    s = q.s8.to_numpy()
    adjusted = s + 0.65 * (pred - r) * np.minimum(s / r, 1.0)
    return np.where(
        ok & q.form.eq(q.base), np.where(adjusted >= 0.4, q.top8, "NONE"), q.fresh
    )
