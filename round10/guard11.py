"""Protect Services offers when at least one additional detector supports them."""

from start10 import inputs
from intent10 import append_intent


def guarded(d, c, q, z, mode):
    assert mode == "both"
    p = q.fresh.to_numpy(copy=True)
    lost = q.anchor.ne("NONE") & q.fresh.eq("NONE")
    count = q.intent.lt(0.4).astype(int) + q.positional.lt(0.4).astype(int)
    restore = lost & q.vertical.eq("Services") & (count < 2)
    p[restore] = q.anchor[restore]
    return p


def matrix(k, group):
    d, z = inputs(k, "gpu")
    return append_intent(d, k), z
