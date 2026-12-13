"""Frozen winner. The optional Goods correction is evaluated separately."""

from lab import scored


def predict(d, c, q, z):
    return decision(q, z, 0.6, 0.4)


def decision(q, z, weight, threshold):
    return scored(q, z, (1 - weight) * z.base + weight * z.dlg, threshold)


if __name__ == "__main__":
    from lab import run

    run(predict, "39", "0.4 base + 0.6 dlg, threshold 0.40, deterministic, no category rules")
