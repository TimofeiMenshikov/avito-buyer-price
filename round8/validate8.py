"""Score a prediction relative to a baseline."""

from eight import metrics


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
