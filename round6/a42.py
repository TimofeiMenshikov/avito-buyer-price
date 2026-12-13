import numpy as np


def predict(d, c, q, z):
    out = q.anchor.to_numpy(copy=True)
    edges = [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.88, 0.95, 0.985]
    train = d[(d.text_extra != "NONE") & (d.text_extra != d.anchor)]
    for present in (False, True):
        t = train[(train.anchor != "NONE") == present]
        mask = (q.text_extra != "NONE") & (q.text_extra != q.anchor) & ((q.anchor != "NONE") == present)
        u = q[mask]
        if t.empty or u.empty:
            continue
        bins = np.digitize(t.rx_extra, edges)
        pos = np.digitize(u.rx_extra, edges)

        def counts(w):
            return np.bincount(bins, weights=w, minlength=len(edges) + 1)

        n = counts(None)
        new = counts(t.target.eq(t.text_extra).astype(float))
        old = counts(t.target.eq(t.anchor).astype(float))
        # Borrow up to three observations from adjacent probability bins.
        window = np.array([1.0, 0.0, 1.0])
        factor = np.minimum(0.25, 3 / np.maximum(1, np.convolve(n, window, "same")))

        def local(a):
            return (a + factor * np.convolve(a, window, "same"))[pos]

        size = local(n) + 3
        r = u.rx_extra.to_numpy()
        if present:
            a = np.clip(u.s.to_numpy(), 0.40, 0.97)
            p = (local(new) + 3 * r * (1 - a)) / size
            threshold = (local(old) + 3 * a) / size
        else:
            p = (local(new) + 3 * 0.8 * r) / size
            correct = (d.target == d.anchor) & (d.target != "NONE")
            denom = (d.target != "NONE").astype(int) + (d.anchor != "NONE").astype(int)
            half_f1 = correct.groupby(d.vertical).sum() / denom.groupby(d.vertical).sum()
            threshold = u.vertical.map(half_f1).fillna(0.45).to_numpy()
        take = p > threshold + 0.4 * np.sqrt(p * (1 - p) / (size + 1))
        out[u.index[take]] = u.text_extra.to_numpy()[take]
    return out
