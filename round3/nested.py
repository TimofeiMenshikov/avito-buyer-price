"""Group related buyer messages for the bootstrap."""

import re, json, hashlib
import pandas as pd
import numpy as np
from split import groups, buckets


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
