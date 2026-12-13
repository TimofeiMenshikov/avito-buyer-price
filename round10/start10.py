"""Common IO for fixed local and new GPU experiments."""

from pathlib import Path
import os, sys

ROOT = Path(os.environ.get("CODE8", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "round8"))
from eight import build, W
import pandas as pd
import numpy as np
from split import buckets
from functools import lru_cache

SLOT = Path(os.environ.get("SLOT10", W / "round10/slots"))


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
            assert np.array_equal(
                fr.fold10, fr.chat_id.map(d.set_index("chat_id").fold)
            )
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
            fr.groupby(["chat_id", "fold10"]).slot.sum()
            + fr.groupby(["chat_id", "fold10"]).nil.first(),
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
