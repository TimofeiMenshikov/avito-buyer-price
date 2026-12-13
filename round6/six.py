"""Common feature and development interface. Never expose a hidden target."""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "round5"))
from core import winning, baseline, inputs, call, save, align, metrics, VERTICALS
from runner import audit, oof
from lab import scored

__all__ = ["call", "save", "align", "metrics", "VERTICALS", "audit", "oof", "scored", "data"]


def enrich(q, z):
    q = q.copy()
    z = z.copy()
    w = winning(q, z)
    q["anchor"] = baseline(None, None, q, z)
    q["top"] = w.cand.fillna("NONE")
    q["s"] = w.score.fillna(0.0)
    q["count_c"] = w["count"].astype(int)
    q["none_p"] = w.dnone.fillna(1.0)
    z["mix"] = 0.4 * z.base + 0.6 * z.dlg
    return q, z


def data(w, part):
    q, z = enrich(*inputs(w, part))
    f = w / "round6" / "new"
    kw = dict(dtype={"chat_id": str, "cand": str, "lgb_top": str}, keep_default_na=False)
    ext = pd.read_csv(f / (part + ".csv"), **kw)
    keys = ["chat_id", "cand"]
    assert z[keys].equals(ext[keys]) and ext.rx.between(0, 1).all()
    z["rx"] = ext.rx
    extra = pd.read_csv(f / (part + "_extra.csv"), **kw).drop_duplicates("chat_id").set_index("chat_id")
    q["rx_extra"] = q.chat_id.map(extra.rx).fillna(0.0)
    q["text_extra"] = q.chat_id.map(extra.cand).fillna("NONE")
    return q, z
