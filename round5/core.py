"""One fixed interface for round 5. Targets never enter query tables."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round4"), str(ROOT / "round3")]
from lab import inputs, call, save, align, metrics, VERTICALS
from m39 import predict as baseline


def winning(q, z):
    t = z.assign(score=0.4 * z.base + 0.6 * z.dlg).sort_values(["score", "cand"], ascending=[False, True])
    w = t.drop_duplicates("chat_id").set_index("chat_id").reindex(q.chat_id).reset_index()
    w["count"] = w.chat_id.map(z.groupby("chat_id").size()).fillna(0)
    return w



__all__ = ["inputs", "call", "save", "align", "metrics", "VERTICALS", "baseline", "winning"]
