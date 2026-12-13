"""Write and verify one complete prediction file."""

import numpy as np
from eight import save, load, DS, align
from verify import check


def file_info(q, p, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert np.array_equal(align(path, q), p)
    save(q, p, path)
    v = check(DS / "test.csv", path)
    assert q.chat_id.equals(load(path).chat_id) and v["rows"] == len(q)
    for n in ["fresh", "anchor"]:
        v["vs_" + n] = q.vertical[p != q[n]].value_counts().to_dict()
    return v
