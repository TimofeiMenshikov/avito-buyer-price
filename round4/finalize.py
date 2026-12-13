"""Generate test predictions by a previously agreed rule, without answer files from agents."""

import argparse, json
from m39 import predict
from pathlib import Path
import numpy as np
from lab import inputs, call, save
from verify import check

NAMES = ["m39"]


def generate(work, data, file, method):
    if method not in ["forms"] + NAMES:
        raise ValueError(method)
    q, z = inputs(work, "test")
    old = q.form.to_numpy()
    if method == "forms":
        out = old.copy()
    else:
        d, c = inputs(work, "fit_final")
        assert "target" in d and "target" not in q and not set(d.chat_id).intersection(q.chat_id)
        fn = predict
        out = call(fn, d, c, q, z)
    file.parent.mkdir(parents=True, exist_ok=True)
    save(q, out, file)
    result = check(data / "test.csv", file)
    result.update(method=method, changes=int(np.sum(out != old)))
    print(json.dumps(result, indent=2))
    file.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("private"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--file", type=Path, default=Path("answer.csv"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--decision", type=Path)
    g.add_argument("--method", choices=["forms"] + NAMES)
    a = p.parse_args()
    generate(a.work, a.data, a.file, a.method or json.loads(a.decision.read_text())["official"])
