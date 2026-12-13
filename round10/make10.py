"""Generate the recover_agree prediction and check it."""

import argparse, json
from pathlib import Path
from guard11 import matrix
from recover11 import ALL
from eight import load, DS, call, audit
from final10 import file_info


def generate(name, out):
    d, c = matrix("fit_final", "guard")
    q, z = matrix("test", "guard")
    fn = ALL[name]
    p = call(fn, d, c, q, z)
    checks = audit(fn, d, c, q, z, p)
    assert not any(checks.values())
    assert q.chat_id.equals(load(DS / "test.csv").chat_id) and "target" not in q
    assert set(d.chat_id).isdisjoint(q.chat_id)
    info = file_info(q, p, out / "answer.csv")
    info.update(method=name, checks=checks)
    (out / "check.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(ALL))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    generate(args.method, args.out)
