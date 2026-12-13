"""Strict local submission check. IDs remain string keys, including leading zeroes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def check(test, answer, expected=3349):
    with Path(test).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    ids = {r["chat_id"]: r for r in rows}
    if not len(ids) == len(rows) == expected or "" in ids:
        raise ValueError("Неверное число уникальных chat_id в test")
    with Path(answer).open(encoding="utf-8", newline="") as f:
        rd = csv.reader(f, delimiter=",", strict=True)
        if next(rd) != ["chat_id", "target_price"]:
            raise ValueError("Неверный заголовок")
        seen = set()
        quoted = count = 0
        for line, row in enumerate(rd, 2):
            if len(row) != 2:
                raise ValueError(f"Число столбцов в строке {line}")
            cid, p = row
            if cid not in ids or cid in seen:
                raise ValueError(f"Пропуск, повтор или неизвестный ID в строке {line}")
            seen.add(cid)
            if p == "NONE":
                continue
            if not p or p != p.strip():
                raise ValueError(f"Пустая цена или пробелы по краям в строке {line}")
            if not any(not m["side"] and p in m["text"] for m in json.loads(ids[cid]["payload"])):
                raise ValueError(f"В сообщениях покупателя нет указанной подстроки в строке {line}")
            quoted += int("," in p)
            count += 1
    if seen != set(ids):
        raise ValueError("Не все ID попали в ответ")
    return dict(
        rows=len(seen),
        prices=count,
        none=len(seen) - count,
        with_comma=quoted,
        leading_zero_ids=sum(k.startswith("0") for k in ids),
        sha256=hashlib.sha256(Path(answer).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", type=Path, default=Path("data/test.csv"))
    p.add_argument("answers", type=Path, nargs="+")
    a = p.parse_args()
    for path in a.answers:
        print(path, json.dumps(check(a.test, path)))
