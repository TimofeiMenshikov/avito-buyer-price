"""Binary Services intent from anonymized dialogue turns. No ranker features."""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import re
import pandas as pd

os.environ.update(
    TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path.cwd()))
from split import load, buckets

try:
    from round6.expanded import message_candidates
except ModuleNotFoundError:
    from expanded import message_candidates

NAMES = {
    "Services": "Услуги",
    "Goods": "Товары",
    "Realty": "Недвижимость",
    "Transport": "Транспорт",
}


def magnitude(x):
    for limit, name in [
        (10, "единицы"),
        (100, "десятки"),
        (1000, "сотни"),
        (10000, "тысячи"),
        (100000, "десятки тысяч"),
        (1e6, "сотни тысяч"),
    ]:
        if x < limit:
            return name
    return "миллионы"


def render(payload, mask):
    """Mark buyer slots, preserve approximate units and cross-speaker echoes."""
    seen = [set(), set()]
    lines = []
    anchors = []
    for i, m in enumerate(json.loads(payload)):
        side = int(bool(m["side"]))
        text = m["text"].replace(mask, " ")
        spans = sorted(message_candidates(text, i), key=lambda x: (x.start, -x.end))
        offset = 0
        parts = ["Продавец: " if side else "Покупатель: "]
        for c in spans:
            if c.start < offset:
                continue
            parts.append(text[offset : c.start])
            value = c.value
            signal = bool(c.unit) or (100 <= value < 1e7)
            if not side:
                parts.append(mask + " ")
                anchors.append(int(signal) + int(bool(c.unit)))
            repeat = " повтор" if value in seen[1 - side] else ""
            seen[side].add(value)
            # Retain denomination and notation, not exact values.
            tail = " " + re.sub(r"\d+", "", c.unit) if c.unit else ""
            parts.append("[" + magnitude(value) + tail + repeat + "]")
            offset = c.end
        parts.append(text[offset:])
        lines.append("".join(parts))
    return "\n".join(lines), anchors


def windows(ids, weights, tok, budget):
    if len(ids) <= budget:
        return ids
    loc = [i for i, t in enumerate(ids) if t == tok.mask_token_id]
    if not loc:
        return ids[: budget // 2] + ids[-(budget - budget // 2) :]
    # Preserve the strongest amount and distant offers, including middle turns.
    if len(weights) != len(loc):
        weights = [0] * len(loc)
    centers = [max(range(len(loc)), key=lambda i: (weights[i], i))]
    while len(centers) < 3:
        distances = [min(abs(x - loc[j]) for j in centers) for x in loc]
        if max(distances) < 85:
            break
        centers.append(
            max(range(len(loc)), key=lambda i: distances[i] * (1 + 0.5 * weights[i]))
        )
    count = len(centers)
    width = (budget - count + 1) // count
    out = []
    prev_end = 0
    for j in sorted(centers):
        a = max(0, min(loc[j] - width // 2, len(ids) - width))
        b = a + width
        if a > prev_end and out:
            out.append(tok.eos_token_id)
        out.extend(ids[max(a, prev_end) : b])
        prev_end = b
    return out


def encode(frame, tok):
    assert "target" not in frame
    records = []
    for row in frame.itertuples(index=False):
        text, weights = render(row.payload, tok.mask_token)
        if not weights:
            continue
        prompt = NAMES[row.vertical] + ". Покупатель предложил цену?\n"
        prefix = tok.encode(prompt, add_special_tokens=False, verbose=False)
        tokens = tok.encode(text, add_special_tokens=False, verbose=False)
        ids = (
            [tok.bos_token_id]
            + prefix
            + windows(tokens, weights, tok, 254 - len(prefix))
            + [tok.eos_token_id]
        )
        assert len(ids) <= 256
        records.append((row.chat_id, ids))
    return records


def prepare(train, val, test, tok, with_test):
    combined = pd.concat([train, val], ignore_index=True)
    assert combined.chat_id.is_unique and set(combined.chat_id).isdisjoint(test.chat_id)
    fold = dict(zip(combined.chat_id, buckets(combined)))
    train_ids = set(train.chat_id)
    data = combined.drop(columns="target")
    svc = encode(data[data.vertical == "Services"], tok)
    test_x = encode(test[test.vertical == "Services"], tok) if with_test else []
    # Auxiliary examples sampled independently per train fold; their held-out
    # rows never supervise the service detector. At most 4 * 275 per fit.
    aux = []
    for i in range(5):
        pool = train[
            train.vertical.ne("Services") & train.chat_id.map(fold).eq(i)
        ].drop(columns="target")
        aux.extend(
            encode(pool.sample(n=min(275, len(pool)), random_state=12610 + i), tok)
        )
    return svc, test_x, aux, fold, train_ids, combined.set_index("chat_id").target


def partition(prepared, job):
    svc, test_x, aux, fold, train_ids, labels = prepared
    final = job.startswith("f")
    k = int(job[1:])
    assert (final and 0 <= k <= 4) or (job.startswith("d") and 1 <= k <= 4)

    def is_train(row):
        key = row[0]
        return fold[key] != k and (final or (key in train_ids and fold[key] != 0))

    tr = [x for x in svc + aux if is_train(x)]
    ev = [x for x in svc if not is_train(x)]
    if final:
        ev += test_x
    y = {key: bool(labels.at[key] != "NONE") for key, _ in tr}
    assert set(y).isdisjoint(x[0] for x in ev)
    assert len(tr) == len(y) and len({x[0] for x in ev}) == len(ev)
    return tr, ev, y


def main(args):
    import torch
    from transformers import AutoTokenizer

    try:
        from round5.services_gpu import fit_and_predict
    except ModuleNotFoundError:
        from services_gpu import fit_and_predict
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.17, 0)
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        raise RuntimeError("Less than 6 GiB free on the requested GPU")
    args.out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train, val, test = [
        load(args.data / (f + ".csv")) for f in ("train", "val", "test")
    ]
    prepared = prepare(train, val, test, tok, any(j.startswith("f") for j in args.jobs))
    for job in args.jobs:
        path = args.out / (job + ".csv")
        if path.exists():
            continue
        tr, ev, y = partition(prepared, job)
        seed = 12920 + int(job[1:]) + (20 if job[0] == "f" else 0)
        fit_and_predict(tr, ev, y, seed, job + ".partial", args, tok)
        (args.out / (job + ".partial.csv")).replace(path)
        print(job, "committed", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/ruRoberta-large"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "jobs",
        nargs="+",
        choices=["d1", "d2", "d3", "d4", "f0", "f1", "f2", "f3", "f4"],
    )
    main(p.parse_args())
