"""One representation per dialog. Predict first and last price tokens or CLS for NONE."""

import argparse
import os
import time
from pathlib import Path

os.environ.update(USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from price_extractor.features import dialog_candidates
from split import buckets, load

VERT = dict(Services="Услуги", Realty="Недвижимость", Goods="Товары", Transport="Транспорт")


def encode(d, tok, length, fit=False):
    items = []
    for row in d.itertuples():
        msgs, cs = dialog_candidates(row.payload)
        if not cs:
            continue
        text = VERT[row.vertical] + "\n"
        offsets = []
        for m in msgs:
            text += "Продавец: " if m["side"] else "Покупатель: "
            offsets.append(len(text))
            text += (m["text"] or "") + "\n"
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False, verbose=False)
        idx = enc["input_ids"]
        # Keep both ends of a long dialog, never allow a span to cross the cut.
        keep = list(range(len(idx)))
        if len(idx) > length - 2:
            l = (length - 2) // 2
            keep = keep[:l] + keep[-(length - 2 - l) :]
        ids = [tok.bos_token_id] + [idx[j] for j in keep] + [tok.eos_token_id]
        coord = {}
        for i, j in enumerate(keep, 1):
            a, b = enc["offset_mapping"][j]
            for k in range(a, b):
                coord[k] = i
        spans = [(0, 0)]
        texts = ["NONE"]
        for c in cs:
            a, b = offsets[c.msg_idx] + c.start, offsets[c.msg_idx] + c.end - 1
            if (
                a in coord
                and b in coord
                and keep[coord[b] - 1] - keep[coord[a] - 1] == coord[b] - coord[a]
            ):
                spans.append((coord[a], coord[b]))
                texts.append(c.text)
        if len(texts) == 1 or (fit and row.target not in texts):
            continue
        gold = [float(t == row.target) for t in texts] if fit else None
        items.append((row.chat_id, ids, spans, texts, gold))
    return items


def batches(items, rng, tokens):
    order = np.arange(len(items))
    if rng is not None:
        rng.shuffle(order)
    order = sorted(order, key=lambda i: len(items[i][1]) // 12)
    plan = []
    block = []
    width = 0
    for i in order:
        n = len(items[i][1])
        if block and (max(n, width) * (len(block) + 1) > tokens or len(block) >= 24):
            plan.append(block)
            block = []
            width = 0
        block.append(items[i])
        width = max(n, width)
    if block:
        plan.append(block)
    if rng is not None:
        rng.shuffle(plan)
    return plan


def forward(model, head, block, pad, fit):
    width = max(len(it[1]) for it in block)
    count = max(len(it[2]) for it in block)
    x = np.full((len(block), width), pad, dtype=np.int64)
    pos = np.zeros((len(block), count, 2), dtype=np.int64)
    mask = np.zeros((len(block), count), dtype=bool)
    y = np.zeros((len(block), count), dtype=np.float32)
    att = np.zeros_like(x)
    for i, (_, ids, spans, _, gold) in enumerate(block):
        x[i, : len(ids)] = ids
        att[i, : len(ids)] = 1
        pos[i, : len(spans)] = spans
        mask[i, : len(spans)] = True
        if fit:
            y[i, : len(spans)] = gold
    x, att, pos, mask = (torch.from_numpy(a).cuda() for a in (x, att, pos, mask))
    with torch.autocast("cuda", dtype=torch.float16):
        h = model(input_ids=x, attention_mask=att).last_hidden_state
        pair = head(h)
    z = pair.float().gather(1, pos).sum(dim=-1).masked_fill(~mask, -1e4)
    if not fit:
        return (z - z[:, :1]).cpu().numpy()
    gold = torch.from_numpy(y).cuda()
    return -(torch.log_softmax(z, 1) * gold / gold.sum(1, keepdim=True)).sum(1).mean()


@torch.no_grad()
def predict(m, head, items, pad, budget, dst):
    m.eval()
    head.eval()
    rows = []
    for b in batches(items, None, budget):
        z = forward(m, head, b, pad, False)
        for it, p in zip(b, z):
            rows.extend((it[0], txt, float(s)) for txt, s in zip(it[3][1:], p[1:]))
    df = pd.DataFrame(rows, columns=["chat_id", "cand", "logit"])
    assert np.isfinite(df.logit).all()
    df.to_csv(dst, index=False)


def main(a):
    t0 = time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    print(a, torch.cuda.get_device_name(), flush=True)
    a.out.mkdir(exist_ok=True, parents=True)
    d = load(a.data / "train.csv")
    if a.final:
        d = pd.concat([d, load(a.data / "val.csv")], ignore_index=True).drop_duplicates("chat_id")
        fit = d
        ev = {"test": load(a.data / "test.csv")}
    elif a.full:
        fit = d
        ev = {"val": load(a.data / "val.csv").drop(columns="target")}
    else:
        f = buckets(d)
        test = f.isin(a.held_folds) if a.held_folds else f == a.fold
        fit = d[~test]
        ev = {
            "control": d[test].drop(columns="target"),
            "val": load(a.data / "val.csv").drop(columns="target"),
        }
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    train = encode(fit, tok, a.length, True)
    targets = {k: encode(v, tok, a.length) for k, v in ev.items()}
    print(
        "training", len(train), "tokens", sum(len(i[1]) for i in train), "elapsed", time.monotonic() - t0
    )
    m = AutoModel.from_pretrained(a.model, local_files_only=True, add_pooling_layer=False)
    m.embeddings.requires_grad_(False)
    for layer in m.encoder.layer[: a.freeze]:
        layer.requires_grad_(False)
    m.cuda()
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(m.config.hidden_size, 2)).cuda()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=params, lr=a.lr), dict(params=head.parameters(), lr=a.lr * 5)],
        weight_decay=0.01,
        foreach=False,
    )
    rng = np.random.default_rng(a.seed)
    plans = [batches(train, rng, a.tokens) for _ in range(a.epochs)]
    steps = sum(map(len, plans))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, 0.06 * steps)) * max(0.0, 1 - s / steps)
    )
    scaler = torch.amp.GradScaler("cuda")
    step = 0
    losses = []
    for epoch, plan in enumerate(plans, 1):
        m.train()
        head.train()
        for b in plan:
            opt.zero_grad(set_to_none=True)
            loss = forward(m, head, b, tok.pad_token_id, True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0 or step in (1, 10):
                print(
                    f"{epoch} {step}/{steps} loss={np.mean(losses[-100:]):.4f} s={time.monotonic() - t0:.1f} maxGB={torch.cuda.max_memory_reserved() / 2**30:.2f}"
                )
        for k, it in targets.items():
            predict(m, head, it, tok.pad_token_id, a.tokens, a.out / f"{k}_{epoch}.csv")
        print("epoch", epoch, "complete", round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ruRoberta-large")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--freeze", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--tokens", type=int, default=1850)
    p.add_argument("--length", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--held-folds", nargs="+", type=int, choices=range(5))
    mode.add_argument("--final", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--fold", type=int, default=0, choices=range(5))
    main(p.parse_args())
