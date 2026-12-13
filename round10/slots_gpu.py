"""A listwise detector of the location of an offer, independent of exact units."""

import os, sys, json, time, gc, argparse
from pathlib import Path

os.environ.update(
    TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO"
)
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from split import load, buckets

try:
    from round6.expanded import message_candidates
except ModuleNotFoundError:
    from expanded import message_candidates

NAMES = {
    "Services": "Услуги",
    "Realty": "Недвижимость",
    "Goods": "Товары",
    "Transport": "Транспорт",
}


def encode(frame, tok):
    mask = tok.mask_token

    def clean(t):
        return t.replace(mask, " ")

    items = []
    for row in frame.itertuples(index=False):
        a = []
        lines = [NAMES[row.vertical]]
        for j, m in enumerate(json.loads(row.payload)):
            line = m["text"]
            if m["side"]:
                lines.append("Продавец: " + clean(line))
            else:
                slots = {}
                for c in message_candidates(line, j):
                    slots.setdefault(c.start, []).append(c.text)
                start = 0
                text = "Покупатель: "
                for k, forms in sorted(slots.items()):
                    text += clean(line[start:k]) + mask
                    start = k
                    a.append((j, k, forms))
                lines.append(text + clean(line[start:]))
        if not a:
            continue
        x = tok.encode("\n".join(lines), add_special_tokens=False, verbose=False)
        assert x.count(tok.mask_token_id) == len(a)
        if len(x) > 285:
            x = x[:124] + [tok.eos_token_id] + x[-160:]
            i = x[:124].count(tok.mask_token_id)
            h = x[-160:].count(tok.mask_token_id)
            a = a[:i] + (a[-h:] if h else [])
        if not a:
            continue
        ids = [tok.bos_token_id] + x + [tok.eos_token_id]
        loc = [0] + [k for k, t in enumerate(ids) if t == tok.mask_token_id]
        assert len(loc) == len(a) + 1
        items.append((row.chat_id, ids, loc, a, row.vertical))
    return items


def batches(rows, rng=None):
    rows = rows.copy()
    if rng is not None:
        rng.shuffle(rows)
    rows.sort(key=lambda t: len(t[1]) // 16)
    plan = []
    i = 0
    while i < len(rows):
        j = i + 1
        while (
            j < len(rows)
            and j - i < 28
            and (j - i + 1) * max(len(r[1]) for r in rows[i : j + 1]) <= 2450
        ):
            j += 1
        plan.append(rows[i:j])
        i = j
    if rng is not None:
        rng.shuffle(plan)
    return plan


def forward(batch, model, head, pad):
    n = max(len(t[1]) for t in batch)
    x = np.full((len(batch), n), pad, np.int64)
    at = np.zeros_like(x)
    b = []
    p = []
    for i, (_, ids, loc, _, _) in enumerate(batch):
        x[i, : len(ids)] = ids
        at[i, : len(ids)] = 1
        b.extend([i] * len(loc))
        p.extend(loc)
    with torch.autocast("cuda", dtype=torch.float16):
        h = model(
            input_ids=torch.from_numpy(x).cuda(),
            attention_mask=torch.from_numpy(at).cuda(),
        ).last_hidden_state
        ib = torch.tensor(b, device="cuda")
        ip = torch.tensor(p, device="cuda")
        pred = (
            head(torch.cat([h[ib, ip], h[ib, (ip + 1) * (ip != 0)]], dim=-1))
            .float()
            .ravel()
        )
    return torch.split(pred, [len(t[2]) for t in batch])


def targets(rows, y):
    out = {}
    for k, _, loc, a, v in rows:
        mask = [float(y.at[k] in texts) for _, _, texts in a]
        if not any(mask) and y.at[k] != "NONE":
            continue
        u = np.asarray([float(not any(mask))] + mask, np.float32)
        out[k] = u / u.sum()
    return out


def train_predict(train, ev, y, job, args, tok):
    start = time.monotonic()
    seed = 10500 + int(job[1:]) + (20 if job[0] == "f" else 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    assert not {x[0] for x in train}.intersection(x[0] for x in ev)
    labels = targets(train, y)
    train = [x for x in train if x[0] in labels]
    m = AutoModel.from_pretrained(
        args.model, local_files_only=True, add_pooling_layer=False
    )
    m.requires_grad_(False)
    for l in m.encoder.layer[-8:]:
        l.requires_grad_(True)
    m.cuda()
    h = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(0.13), nn.Linear(2048, 1)).cuda()
    pars = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=pars, lr=2.2e-5), dict(params=h.parameters(), lr=2.7e-4)],
        weight_decay=0.01,
        foreach=False,
    )
    epochs = [batches(train, rng) for _ in range(2)]
    steps = sum(map(len, epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(0.08 * steps, 1)) * max(0.0, 1 - s / steps)
    )
    scale = torch.amp.GradScaler("cuda")
    print(job, "train", len(train), "eval", len(ev), "steps", steps, flush=True)
    t = 0
    for plan in epochs:
        m.train()
        h.train()
        losses = []
        for batch in plan:
            opt.zero_grad(set_to_none=True)
            parts = forward(batch, m, h, tok.pad_token_id)
            truth = torch.as_tensor(
                np.concatenate([labels[v[0]] for v in batch]), device="cuda"
            )
            logp = torch.cat([v.log_softmax(0) for v in parts])
            loss = -(truth * logp).sum() / len(batch)
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(pars + list(h.parameters()), 1.0)
            scale.step(opt)
            scale.update()
            sched.step()
            losses.append(loss.item())
            t += 1
            if t == 2 or t % 100 == 0 or t == steps:
                print(
                    job,
                    t,
                    round(np.mean(losses[-100:]), 4),
                    round(time.monotonic() - start, 1),
                    round(torch.cuda.max_memory_reserved() / 2**30, 2),
                    flush=True,
                )
    m.eval()
    h.eval()
    preds = []
    with torch.no_grad():
        for batch in batches(ev):
            pp = forward(batch, m, h, tok.pad_token_id)
            for item, log in zip(batch, pp):
                p = log.softmax(0).cpu().numpy()
                preds.extend(
                    (item[0], j, k, float(p[i + 1]), float(p[0]))
                    for i, (j, k, _) in enumerate(item[3])
                )
    v = pd.DataFrame(preds, columns=["chat_id", "im", "iks", "slot", "nil"])
    assert np.isfinite(v[["slot", "nil"]]).all().all()
    assert not v.duplicated(["chat_id", "im", "iks"]).any()
    assert np.allclose(
        v.groupby("chat_id").slot.sum() + v.groupby("chat_id").nil.first(), 1, atol=2e-5
    )
    v.to_csv(args.out / (job + ".part"), index=False)
    (args.out / (job + ".part")).replace(args.out / (job + ".csv"))
    print(job, "finished in", round(time.monotonic() - start, 1), flush=True)


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.17, 0)
    if torch.cuda.mem_get_info()[0] < 7 * 2**30:
        raise RuntimeError("Insufficient free GPU memory")
    args.out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train, val, test = [
        load(args.data / (s + ".csv")) for s in ["train", "val", "test"]
    ]
    allfit = pd.concat([train, val], ignore_index=True)
    assert allfit.chat_id.is_unique
    assert set(allfit.chat_id).isdisjoint(test.chat_id)
    fold = dict(zip(allfit.chat_id, buckets(allfit)))
    tt = set(train.chat_id)
    x = encode(allfit.drop(columns="target"), tok)
    test_x = encode(test, tok) if any(j.startswith("f") for j in args.jobs) else []
    dev = [t for t in x if t[0] in tt and fold[t[0]] != 0]
    for job in args.jobs:
        if (args.out / (job + ".csv")).exists():
            continue
        final = job[0] == "f"
        k = int(job[1:])
        assert (final and k in range(5)) or (job[0] == "d" and 1 <= k <= 4)
        sample = x if final else dev
        tr = [t for t in sample if fold[t[0]] != k]
        ev = [
            t
            for t in x
            if fold[t[0]] == k or (not final and (t[0] not in tt or fold[t[0]] == 0))
        ]
        if final:
            ev += test_x
        y = allfit.set_index("chat_id").target.loc[[t[0] for t in tr]]
        train_predict(tr, ev, y, job, args, tok)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/ruRoberta-large"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("private/round10/slots"))
    p.add_argument("jobs", nargs="+")
    main(p.parse_args())
