"""GPU training backend for the Services intent model."""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel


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
            j < len(rows) and j - i < 28 and (j - i + 1) * max(len(r[1]) for r in rows[i : j + 1]) <= 2304
        ):
            j += 1
        plan.append(rows[i:j])
        i = j
    if rng is not None:
        rng.shuffle(plan)
    return plan


def logits(b, m, h, pad):
    n = max(len(r[1]) for r in b)
    x = np.full((len(b), n), pad, np.int64)
    mask = np.zeros_like(x)
    for i, (_, ids) in enumerate(b):
        x[i, : len(ids)] = ids
        mask[i, : len(ids)] = 1
    x = torch.from_numpy(x).cuda()
    mask = torch.from_numpy(mask).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        z = m(input_ids=x, attention_mask=mask).last_hidden_state
        avg = (z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        return h(torch.cat([z[:, 0], avg], dim=1)).float().ravel()


def fit_and_predict(train, ev, y, seed, tag, a, tok):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_ids = {x[0] for x in train}
    assert set(y) == train_ids and not train_ids.intersection([x[0] for x in ev])
    model = AutoModel.from_pretrained(a.model, local_files_only=True, add_pooling_layer=False)
    model.requires_grad_(False)
    for layer in model.encoder.layer[-6:]:
        layer.requires_grad_(True)
    model.cuda()
    head = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(0.15), nn.Linear(2048, 1)).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=params, lr=2.5e-5), dict(params=head.parameters(), lr=3e-4)],
        weight_decay=0.01,
        foreach=False,
    )
    epochs = [batches(train, rng) for i in range(2)]
    steps = sum(map(len, epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(0.08 * steps, 1)) * max(0.0, 1 - s / steps)
    )
    scale = torch.amp.GradScaler("cuda")
    start = time.monotonic()
    print(tag, len(train), len(ev), steps, flush=True)
    for i, plan in enumerate(epochs):
        model.train()
        head.train()
        losses = []
        for j, b in enumerate(plan):
            opt.zero_grad(set_to_none=True)
            z = logits(b, model, head, tok.pad_token_id)
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, torch.tensor([float(y[k]) for k, _ in b], device="cuda")
            )
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
            scale.step(opt)
            scale.update()
            sched.step()
            losses.append(loss.item())
            if j % 50 == 0:
                print(
                    tag,
                    i + 1,
                    j,
                    round(np.mean(losses), 4),
                    round(time.monotonic() - start, 1),
                    round(torch.cuda.max_memory_reserved() / 2**30, 2),
                    flush=True,
                )
    model.eval()
    head.eval()
    out = []
    with torch.no_grad():
        for b in batches(ev):
            values = logits(b, model, head, tok.pad_token_id).sigmoid().cpu().numpy()
            out.extend((x[0], float(p)) for x, p in zip(b, values))
    frame = pd.DataFrame(out, columns=["chat_id", "service_prob"])
    assert frame.chat_id.is_unique and np.isfinite(frame.service_prob).all()
    frame.to_csv(a.out / (tag + ".csv"), index=False)
    print(tag, "done", round(time.monotonic() - start, 1), flush=True)
