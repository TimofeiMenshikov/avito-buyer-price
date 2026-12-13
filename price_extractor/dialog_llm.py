"""Диалоговый LLM-оценщик: вся переписка и все кандидаты за один проход.

Кросс-энкодер (tf_scorer) видит одного кандидата и соседние реплики. Здесь
модель получает переписку целиком, а за ней — пронумерованный список
кандидатов с местом в сообщении и строку «[0] цену не назвал». Скрытое
состояние на конце каждой строки списка (каузальная модель к этому месту уже
прочитала весь диалог и все предыдущие варианты) проходит через линейную
голову; softmax по строкам диалога даёт распределение «какой вариант — ответ».

Обучение — LoRA поверх замороженной модели во fp16 (Qwen3-8B-Base или
Qwen3.5-9B-Base), по фолдам
GroupKFold по chat_id. Лог-вероятность кандидата и вероятность «цены нет»
идут признаками в LightGBM (run.py --tf-extra dlg_<модель>).

  python -m price_extractor.dialog_llm eval|final [--folds 4] [--smoke 300]

Окружение: DL_MODEL (models/Qwen3-8B-Base), DL_LR (1e-4), DL_EPOCHS (2),
DL_LORA (16), DL_TOKENS (6144 — токенов в батче с паддингом), TF_DEVICES.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("USE_HUB_KERNELS", "NO")
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

from .features import dialog_candidates

MODEL = os.environ.get("DL_MODEL", "models/Qwen3-8B-Base")
LR = float(os.environ.get("DL_LR", "1e-4"))
EPOCHS = int(os.environ.get("DL_EPOCHS", "2"))
LORA = int(os.environ.get("DL_LORA", "16"))
TOK_BUDGET = int(os.environ.get("DL_TOKENS", "6144"))
MAX_BATCH = 16
MAX_ENTRIES = 48  # кандидатов в списке; у 99 % диалогов их ≤ 17
DIALOG_CHARS = 3000  # переписка длиннее — начало и конец
NEG = -30.0  # оценка кандидатов, не попавших в список

VERT_RU = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}


def tag() -> str:
    return "dlg_" + Path(MODEL).name


def dialog_text(vert: str, msgs: list, cands: list) -> tuple[str, list[int]]:
    """Текст для модели и позиции (в символах) концов строк списка вариантов."""
    lines = []
    for i, m in enumerate(msgs):
        t = (m.get("text") or "").replace("\n", " / ")
        lim = 250 if m.get("side") else 600
        if len(t) > lim:
            t = t[:lim] + "…"
        lines.append(f"{i + 1}. {'Продавец' if m.get('side') else 'Покупатель'}: {t}")
    body = "\n".join(lines)
    if len(body) > DIALOG_CHARS:
        body = body[:1000] + "\n…\n" + body[-(DIALOG_CHARS - 1000) :]
    text = (
        f"Объявление на Авито, раздел «{VERT_RU.get(vert, vert)}».\nПереписка:\n{body}\n\n"
        "Какую максимальную цену готов заплатить покупатель? "
        "Варианты — фрагменты его сообщений:\n"
    )
    ends = []
    for k, c in enumerate(cands[:MAX_ENTRIES]):
        mt = (msgs[c.msg_idx].get("text") or "").replace("\n", " ")
        left, right = mt[max(0, c.start - 40) : c.start], mt[c.end : c.end + 25]
        text += f"[{k + 1}] сообщение {c.msg_idx + 1}: …{left}⟨{c.text}⟩{right}…"
        ends.append(len(text) - 1)
        text += "\n"
    text += "[0] покупатель цену не назвал"
    ends.append(len(text) - 1)
    return text, ends


def encode(df: pd.DataFrame, tok, with_target: bool) -> list[dict]:
    """Диалоги с кандидатами в том же порядке, что строки build_frame."""
    items = []
    targets = df["target"] if with_target else [None] * len(df)
    for chat_id, vert, payload, target in zip(df["chat_id"], df["vertical"], df["payload"], targets):
        msgs, cands = dialog_candidates(payload)
        if not cands:
            continue
        text, ends = dialog_text(vert, msgs, cands)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        tok_end = np.array([e for _, e in enc["offset_mapping"]])
        pos = [int(np.searchsorted(tok_end, p, side="right")) for p in ends]
        k = min(len(cands), MAX_ENTRIES)
        y = None
        if with_target:
            y = np.array([float(c.text == target) for c in cands[:k]] + [0.0], dtype=np.float32)
            if y.sum() == 0:  # ответа среди вариантов нет — лучше ответить «цены нет»
                y[-1] = 1.0
            y /= y.sum()
        items.append({"chat_id": chat_id, "ids": enc["input_ids"], "pos": pos, "n": len(cands), "y": y})
    return items


def _batches(items, shuffle=False, seed=0):
    lens = np.array([len(it["ids"]) for it in items])
    idx = np.arange(len(items))
    rng = np.random.default_rng(seed)
    if shuffle:
        rng.shuffle(idx)
        idx = np.concatenate([c[np.argsort(lens[c])] for c in np.array_split(idx, max(1, len(idx) // 400))])
    else:
        idx = idx[np.argsort(lens)]
    out, cur, mx = [], [], 0
    for i in idx:
        if cur and (max(mx, lens[i]) * (len(cur) + 1) > TOK_BUDGET or len(cur) >= MAX_BATCH):
            out.append(cur)
            cur, mx = [], 0
        cur.append(int(i))
        mx = max(mx, lens[i])
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def _collate(items, b, pad_id, dev):
    L = max(len(items[i]["ids"]) for i in b)
    ids = torch.full((len(b), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    gb, gt = [], []
    for r, i in enumerate(b):
        x = items[i]["ids"]
        ids[r, : len(x)] = torch.tensor(x)
        att[r, : len(x)] = 1
        gb += [r] * len(items[i]["pos"])
        gt += items[i]["pos"]
    return ids.to(dev), att.to(dev), torch.tensor(gb, device=dev), torch.tensor(gt, device=dev)


class Scorer(torch.nn.Module):
    def __init__(self, base, hidden):
        super().__init__()
        self.base = base
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, ids, att, gb, gt):
        h = self.base(input_ids=ids, attention_mask=att).last_hidden_state
        return self.head(h[gb, gt].float()).squeeze(-1)


def _is_qwen35() -> bool:
    import json

    cfg = Path(MODEL) / "config.json"
    return cfg.exists() and json.loads(cfg.read_text()).get("model_type", "").startswith("qwen3_5")


# Qwen3.5 (гибрид Gated-DeltaNet + внимание): на V100 ядер flash-linear-attention нет, работает эталонный код
# transformers в fp32 внутри слоя; autocast сводит его матмулы к fp16 и даёт NaN в градиентах. Поэтому для неё
# веса во fp16 без autocast (как в прошлом дообучении Qwen3.5 на этой машине), для Qwen3 — fp16 под autocast.
AMP = not _is_qwen35()


def _load(dev):
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # веса — сразу на свою карту и по одному процессу за раз: четыре копии 8–9B в ОЗУ (62 ГБ) не помещаются
    import fcntl

    with open(Path(MODEL) / ".load.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if AMP:
            base = AutoModel.from_pretrained(MODEL, dtype=torch.float16, device_map={"": str(dev)})
        else:
            from transformers import AutoModelForCausalLM

            base = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.float16, device_map={"": str(dev)}
            ).model
            if getattr(base, "visual", None) is not None:  # задача текстовая: визуальная часть не нужна
                base.visual = None
        torch.cuda.empty_cache()
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = sorted(
        {
            n.split(".")[-1]
            for n, m in base.named_modules()
            if isinstance(m, torch.nn.Linear) and "visual" not in n and not n.endswith("lm_head")
        }
    )
    cfg = LoraConfig(r=LORA, lora_alpha=2 * LORA, lora_dropout=0.05, target_modules=targets)
    base = get_peft_model(base, cfg)
    hidden = getattr(base.config, "text_config", base.config).hidden_size
    model = Scorer(base, hidden)
    for p in model.parameters():  # обучаемое — в fp32, иначе GradScaler не работает
        if p.requires_grad:
            p.data = p.data.float()
    if os.environ.get("DL_VERBOSE"):
        print(f"    LoRA на {targets}", flush=True)
    return tok, model.to(dev)


def train(items, dev, seed=0, log=True, epochs=None):
    epochs = epochs or EPOCHS
    torch.manual_seed(seed)
    tok, model = _load(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    head = [p for p in model.head.parameters()]
    lora = [p for p in params if all(p is not h for h in head)]
    opt = torch.optim.AdamW(
        [{"params": lora, "lr": LR}, {"params": head, "lr": LR * 10}], weight_decay=0.01
    )
    plans = [_batches(items, shuffle=True, seed=seed * 100 + ep) for ep in range(epochs)]
    steps = sum(len(p) for p in plans)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / steps)
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0**16 if AMP else 256.0)
    model.train()
    step, t0, run = 0, time.time(), []
    for plan in plans:
        for b in plan:
            ids, att, gb, gt = _collate(items, b, tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                logits = model(ids, att, gb, gt)
            loss, o = 0.0, 0
            for i in b:
                m = len(items[i]["pos"])
                lp = torch.log_softmax(logits[o : o + m], 0)
                loss = loss - (torch.from_numpy(items[i]["y"]).to(dev) * lp).sum()
                o += m
            loss = loss / len(b)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run.append(loss.item())
            if log and step % 100 == 0:
                mem = torch.cuda.max_memory_allocated(dev) / 2**30
                print(
                    f"    шаг {step}/{steps} loss {np.mean(run[-100:]):.3f} ({time.time() - t0:.0f} с, {mem:.1f} ГБ)",
                    flush=True,
                )
    model.eval()
    return tok, model


@torch.no_grad()
def predict(tok_model, items, dev) -> list[np.ndarray]:
    tok, model = tok_model
    out = [None] * len(items)
    for b in _batches(items):
        ids, att, gb, gt = _collate(items, b, tok.pad_token_id, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            logits = model(ids, att, gb, gt).float()
        o = 0
        for i in b:
            m = len(items[i]["pos"])
            out[i] = torch.log_softmax(logits[o : o + m], 0).cpu().numpy()
            o += m
    return out


def _job(args):
    k, dev, tr, te, ev, epochs = args
    dev = torch.device(dev)
    torch.cuda.set_device(dev)
    t0 = time.time()
    tm = train(tr, dev, seed=k, log=(k == 0), epochs=epochs)
    res = predict(tm, te, dev), predict(tm, ev, dev)
    print(f"  фолд {k + 1} готов за {time.time() - t0:.0f} с ({dev})", flush=True)
    return k, res[0], res[1]


def to_rows(items, lps):
    """Оценки диалогов → по строке на кандидата (порядок build_frame) + «цены нет»."""
    sc, none = [], []
    for it, lp in zip(items, lps):
        k = len(it["pos"]) - 1
        sc.extend(lp[:k].tolist() + [NEG] * (it["n"] - k))
        none.extend([float(np.exp(lp[-1]))] * it["n"])
    return np.array(sc, dtype=np.float32), np.array(none, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "final"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="проверка: N диалогов, 1 фолд, 1 эпоха")
    a = ap.parse_args()
    t0 = time.time()
    load = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    data = Path(a.data)
    train_df = load(data / "train.csv").drop_duplicates("chat_id").reset_index(drop=True)
    val_df = load(data / "val.csv")
    if a.mode == "eval":
        fit_df, eval_df = train_df, val_df
    else:
        fit_df = (
            pd.concat([train_df, val_df], ignore_index=True)
            .drop_duplicates("chat_id")
            .reset_index(drop=True)
        )
        eval_df = load(data / "test.csv")
    tok = AutoTokenizer.from_pretrained(MODEL)
    fit, ev = encode(fit_df, tok, True), encode(eval_df.drop(columns="target", errors="ignore"), tok, False)
    lens = np.array([len(it["ids"]) for it in fit])
    print(
        f"{tag()}: диалогов с кандидатами fit {len(fit)}, eval {len(ev)}; токенов в среднем {lens.mean():.0f}, "
        f"макс {lens.max()}; lr {LR}, эпох {EPOCHS}, LoRA {LORA} ({time.time() - t0:.0f} с)",
        flush=True,
    )
    devices = [d for d in os.environ.get("TF_DEVICES", "cuda:0").split(",") if d]

    if a.smoke:
        tr, te = fit[: a.smoke], fit[a.smoke : a.smoke + 200]
        k, lp_te, _ = _job((0, devices[0], tr, te, [], 1))
        hit = np.mean([int(np.argmax(lp) == int(np.argmax(it["y"]))) for it, lp in zip(te, lp_te)])
        print(
            f"smoke: точность выбора строки на {len(te)} отложенных диалогах {hit:.3f}; {time.time() - t0:.0f} с"
        )
        return

    # фолды — те же, что у кросс-энкодера: GroupKFold по строкам кандидатов
    rows_chat = np.concatenate([[it["chat_id"]] * it["n"] for it in fit])
    chat_pos = {it["chat_id"]: j for j, it in enumerate(fit)}
    folds = []
    for _, te_rows in GroupKFold(n_splits=a.folds).split(rows_chat, groups=rows_chat):
        te_set = {chat_pos[c] for c in np.unique(rows_chat[te_rows])}
        folds.append((sorted(set(range(len(fit))) - te_set), sorted(te_set)))
    jobs = [
        (k, devices[k % len(devices)], [fit[i] for i in tr], [fit[i] for i in te], ev, None)
        for k, (tr, te) in enumerate(folds)
    ]
    if len(devices) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(len(devices), mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_job, jobs))
    else:
        results = [_job(j) for j in jobs]
    oof_lp = [None] * len(fit)
    ev_lp = [np.zeros(len(it["pos"]), dtype=np.float64) for it in ev]
    for k, te_lp, e_lp in results:
        for j, lp in zip(folds[k][1], te_lp):
            oof_lp[j] = lp
        for j, lp in enumerate(e_lp):
            ev_lp[j] += lp / len(results)
    oof, oof_none = to_rows(fit, oof_lp)
    evs, ev_none = to_rows(ev, ev_lp)
    Path("artifacts").mkdir(exist_ok=True)
    out = Path(f"artifacts/tf_{a.mode}_{a.folds}_{tag()}.npz")
    np.savez(out, oof=oof, ev=evs, oof_none=oof_none, ev_none=ev_none)
    hit = np.mean([int(np.argmax(lp) == int(np.argmax(it["y"]))) for it, lp in zip(fit, oof_lp)])
    print(
        f"записан {out}; OOF точность выбора строки {hit:.4f}; готово за {time.time() - t0:.0f} с",
        flush=True,
    )


if __name__ == "__main__":
    main()
