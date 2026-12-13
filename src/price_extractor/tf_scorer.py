"""Кросс-энкодер: оценка «этот выделенный фрагмент — ответ».

Его OOF-оценка идёт признаком в LightGBM. Обучение — по фолдам с группировкой
по chat_id, предсказание для отложенной выборки — среднее моделей фолдов.

Настройка через окружение:
  TF_MODEL    путь/имя модели
  TF_LR, TF_EPOCHS, TF_BS   гиперпараметры (по умолчанию 6e-5, 2, 32)
  TF_DEVICES  список устройств через запятую, напр. "cuda:0,cuda:1" — фолды
              обучаются параллельно, по одному процессу на элемент списка
  TF_LORA     ранг LoRA (0 — полное дообучение). Для LLM (Qwen3-8B): базовые
              веса во fp16 заморожены, адаптеры и голова-классификатор — fp32
  TF_MAX_LEN, TF_PRED_BS   длина входа в токенах и батч предсказания
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# transformers 5.x на CUDA по умолчанию тянет «hub kernels» из интернета — не нужно
os.environ.setdefault("USE_HUB_KERNELS", "NO")
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = os.environ["TF_MODEL"]
MAX_LEN = int(os.environ.get("TF_MAX_LEN", "192"))


LR = float(os.environ.get("TF_LR", "6e-5"))
EPOCHS = int(os.environ.get("TF_EPOCHS", "2"))
BS = int(os.environ.get("TF_BS", "32"))
LORA = int(os.environ.get("TF_LORA", "0"))
PRED_BS = int(os.environ.get("TF_PRED_BS", "128"))


def model_tag() -> str:
    return Path(MODEL_NAME).name


def _device():
    if os.environ.get("TF_DEVICE"):
        return torch.device(os.environ["TF_DEVICE"])
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _Enc:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def batches(self, texts, labels=None, bs=32, shuffle=False, seed=0):
        # батчи из текстов близкой длины — меньше паддинга, быстрее на MPS
        lens = np.array([len(t) for t in texts])
        rng = np.random.default_rng(seed)
        idx = np.arange(len(texts))
        if shuffle:
            rng.shuffle(idx)
            chunk = bs * 50
            idx = np.concatenate(
                [c[np.argsort(lens[c])] for c in np.array_split(idx, max(1, len(idx) // chunk))]
            )
        else:
            idx = idx[np.argsort(lens)]
        blocks = [idx[i : i + bs] for i in range(0, len(idx), bs)]
        if shuffle:
            rng.shuffle(blocks)
        for b in blocks:
            enc = self.tok(
                [texts[j] for j in b],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            y = None if labels is None else torch.tensor(labels[b], dtype=torch.float32)
            yield b, enc, y


def _load_model(enc: _Enc, dev):
    if not LORA:
        return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(dev)
    from peft import LoraConfig, get_peft_model

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, dtype=torch.float16
    )
    if enc.tok.pad_token_id is None:
        enc.tok.pad_token = enc.tok.eos_token
    model.config.pad_token_id = enc.tok.pad_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(
        r=LORA,
        lora_alpha=2 * LORA,
        lora_dropout=0.05,
        task_type="SEQ_CLS",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # обучаемое — в fp32, иначе GradScaler не работает
        if p.requires_grad:
            p.data = p.data.float()
    return model.to(dev)


def train_one(texts, labels, epochs=None, bs=None, lr=None, seed=0, log=True):
    epochs, bs, lr = epochs or EPOCHS, bs or BS, lr or LR
    torch.manual_seed(seed)
    dev = _device()
    amp = dev.type == "cuda"  # fp16 на V100/CUDA; на MPS/CPU — fp32
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    enc = _Enc()
    model = _load_model(enc, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(texts) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps)
    )
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        for _, x, y in enc.batches(texts, labels, bs, shuffle=True, seed=seed + ep):
            x = {k: v.to(dev) for k, v in x.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                out = model(**x).logits.squeeze(-1)
            loss = lossf(out.float(), y.to(dev))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            step += 1
            if log and step % 300 == 0:
                print(
                    f"    шаг {step}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f} с)",
                    flush=True,
                )
    model.eval()
    return enc, model


@torch.no_grad()
def predict(enc_model, texts, bs=None):
    bs = bs or PRED_BS
    enc, model = enc_model
    dev = next(model.parameters()).device
    out = np.zeros(len(texts), dtype=np.float32)
    for b, x, _ in enc.batches(texts, None, bs):
        x = {k: v.to(dev) for k, v in x.items()}
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out[b] = model(**x).logits.squeeze(-1).float().cpu().numpy()
    return out


def _fold_job(args):
    k, dev, tr_texts, tr_y, te_texts, ev_texts = args
    if dev:
        os.environ["TF_DEVICE"] = dev
    t0 = time.time()
    em = train_one(tr_texts, tr_y, seed=k, log=(k == 0))
    te_pred, ev_pred = predict(em, te_texts), predict(em, ev_texts)
    print(f"  фолд {k + 1} готов за {time.time() - t0:.0f} с ({dev or _device()})", flush=True)
    return k, te_pred, ev_pred


def oof_and_holdout(fr_fit: pd.DataFrame, fr_eval: pd.DataFrame, n_splits=5):
    texts = fr_fit["tf_text"].tolist()
    y = fr_fit["label"].values.astype(np.float32)
    ev_texts = fr_eval["tf_text"].tolist()
    oof = np.zeros(len(fr_fit), dtype=np.float32)
    ev = np.zeros(len(fr_eval), dtype=np.float32)
    folds = list(GroupKFold(n_splits=n_splits).split(fr_fit, groups=fr_fit["chat_id"]))
    devices = [d for d in os.environ.get("TF_DEVICES", "").split(",") if d]
    jobs = [
        (
            k,
            devices[k % len(devices)] if devices else None,
            [texts[i] for i in tr],
            y[tr],
            [texts[i] for i in te],
            ev_texts,
        )
        for k, (tr, te) in enumerate(folds)
    ]
    print(
        f"  модель {model_tag()}: lr {LR}, эпох {EPOCHS}, батч {BS}, устройства {devices or [str(_device())]}",
        flush=True,
    )
    if len(devices) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(len(devices), mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_fold_job, jobs))
    else:
        results = []
        for j in jobs:
            results.append(_fold_job(j))
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
    for k, te_pred, ev_pred in results:
        oof[folds[k][1]] = te_pred
        ev += ev_pred / n_splits
    return oof, ev
