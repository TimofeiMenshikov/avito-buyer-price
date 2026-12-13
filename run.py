"""Точка входа.

python run.py eval   — обучить на train, пороги по OOF на train, оценить на val
python run.py final  — обучить на train+val, пороги по OOF, предсказать test → answer.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from price_extractor.features import build_frame
from price_extractor.model import (
    Ranker,
    dialog_features,
    dialog_labels,
    dialog_oof,
    dialog_top,
    f1_by_vertical,
    fit_dialog_model,
    oof_scores,
    predict_dialogs,
    top_per_dialog,
    tune_thresholds,
)


def load(path: Path) -> pd.DataFrame:
    # chat_id и target читаем строками: «007» должно остаться «007», «NONE» — не NaN
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def add_tf_scores(fr_fit, fr_eval, name, oof, ev):
    fr_fit[f"{name}_score"], fr_eval[f"{name}_score"] = oof, ev
    for fr in (fr_fit, fr_eval):  # оценка относительно лучшего кандидата диалога
        fr[f"{name}_rel"] = fr[f"{name}_score"] - fr.groupby("chat_id")[f"{name}_score"].transform("max")


def fmt(d):
    return {k: round(v, 4) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "final"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="answer.csv")
    ap.add_argument(
        "--tf", action="store_true", help="добавить оценку кросс-энкодера признаком (модель — TF_MODEL)"
    )
    ap.add_argument("--tf-folds", type=int, default=4)
    ap.add_argument("--tf-extra", default="", help="теги кешированных кросс-энкодеров через запятую")
    a = ap.parse_args()
    data = Path(a.data)
    t0 = time.time()

    # в train 10 chat_id повторяются (тот же диалог, иногда разная разметка) — оставляем первую строку
    train = load(data / "train.csv").drop_duplicates("chat_id").reset_index(drop=True)
    val = load(data / "val.csv")
    if a.mode == "eval":
        fit_df, eval_df = train, val
    else:
        fit_df, eval_df = (
            pd.concat([train, val], ignore_index=True).drop_duplicates("chat_id").reset_index(drop=True),
            load(data / "test.csv"),
        )

    fr_fit = build_frame(fit_df, with_target=True)
    fr_eval = build_frame(eval_df, with_target=(a.mode == "eval"))
    print(f"кандидатов: fit {len(fr_fit)}, eval {len(fr_eval)}  ({time.time() - t0:.0f} с)")

    if a.tf:
        from price_extractor.tf_scorer import model_tag

        cache = Path(f"artifacts/tf_{a.mode}_{a.tf_folds}_{model_tag()}.npz")
        if cache.exists() and len(np.load(cache)["oof"]) == len(fr_fit):
            z = np.load(cache)
            tf_oof, tf_ev = z["oof"], z["ev"]
        else:
            from price_extractor.tf_scorer import oof_and_holdout

            tf_oof, tf_ev = oof_and_holdout(fr_fit, fr_eval, n_splits=a.tf_folds)
            Path("artifacts").mkdir(exist_ok=True)
            np.savez(cache, oof=tf_oof, ev=tf_ev)
        add_tf_scores(fr_fit, fr_eval, "tf", tf_oof, tf_ev)
        print(f"кросс-энкодер {model_tag()} готов ({time.time() - t0:.0f} с)")
    # оценки других, уже посчитанных кросс-энкодеров (тот же режим и число фолдов)
    for tag in [t for t in a.tf_extra.split(",") if t]:
        z = np.load(f"artifacts/tf_{a.mode}_{a.tf_folds}_{tag}.npz")
        assert len(z["oof"]) == len(fr_fit) and len(z["ev"]) == len(fr_eval), tag
        add_tf_scores(fr_fit, fr_eval, f"tf_{tag}", z["oof"], z["ev"])
        print(f"добавлены оценки {tag}")

    # 1-й уровень: ранжирование кандидатов. OOF-оценки нужны для порогов и для 2-го уровня.
    oof = oof_scores(fr_fit)
    model = Ranker().fit(fr_fit)
    ev_scores = model.predict(fr_eval)

    thr1 = tune_thresholds(fit_df, top_per_dialog(fr_fit, oof))
    pred1 = predict_dialogs(eval_df, top_per_dialog(fr_eval, ev_scores), thr1)
    print("уровень 1, пороги:", thr1)

    # 2-й уровень: вероятность, что лидер диалога — верный ответ.
    dfe_fit = dialog_features(fr_fit, oof, fit_df)
    y = dialog_labels(dfe_fit, fit_df)
    oof2 = dialog_oof(dfe_fit, y)
    thr2 = tune_thresholds(fit_df, dialog_top(dfe_fit, oof2))
    print("уровень 2, пороги:", thr2)
    oof_f1_1 = f1_by_vertical(fit_df, predict_dialogs(fit_df, top_per_dialog(fr_fit, oof), thr1))
    oof_f1_2 = f1_by_vertical(fit_df, predict_dialogs(fit_df, dialog_top(dfe_fit, oof2), thr2))
    print("OOF F1 ур.1:", fmt(oof_f1_1))
    print("OOF F1 ур.2:", fmt(oof_f1_2))
    m2 = fit_dialog_model(dfe_fit, y)
    dfe_ev = dialog_features(fr_eval, ev_scores, eval_df)
    top2 = dialog_top(dfe_ev, m2.predict(dfe_ev.drop(columns=["top_cand"])))
    pred2 = predict_dialogs(eval_df, top2, thr2)
    # какой уровень отдавать, решает только OOF на обучающих данных (val/test не смотрим)
    use2 = oof_f1_2["macro"] > oof_f1_1["macro"]
    pred = pred2 if use2 else pred1
    score = (
        top2.reindex(eval_df["chat_id"])["score"].values
        if use2
        else top_per_dialog(fr_eval, ev_scores).reindex(eval_df["chat_id"])["score"].values
    )
    print("ответ берётся с уровня", 2 if use2 else 1)

    Path("artifacts").mkdir(exist_ok=True)
    if a.mode == "eval":
        print("VAL F1 ур.1:", fmt(f1_by_vertical(eval_df, pred1)))
        print("VAL F1 ур.2:", fmt(f1_by_vertical(eval_df, pred2)))
        print("VAL F1 итог:", fmt(f1_by_vertical(eval_df, pred)))
        eval_df.assign(pred=pred.values, pred1=pred1.values, pred2=pred2.values, score=score).drop(
            columns=["payload"]
        ).to_csv("artifacts/val_pred.csv", index=False)
    else:
        ans = pd.DataFrame({"chat_id": eval_df["chat_id"], "target_price": pred.values})
        ans.to_csv(a.out, index=False, encoding="utf-8")
        print(f"записан {a.out}: {len(ans)} строк, с ценой {int((ans.target_price != 'NONE').sum())}")
        Path("artifacts/thresholds.json").write_text(
            json.dumps({"level1": thr1, "level2": thr2, "used_level": 2 if use2 else 1}, indent=1)
        )
    print(f"готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
