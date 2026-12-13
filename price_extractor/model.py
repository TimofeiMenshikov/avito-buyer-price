"""Ранжирующая модель над кандидатами + выбор порога «цена / NONE» по вертикалям."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold

from .features import VERTICALS

NON_FEATURES = {"chat_id", "vertical", "cand", "label", "ctx", "msg_bow", "k_start", "tf_text"}

LGB_PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=20,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    verbose=-1, seed=42, num_threads=8,
)
N_ROUNDS = 700


class Ranker:
    def __init__(self, params=None, n_rounds=N_ROUNDS):
        self.params = dict(LGB_PARAMS, **(params or {}))
        self.n_rounds = n_rounds

    def _matrix(self, fr: pd.DataFrame, fit: bool):
        if fit:
            self.dense_cols = [c for c in fr.columns if c not in NON_FEATURES]
            self.ctx_vec = CountVectorizer(token_pattern=r"\S+", min_df=5, binary=True, lowercase=False)
            self.bow_vec = CountVectorizer(ngram_range=(1, 2), min_df=10, max_features=20000, binary=True)
            ctx = self.ctx_vec.fit_transform(fr["ctx"])
            bow = self.bow_vec.fit_transform(fr["msg_bow"])
        else:
            ctx = self.ctx_vec.transform(fr["ctx"])
            bow = self.bow_vec.transform(fr["msg_bow"])
        dense = sparse.csr_matrix(fr.reindex(columns=self.dense_cols).fillna(0).astype(np.float32).values)
        return sparse.hstack([dense, ctx, bow]).tocsr().astype(np.float32)

    def fit(self, fr: pd.DataFrame):
        X = self._matrix(fr, fit=True)
        self.model = lgb.train(self.params, lgb.Dataset(X, fr["label"].values), self.n_rounds)
        return self

    def predict(self, fr: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._matrix(fr, fit=False))


def oof_scores(fr: pd.DataFrame, n_splits=5, **kw) -> np.ndarray:
    oof = np.zeros(len(fr))
    for tr, te in GroupKFold(n_splits=n_splits).split(fr, groups=fr["chat_id"]):
        m = Ranker(**kw).fit(fr.iloc[tr])
        oof[te] = m.predict(fr.iloc[te])
    return oof


def top_per_dialog(fr: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    t = fr[["chat_id", "vertical", "cand"]].copy()
    t["score"] = scores
    t = t.sort_values("score", ascending=False).drop_duplicates("chat_id")
    return t.set_index("chat_id")


def predict_dialogs(df: pd.DataFrame, top: pd.DataFrame, thr: dict) -> pd.Series:
    out = []
    for cid, vert in zip(df["chat_id"], df["vertical"]):
        if cid in top.index and top.at[cid, "score"] >= thr.get(vert, 0.5):
            out.append(top.at[cid, "cand"])
        else:
            out.append("NONE")
    return pd.Series(out, index=df.index)


def f1_by_vertical(df: pd.DataFrame, pred: pd.Series) -> dict:
    res = {}
    for v in VERTICALS:
        m = df["vertical"] == v
        gold, pr = df.loc[m, "target"], pred[m]
        P = int((pr != "NONE").sum())
        T = int((gold != "NONE").sum())
        C = int(((pr != "NONE") & (pr == gold)).sum())
        res[v] = 2 * C / (P + T) if P + T else 0.0
    res["macro"] = float(np.mean([res[v] for v in VERTICALS]))
    return res


def tune_thresholds(df: pd.DataFrame, top: pd.DataFrame, grid=None) -> dict:
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.96, 0.01), 2)
    thr = {}
    for v in VERTICALS:
        sub = df[df["vertical"] == v]
        best = (-1, 0.5)
        for t in grid:
            f = f1_by_vertical(sub.assign(vertical=v), predict_dialogs(sub, top, {v: t}))[v]
            if f > best[0] + 1e-9:
                best = (f, t)
        thr[v] = float(best[1])
    return thr


# ---------- второй уровень: решение «цена / NONE» на уровне диалога ----------

def dialog_features(fr: pd.DataFrame, scores: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """Признаки диалога из оценок кандидатов: насколько уверен лидер и есть ли конкуренты."""
    t = fr[["chat_id", "cand", "log_value", "has_unit", "msg_idx", "is_max_val"]].copy()
    t["score"] = scores
    t = t.sort_values(["chat_id", "score"], ascending=[True, False])
    g = t.groupby("chat_id", sort=False)
    first = g.head(1).set_index("chat_id")
    # второй по силе кандидат с другим текстом
    t2 = t[~t.set_index(["chat_id", "cand"]).index.isin(first.reset_index().set_index(["chat_id", "cand"]).index)]
    second = t2.groupby("chat_id").head(1).set_index("chat_id")
    agg = g["score"].agg(["sum", "count", "mean"])
    out = pd.DataFrame(index=df["chat_id"].values)
    out["vert_id"] = df["vertical"].map({v: i for i, v in enumerate(VERTICALS)}).values
    out["s1"] = first["score"].reindex(out.index).fillna(0).values
    out["s2"] = second["score"].reindex(out.index).fillna(0).values
    out["gap"] = out["s1"] - out["s2"]
    out["s_sum"] = agg["sum"].reindex(out.index).fillna(0).values
    out["n_c"] = agg["count"].reindex(out.index).fillna(0).values
    out["top_logv"] = first["log_value"].reindex(out.index).fillna(-2).values
    out["top_unit"] = first["has_unit"].reindex(out.index).fillna(-1).values
    out["top_is_max"] = first["is_max_val"].reindex(out.index).fillna(-1).values
    msgs = df["payload"].map(json.loads)
    out["n_msgs"] = msgs.map(len).values
    out["n_buyer"] = msgs.map(lambda m: sum(not x.get("side") for x in m)).values
    btxt = msgs.map(lambda m: " ".join((x.get("text") or "") for x in m if not x.get("side")).lower())
    for k, pat in {"b_torg": r"торг|скидк|уступ|отдад|за сколько", "b_budget": r"бюджет|максимум|на руках",
                   "b_za": r"(?<![а-яё])за \d", "b_q": r"\?"}.items():
        out[k] = btxt.str.contains(pat, regex=True).astype(int).values
    out["top_cand"] = first["cand"].reindex(out.index).fillna("NONE").values
    return out


DLG_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=30,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=7)


def dialog_labels(dfeat: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    return (dfeat["top_cand"].values == df["target"].values).astype(int)


def fit_dialog_model(dfeat: pd.DataFrame, y: np.ndarray):
    X = dfeat.drop(columns=["top_cand"])
    return lgb.train(DLG_PARAMS, lgb.Dataset(X, y), 400)


def dialog_oof(dfeat: pd.DataFrame, y: np.ndarray, n_splits=5) -> np.ndarray:
    oof = np.zeros(len(dfeat))
    from sklearn.model_selection import KFold
    for tr, te in KFold(n_splits, shuffle=True, random_state=0).split(dfeat):
        m = fit_dialog_model(dfeat.iloc[tr], y[tr])
        oof[te] = m.predict(dfeat.iloc[te].drop(columns=["top_cand"]))
    return oof


def dialog_top(dfeat: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"cand": dfeat["top_cand"].values, "score": prob}, index=dfeat.index)
