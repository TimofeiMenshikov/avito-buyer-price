"""Re-rank cached q/r predictions by comparing offers across messages.

Expected input is produced by split.py and bench.py. Deliberately ignores the
precomputed trees and blend columns. Dev reads labels only from dev.csv.
Eval learns from full train. Only final includes validation labels in training.
Candidate exports are unique by (chat_id, cand), never by position alone.
"""

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from bench import top, metrics, save
from price_extractor.candidates import message_candidates
from price_extractor.features import VERTICALS
from split import load, buckets, SEED

TREE = dict(
    objective="binary",
    learning_rate=0.055,
    num_leaves=7,
    min_child_samples=28,
    feature_fraction=0.82,
    bagging_fraction=0.9,
    bagging_freq=1,
    lambda_l2=2.5,
    verbosity=-1,
    num_threads=2,
    seed=SEED,
    force_col_wise=True,
    deterministic=True,
)
ROUNDS = 130
L2 = 9.0
# Threshold for calibrated posteriors suggested by the F1/2 rule.
CUTOFF = 0.40


def read_scores(path, df):
    ids = set(df.chat_id)
    with path.open(encoding="utf-8", newline="") as inp:
        rows = [
            (
                d["chat_id"],
                d["cand"],
                int(d["msg_idx"]),
                int(d["k_start"]),
                float(d["q"]),
                float(d["r"]),
            )
            for d in csv.DictReader(inp)
            if d["chat_id"] in ids
        ]
    a = pd.DataFrame(rows, columns=["chat_id", "cand", "msg_idx", "k_start", "q", "r"])
    a["lq"] = logit(a.q.clip(1e-8, 1 - 1e-8))
    a["lr"] = logit(a.r.clip(1e-8, 1 - 1e-8))
    a["z"] = (a.lq + a.lr) * 0.5
    a["prob"] = expit(a.z)
    assert np.isfinite(a.prob).all()
    return a


def scale_diff(a, b):
    # Compare e.g. 850 and 900000, respecting the original answer string.
    d = a - b
    if 2.45 < abs(d) < 3.55 or 5.45 < abs(d) < 6.55:
        d -= 3 * round(d / 3)
    return d


def candidates(df, path):
    raw = read_scores(path, df)
    groups = raw.groupby("chat_id", sort=False).indices
    a = raw.to_dict("records")
    rows = []
    for chat_id, vertical, payload in zip(df.chat_id, df.vertical, df.payload):
        msgs = json.loads(payload)
        buyer = {}
        seller = []
        for i, m in enumerate(msgs):
            for c in message_candidates(m["text"] or "", i):
                if m["side"]:
                    if c.value >= 1 and not c.core_sub:
                        seller.append((i, math.log10(c.value)))
                else:
                    buyer[i, c.start, c.text] = c
        keys = groups.get(chat_id, [])
        assert len(buyer) == len(keys), "Incompatible score cache"
        if len(keys) == 0:
            continue
        # A repeated identical answer is a single alternative. Retain the
        # strongest occurrence as well as a separate last-mention feature.
        by_text = {}
        for idx in keys:
            d = a[idx]
            c = buyer[d["msg_idx"], d["k_start"], d["cand"]]
            d["item"] = c
            d["v"] = math.log10(max(0.0001, c.value))
            by_text.setdefault(c.text, []).append(d)
        choices = []
        for rep in by_text.values():
            d = max(rep, key=lambda x: (x["z"], x["msg_idx"]))
            d["last"] = max(x["msg_idx"] for x in rep if x["z"] >= min(-2, d["z"]))
            d["repeat"] = sum(x["z"] > -3 for x in rep) > 1
            choices.append(d)
        for d in choices:
            item = d["item"]
            n = item.msg_idx
            v = d["v"]
            prob = d["prob"]
            others = [j for j in choices if j is not d]
            competitors = [j for j in others if j["msg_idx"] != n]
            overlap = [
                j
                for j in others
                if j["msg_idx"] == n and j["item"].start < item.end and j["item"].end > item.start
            ]
            same_msg = [j for j in others if j["msg_idx"] == n and j not in overlap]
            o = max((j["prob"] for j in others), default=0.0)
            o_overlap = max((j["prob"] for j in overlap), default=0.0)
            o_msg = max((j["prob"] for j in same_msg), default=0.0)
            o_diff = max((j["prob"] for j in competitors), default=0.0)
            dot = item.text.endswith(".")
            text = msgs[n]["text"]
            left = text[: item.start].lower()
            right = text[item.end :].lower()
            seller_d = [scale_diff(v, x) for i, x in seller if i < n]
            feat = dict(
                bias=1,
                q=d["q"],
                r=d["r"],
                lq=np.clip(d["lq"], -7, 7),
                lr=np.clip(d["lr"], -7, 7),
                disagreement=abs(d["r"] - d["q"]),
                z=np.clip(d["z"], -7, 7),
                rep=d["repeat"],
                position=n / max(1, len(msgs) - 1),
                msg_first=n == 0,
                msg_last=n == len(msgs) - 1,
                chat_len=math.log(len(msgs)),
                digits=item.kind == "digits",
                unit=bool(item.unit),
                part=item.core_sub,
                dot=dot,
                before_dot=right.startswith("."),
                decimals=not float(item.raw_value).is_integer(),
                shorter=any(j["item"].start == item.start and j["item"].end > item.end for j in overlap),
                price_log=min(v, 8),
                price_round=item.raw_value % 10 == 0,
                n_num=math.log(len(choices)),
                msg_len=math.log(len(text) + 1),
                starts=item.start == 0,
                ends=item.end == len(text),
                chars=math.log(len(item.text) + 1),
                ask="?" in text,
                za=bool(re.search(r"\bза\s*$", left)),
                offer=bool(
                    re.search(
                        "бюджет|забер|готов|предлож|отда[дш]|возьму|давайте|куплю|максимум",
                        left + right,
                    )
                ),
                seller_equal=any(abs(x) < 1e-6 for x in seller_d),
                seller_more=any(-0.25 < x < -0.00001 for x in seller_d),
                seller_less=any(0.00001 < x < 0.25 for x in seller_d),
                rival=o,
                rival_overlap=o_overlap,
                rival_msg=o_msg,
                rival_diff=o_diff,
                margin=prob - o,
                plausible=prob,
                conflict=prob * o,
                z_conflict=np.clip(d["z"], -5, 4) * o,
            )
            for cat in VERTICALS:
                feat[cat] = vertical == cat
                feat[cat + "_prob"] = prob * (vertical == cat)
            for name in [
                "later",
                "earlier",
                "higher",
                "lower",
                "close_high",
                "close_low",
                "same_price",
                "new_high",
                "old_low",
                "late_low",
                "early_high",
                "last_rep",
                "late_same",
                "early_same",
                "later_raw",
                "earlier_raw",
            ]:
                feat[name] = 0.0
            for j in competitors:
                delta = scale_diff(v, j["v"])
                later = n > j["msg_idx"]
                high = delta > 1e-6
                low = delta < -1e-6
                near = abs(delta) < 0.25
                w = float(expit(0.85 * j["z"] + 1.45))
                conditions = dict(
                    later=later,
                    earlier=not later,
                    higher=high,
                    lower=low,
                    close_high=near and high,
                    close_low=near and low,
                    same_price=not high and not low,
                    new_high=later and high,
                    old_low=not later and low,
                    late_low=later and low,
                    early_high=not later and high,
                    last_rep=d["last"] > j["last"],
                    late_same=later and not high and not low,
                    early_same=not later and not high and not low,
                )
                for k, cond in conditions.items():
                    if cond:
                        feat[k] = max(feat[k], w)
                k = "later_raw" if later else "earlier_raw"
                feat[k] = max(feat[k], j["prob"])
            rows.append((chat_id, item.text, n, item.start, v, d["prob"], feat))
    frame = pd.DataFrame(
        [r[:-1] for r in rows],
        columns=["chat_id", "cand", "msg_idx", "k_start", "value", "prob"],
    )
    x = pd.DataFrame([r[-1] for r in rows], dtype=float)
    return frame, x


def posterior(x, y, g, xp, gp):
    """Multinomial logistic regression over exact spans and a fixed null logit of zero."""
    count = int(g.max()) + 1

    def objective(b):
        s = x @ b
        e = np.exp(s.clip(-80, 80))
        denom = 1 + np.bincount(g, weights=e, minlength=count)
        loss = np.log(denom).sum() - s @ y + (L2 / 2) * (b @ b)
        grad = x.T @ (e / denom[g] - y) + L2 * b
        return float(loss), grad

    opt = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=350, ftol=1e-9),
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    e = np.exp((xp @ opt.x).clip(-80, 80))
    return e / (1 + np.bincount(gp, weights=e))[gp]


def train(fr, x, mask, ev, xe):
    arr = x.to_numpy(dtype=np.float64)
    xp = xe.to_numpy(dtype=np.float64)
    y = fr.label.to_numpy(dtype=float)[mask]
    z = posterior(arr[mask], y, pd.factorize(fr.chat_id[mask])[0], xp, pd.factorize(ev.chat_id)[0])
    model = lgb.train(TREE, lgb.Dataset(arr[mask], y), ROUNDS)
    t = model.predict(xp, num_threads=2)
    return {"softmax": z, "trees": t, "mean": (z + t) / 2}


def choose(df, fr, key, scores):
    if key in ["latest", "maximum"]:
        # Simple alternatives only compete across messages. Keep the highest
        # confidence boundaries within each message.
        safe = fr.assign(score=scores).sort_values("score", ascending=False, kind="stable")
        one = safe.drop_duplicates(["chat_id", "msg_idx"])
        chosen = one[one.score >= 0.30].sort_values("msg_idx", ascending=False, kind="stable")
        if key == "maximum":
            chosen = chosen.sort_values("value", ascending=False, kind="stable")
        orig = safe.drop_duplicates("chat_id")
        c = pd.concat([chosen, orig]).drop_duplicates("chat_id").set_index("chat_id").reindex(df.chat_id)
        return c.cand.fillna("NONE").to_numpy(), orig.set_index("chat_id").score.reindex(df.chat_id).fillna(
            0.0
        ).to_numpy()
    return top(df, fr, scores)


# Locked after the four-fold dev experiment. Additional modes never retune.
CHOSEN = "mean"


def export_candidates(path, frame, features, scores, fold=None):
    vals = frame[["chat_id", "cand", "msg_idx", "k_start", "prob"]].copy()
    vals[["q", "r"]] = features[["q", "r"]]
    if fold is not None:
        vals["fold"] = fold
    for name in ("softmax", "trees", "mean"):
        assert np.isfinite(scores[name]).all()
        vals[name] = scores[name]
    assert not vals.duplicated(["chat_id", "cand"]).any()
    vals.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def run(a):
    t0 = time.monotonic()
    out = a.out or (a.private / "rival" if a.mode == "dev" else a.private / "rival" / a.mode)
    cache = a.cache or a.private / ("bench_final" if a.mode == "final" else "bench")
    out.mkdir(exist_ok=True, parents=True)
    data = load(a.private / "dev.csv" if a.mode == "dev" else a.data / "train.csv")
    if a.mode == "final":
        data = (
            pd.concat([data, load(a.data / "val.csv")], ignore_index=True)
            .drop_duplicates("chat_id")
            .reset_index(drop=True)
        )
    data["fold"] = buckets(data)
    assert set(data.fold) == ({1, 2, 3, 4} if a.mode == "dev" else set(range(5)))
    fr, x = candidates(data, cache / "oof.csv")
    fr["label"] = fr.cand == fr.chat_id.map(data.set_index("chat_id").target)
    fold = fr.chat_id.map(data.set_index("chat_id").fold).to_numpy()
    print("Features", x.shape, round(time.monotonic() - t0, 2), flush=True)
    reports = {
        "mode": a.mode,
        "seed": SEED,
        "params": TREE,
        "rounds": ROUNDS,
        "l2": L2,
        "cutoff": CUTOFF,
        "chosen": CHOSEN,
        "n_fit": len(data),
        "n_texts": len(fr),
        "feature_seconds": time.monotonic() - t0,
    }
    oof = {k: fr.prob.to_numpy() for k in ("raw", "latest", "maximum")}
    for i in sorted(set(fold)):
        val = fold == i
        scores = train(fr, x, ~val, fr[val], x[val])
        for k, vec in scores.items():
            oof.setdefault(k, np.zeros(len(fr)))[val] = vec
    reports["cross"] = {}
    for k, scores in oof.items():
        c, z = choose(data, fr, k, scores)
        p = np.where(z >= CUTOFF, c, "NONE")
        per = {str(i): metrics(data[data.fold == i], p[data.fold == i]) for i in sorted(set(fold))}
        result = metrics(data, p)
        reports["cross"][k] = dict(metrics=result, folds=per, seconds_cumulative=time.monotonic() - t0)
        if a.mode == "dev":
            save(data, p, out / (k + "_dev.csv"))
        if k == CHOSEN:
            save(data, p, out / "cross.csv")
            if a.mode == "dev":
                reports["sensitivity"] = {
                    str(cut): metrics(data, np.where(z >= cut, c, "NONE"))
                    for cut in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
                }
        print(
            k,
            round(result["macro"], 5),
            [round(result[v]["F1"], 5) for v in VERTICALS],
            [round(item["macro"], 5) for item in per.values()],
            flush=True,
        )
    export_candidates(out / "oof.csv", fr, x, oof, fold)
    if not a.cross_only:
        dataset = "test" if a.mode == "final" else "val"
        ev = pd.read_csv(
            a.private / (dataset + ".csv"),
            usecols=["chat_id", "vertical", "payload"],
            dtype=str,
            keep_default_na=False,
        )
        te, xe = candidates(ev, cache / "scores.csv")
        assert list(xe) == list(x)
        scores = train(fr, x, np.ones(len(fr), bool), te, xe)
        export_candidates(out / "scores.csv", te, xe, scores)
        c, z = choose(ev, te, CHOSEN, scores[CHOSEN])
        p = np.where(z >= CUTOFF, c, "NONE")
        assert all(isinstance(s, str) and s for s in p)
        save(ev, p, out / (dataset + ".csv"))
        reports["n_" + dataset] = len(p)
        reports["n_" + dataset + "_positive"] = int((p != "NONE").sum())
    reports["seconds"] = time.monotonic() - t0
    (out / "report.json").write_text(json.dumps(reports, indent=2))
    print(CHOSEN, reports["seconds"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "eval", "final"], nargs="?", default="dev")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Original labeled train.csv and val.csv",
    )
    parser.add_argument("--private", type=Path, default=Path("private"), help="Outputs of split.py")
    parser.add_argument("--cache", type=Path, help="Path containing bench.py oof.csv and scores.csv")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--cross-only", action="store_true")
    with threadpool_limits(limits=2):
        run(parser.parse_args())
