"""Re-estimate an offer's right boundary among variants with a shared left edge."""

import json
import re

from sklearn.linear_model import LogisticRegression

SEED = 20261212
MODELS = ("q", "r", "base", "boost_long", "span", "span_long")


def pairs(d, c, training):
    # Compare each alternative with the original winner at the exact same offset.
    indexed = d.set_index("chat_id")
    loc = ["chat_id", "msg_idx", "k_start"]
    leaders = c[c.cand == c.chat_id.map(indexed.best)]
    matches = c.merge(leaders[loc + ["cand", *MODELS]], on=loc, suffixes=("", "_b"))
    pending = matches[matches.cand != matches.cand_b]
    if training:
        target = pending.chat_id.map(indexed.target)
        pending = pending[(target == pending.cand) | (target == pending.cand_b)]
    else:
        pending = pending[pending.base_b + pending.base >= 0.4]
    results = {True: [], False: []}
    for r in pending.itertuples(index=False):
        a, b = r.cand, r.cand_b
        direction = 1 if len(a) > len(b) else -1
        short, long = sorted((a, b), key=len)
        if not long.startswith(short):
            continue
        extra = long[len(short) :]
        dot = extra == "."
        msg = json.loads(indexed.at[r.chat_id, "payload"])[r.msg_idx]["text"]
        after = msg[r.k_start + len(long) :]
        nxt = after.lstrip()[:1]
        space = after[:1].isspace()
        compound = bool(re.search(r"[а-яёa-z]\.\s*[а-яёa-z]", short, re.I))
        features = [
            min(1, len(short) / 10),
            min(1, len(extra) / 5),
            short[-1].isdigit(),
            short[-1].isalpha(),
            long.endswith("."),
            bool(re.search(r"[а-яёa-z]{2,}$", short, re.I)),
            not nxt,
            space,
            nxt.isupper(),
            nxt.islower(),
            nxt == "?",
            3 * compound,
            3 * (nxt == ","),
            2 * (space and nxt.islower()),
            2 * (compound and (not nxt or space)),
            nxt == ".",
            2 * bool(re.search(r"\.\s+\w+$", short)),
            extra[0].isspace(),
            extra[-1].isalpha(),
            extra[-1].isdigit(),
        ]
        # Keep the structural cues prominent for punctuation. The neural
        # extractors often assign both variants to the same token span.
        scale = 0.35 if dot else 1.0
        for key in MODELS:
            diff = (getattr(r, key) - getattr(r, key + "_b")) * direction
            features += [diff * scale]
        label = indexed.at[r.chat_id, "target"] == long if training else None
        results[dot].append(
            (
                features,
                label,
                r.chat_id,
                short,
                long,
                direction,
                r.base + r.base_b,
                compound or nxt == ",",
            )
        )
    return results


def predict(train, tc, query, qc):
    tr, qu = pairs(train, tc, True), pairs(query, qc, False)
    updates = {}
    for dot in (False, True):
        if not qu[dot] or len({p[1] for p in tr[dot]}) < 2:
            continue
        model = LogisticRegression(random_state=SEED, max_iter=500)
        model.fit([p[0] for p in tr[dot]], [p[1] for p in tr[dot]])
        probs = model.predict_proba([p[0] for p in qu[dot]])[:, 1]
        for prob, (_, _, key, short, long, direction, mass, joined) in zip(probs, qu[dot]):
            # Only pool scores where punctuation likely belongs to the unit.
            pool = dot and joined and prob >= 0.6 and mass >= 0.4
            alt = prob if direction > 0 else 1.0 - prob
            if (alt >= 0.55 or pool) and (dot or alt >= 0.8):
                if key not in updates or alt > updates[key][0]:
                    updates[key] = (alt, long if prob >= 0.5 else short, pool)
    result = query.base.to_numpy(copy=True, dtype=object)
    for i, key in enumerate(query.chat_id):
        if key in updates and (result[i] != "NONE" or updates[key][2]):
            result[i] = updates[key][1]
    return result


if __name__ == "__main__":
    from forms import run

    run(
        predict,
        "boundary",
        "Логистический выбор правой границы по контексту, единицам и 6 оценкам, C=1, пороги 0.55/0.8, объединение при 0.6, seed=20261212",
    )
