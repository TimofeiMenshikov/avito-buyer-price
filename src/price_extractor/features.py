"""Признаки кандидатов: позиция в диалоге, форма записи, масштаб суммы, контекст."""

from __future__ import annotations

import json
import math
import re

import pandas as pd

from .candidates import Candidate, message_candidates

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
WORD = re.compile(r"[а-яёa-z]+|[?!+/%№$₽€]|\d+", re.IGNORECASE)

KEYWORDS = {
    "kw_za": r"(?<![а-яё])за(?![а-яё])",
    "kw_otdad": r"отдад|отдаш|отдай|уступ|скин|подвин",
    "kw_mogu": r"могу|готов|предлож|предлага|давайте|давай|возьму|заберу|забрал|куплю|беру",
    "kw_budget": r"бюджет|максимум|макс\b|потолок|не больше|не более|в пределах|рассчитыва|располага|на руках|есть только|имеется",
    "kw_torg": r"торг|скидк|уступ|дорог|дешевл",
    "kw_deliv": r"доставк|пересыл|почт|сдэк|cdek|отправк",
    "kw_exchange": r"обмен|доплат|доплач",
    "kw_mileage": r"\bкм\b|пробег|тыс\.? ?км",
    "kw_year": r"год[ау]?\b|\bг\.|\bгг\b",
    "kw_size": r"\bсм\b|\bмм\b|размер|\bкв\b|м2|м²|кв\.|сот[ойки]|этаж",
    "kw_age": r"\bлет\b|\bгода\b|возраст",
    "kw_time": r"\d[:.]\d\d|час|минут|утр|вечер|завтра|сегодня|числ",
    "kw_phone": r"\+7|\b8\d{10}\b|телефон|номер|ватсап|whatsapp|тг|telegram",
    "kw_month": r"мес|месяц|в месяц|сутк|ночь",
    "kw_question": r"\?",
    "kw_util": r"комму|\bку\b|счетчик|счётчик|залог|депозит|комисс",
    "kw_neg": r"\bне\b|\bнет\b",
    "kw_seller_price": r"цена|стоит|стоимость|прайс|просите|хотите",
}
KW_RE = {k: re.compile(v, re.IGNORECASE) for k, v in KEYWORDS.items()}

UNIT_CLASSES = {
    "": 0,
    "к": 1,
    "k": 1,
    "кк": 2,
    "т": 3,
    "тр": 4,
    "тыс": 5,
    "тысяч": 6,
    "тысячи": 6,
    "тысячу": 6,
    "тысяча": 6,
    "тыщ": 7,
    "млн": 8,
    "мл": 8,
    "мил": 8,
    "м": 9,
    "р": 10,
    "руб": 11,
    "рублей": 12,
    "рубля": 12,
    "₽": 13,
    "$": 14,
    "лям": 15,
    "миллион": 16,
    "миллиона": 16,
    "миллионов": 16,
}


def _char_class(ch: str) -> int:
    if ch == "":
        return 0
    if ch in "   ":
        return 1
    if ch == "\n":
        return 2
    if ch == ".":
        return 3
    if ch == ",":
        return 4
    if ch == "?":
        return 5
    if ch == "!":
        return 6
    if ch.isdigit():
        return 7
    if ch.isalpha():
        return 8
    if ch in ")(":
        return 9
    if ch in "-–—":
        return 10
    if ch in "/+":
        return 11
    return 12


def _log(v: float) -> float:
    return math.log10(v) if v and v > 0 else -1.0


def _words(s: str) -> list[str]:
    return [w.lower() for w in WORD.findall(s)]


def dialog_candidates(payload: str):
    msgs = json.loads(payload)
    cands: list[Candidate] = []
    for i, m in enumerate(msgs):
        if m.get("side"):  # продавец — его суммы ответом не считаются
            continue
        cands.extend(message_candidates(m.get("text") or "", i))
    return msgs, cands


def _seller_values(msgs) -> list[float]:
    vals = []
    for i, m in enumerate(msgs):
        if not m.get("side"):
            continue
        for c in message_candidates(m.get("text") or "", i):
            if c.kind == "digits" and c.core_sub == 0 and c.value >= 10:
                vals.append(c.value)
    return vals


def _seller_values_pos(msgs):
    out = []
    for i, m in enumerate(msgs):
        if not m.get("side"):
            continue
        for c in message_candidates(m.get("text") or "", i):
            if c.kind == "digits" and c.core_sub == 0 and c.raw_value >= 1:
                out.append((i, c.value, c.raw_value))
    return out


def prev_seller_full(msgs, idx):
    for m in reversed(msgs[:idx]):
        if m.get("side"):
            return m.get("text") or ""
    return ""


def _tf_text(vert, prev_s, text, s, e, next_s):
    """Вход кросс-энкодера: вертикаль, реплика продавца до, реплика покупателя с выделенным кандидатом, реплика продавца после."""
    left = text[max(0, s - 220) : s]
    right = text[e : e + 160]
    return (
        f"{vert}. Продавец: {prev_s[-160:]} || Покупатель: {left}[[{text[s:e]}]]{right}"
        f" || Продавец: {next_s[:120]}"
    )


def build_frame(df: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    rows = []
    for chat_id, vert, payload, target in zip(
        df["chat_id"],
        df["vertical"],
        df["payload"],
        df["target"] if with_target else [None] * len(df),
    ):
        msgs, cands = dialog_candidates(payload)
        if not cands:
            continue
        n_msgs = len(msgs)
        buyer_idx = [i for i, m in enumerate(msgs) if not m.get("side")]
        buyer_rank = {i: r for r, i in enumerate(buyer_idx)}
        seller_vals = _seller_values(msgs)
        seller_pos = _seller_values_pos(msgs)
        msg_full: dict[int, list] = {}
        for c in cands:
            if c.core_sub == 0 and c.unit == "" and c.kind == "digits":
                msg_full.setdefault(c.msg_idx, []).append(c.start)
        s_max = max(seller_vals) if seller_vals else 0.0
        s_min = min(seller_vals) if seller_vals else 0.0
        s_first = seller_vals[0] if seller_vals else 0.0
        seller_text = " ".join((m.get("text") or "") for m in msgs if m.get("side"))
        full = [c for c in cands if c.core_sub == 0]
        main_vals = sorted({c.value for c in full if c.kind == "digits"})
        b_max = max(main_vals) if main_vals else 0.0
        core_counts: dict[str, int] = {}
        for c in full:
            core_counts[c.core] = core_counts.get(c.core, 0) + 1
        variants_per_core: dict[tuple, int] = {}
        for c in cands:
            k = (c.msg_idx, c.start)
            variants_per_core[k] = variants_per_core.get(k, 0) + 1
        maxend_per_core: dict[tuple, int] = {}
        for c in cands:
            k = (c.msg_idx, c.start)
            maxend_per_core[k] = max(maxend_per_core.get(k, 0), c.end)
        last_buyer = buyer_idx[-1] if buyer_idx else 0
        msg_kw = {}
        for c in cands:
            text = msgs[c.msg_idx].get("text") or ""
            if c.msg_idx not in msg_kw:
                msg_kw[c.msg_idx] = {k: int(bool(r.search(text))) for k, r in KW_RE.items()}
            before, after = text[: c.start], text[c.end :]
            lw = _words(before)[-4:]
            rw = _words(after)[:4]
            prev_side = msgs[c.msg_idx - 1].get("side") if c.msg_idx > 0 else None
            next_side = msgs[c.msg_idx + 1].get("side") if c.msg_idx + 1 < n_msgs else None
            # следующая реплика продавца (реакция на предложение)
            next_seller = ""
            for m in msgs[c.msg_idx + 1 :]:
                if m.get("side"):
                    next_seller = (m.get("text") or "")[:200]
                    break
            prev_seller = ""
            for m in reversed(msgs[: c.msg_idx]):
                if m.get("side"):
                    prev_seller = (m.get("text") or "")[-200:].lower()
                    break
            next_buyer = ""
            for m in msgs[c.msg_idx + 1 :]:
                if not m.get("side"):
                    next_buyer = (m.get("text") or "")[:120].lower()
                    break
            starts = sorted(msg_full.get(c.msg_idx, []))
            pos_in_msg = starts.index(c.start) if c.start in starts else -1
            s_before = [v for (i, v, rv) in seller_pos if i < c.msg_idx]
            s_after = [v for (i, v, rv) in seller_pos if i > c.msg_idx]

            def _same(vals, x):
                return int(any(abs(v - x) <= 1e-6 * max(1, x) for v in vals))

            sb_raw = [rv for (i, v, rv) in seller_pos if i < c.msg_idx]
            stripped = re.sub(r"[\s?!.,)(]+", "", text)
            digits = re.sub(r"\D", "", c.core)
            local_l = before[-25:].lower()
            local_r = after[:25].lower()
            r = {
                "chat_id": chat_id,
                "vertical": vert,
                "cand": c.text,
                "label": int(target is not None and c.text == target),
                "v_" + vert: 1,
                "vert_id": VERTICALS.index(vert) if vert in VERTICALS else -1,
                "n_msgs": n_msgs,
                "n_buyer": len(buyer_idx),
                "msg_idx": c.msg_idx,
                "msg_from_end": n_msgs - 1 - c.msg_idx,
                "buyer_rank": buyer_rank.get(c.msg_idx, -1),
                "buyer_from_end": len(buyer_idx) - 1 - buyer_rank.get(c.msg_idx, 0),
                "is_last_buyer": int(c.msg_idx == last_buyer),
                "prev_side": -1 if prev_side is None else int(prev_side),
                "next_side": -1 if next_side is None else int(next_side),
                "msg_len": len(text),
                "msg_words": len(_words(text)),
                "cand_len": len(c.text),
                "cand_share": len(c.text) / max(1, len(text)),
                "msg_only_number": int(stripped == re.sub(r"[\s?!.,)(]+", "", c.text)),
                "start_rel": c.start / max(1, len(text)),
                "chars_before": c.start,
                "chars_after": len(text) - c.end,
                "prev_char": _char_class(before[-1:] if before else ""),
                "prev_char2": _char_class(before[-2:-1] if len(before) > 1 else ""),
                "next_char": _char_class(after[:1]),
                "next_char2": _char_class(after[1:2]),
                "ends_dot": int(c.text.endswith(".")),
                "next_is_dot_end": int(after[:1] == "." and (len(after) == 1 or after[1:2] in " \n")),
                "kind_words": int(c.kind == "words"),
                "n_groups": c.n_groups,
                "core_sub": c.core_sub,
                "n_digits": len(digits),
                "core_has_space": int(bool(re.search(r"[   ]", c.core))),
                "core_has_dot": int("." in c.core),
                "core_has_comma": int("," in c.core),
                "unit_id": UNIT_CLASSES.get(c.unit.split(" ")[0] if c.unit else "", 20 + len(c.unit)),
                "unit_n_tokens": len(c.unit.split(" ")) if c.unit else 0,
                "unit_space": int(c.unit_raw[:1] in "   ") if c.unit_raw else -1,
                "has_unit": int(bool(c.unit)),
                "is_longest_variant": int(c.end == maxend_per_core[(c.msg_idx, c.start)]),
                "n_variants": variants_per_core[(c.msg_idx, c.start)],
                "log_value": _log(c.value),
                "log_raw": _log(c.raw_value),
                "raw_is_int": int(float(c.raw_value).is_integer()),
                "yearlike": int(c.unit == "" and len(digits) == 4 and 1950 <= c.raw_value <= 2035),
                "phonelike": int(len(digits) >= 10),
                "leading_zero": int(digits[:1] == "0" and len(digits) > 1),
                "round": int(
                    c.raw_value > 0 and float(c.raw_value).is_integer() and int(c.raw_value) % 10 == 0
                ),
                "s_max_log": _log(s_max),
                "ratio_smax": _log(c.value) - _log(s_max) if s_max and c.value else -9,
                "ratio_smin": _log(c.value) - _log(s_min) if s_min and c.value else -9,
                "ratio_sfirst": _log(c.value) - _log(s_first) if s_first and c.value else -9,
                "raw_ratio_smax": _log(c.raw_value) - _log(s_max) if s_max and c.raw_value else -9,
                "n_seller_vals": len(seller_vals),
                "core_in_seller": int(bool(c.core) and c.core in seller_text),
                "text_in_seller": int(c.text in seller_text),
                "core_repeat": core_counts.get(c.core, 0),
                "n_cands": len(cands),
                "n_full_vals": len(main_vals),
                "value_rank": (main_vals.index(c.value) / max(1, len(main_vals) - 1))
                if c.value in main_vals
                else -1,
                "is_max_val": int(c.value == b_max and c.kind == "digits"),
                "ratio_bmax": _log(c.value) - _log(b_max) if b_max and c.value else -9,
                "loc_za": int(bool(re.search(r"(?:^|[^а-яё])за\s*$", local_l))),
                "loc_do": int(bool(re.search(r"(?:^|[^а-яё])до\s*$", local_l))),
                "loc_ot": int(bool(re.search(r"(?:^|[^а-яё])от\s*$", local_l))),
                "loc_max": int(bool(re.search(r"максимум|макс\.?\s*$|не больше\s*$|потолок", local_l))),
                "loc_range_l": int(bool(re.search(r"\d\s*[-–—]\s*$", local_l))),
                "loc_range_r": int(bool(re.match(r"\s*[-–—]\s*\d", local_r))),
                "loc_plus_r": int(bool(re.match(r"\s*\+", local_r))),
                "loc_km_r": int(bool(re.match(r"\s*(км|тыс\.? ?км|т\.? ?км|мото)", local_r))),
                "loc_god_r": int(bool(re.match(r"\s*(г\.|год|гг|лет)", local_r))),
                "loc_sht_r": int(
                    bool(
                        re.match(
                            r"\s*(шт|штук|кг|г\b|м2|м²|кв|см|мм|л\b|литр|сот|%|процент|час|мин|дн|день|раз|человек|чел)",
                            local_r,
                        )
                    )
                ),
                "loc_skidka": int(
                    bool(re.search(r"скидк|сбав|подвин|уступ|минус", local_l + " " + local_r))
                ),
                "loc_dostav": int(
                    bool(re.search(r"доставк|сдэк|почт|пересыл|отправк", local_l + " " + local_r))
                ),
                "loc_dopl": int(bool(re.search(r"доплат|обмен|разниц", local_l + " " + local_r))),
                "loc_q_r": int("?" in local_r[:8]),
                "next_seller_neg": int(
                    bool(
                        re.search(
                            r"\bнет\b|не отда|не могу|не готов|не устраивает|мало|продан|нет,",
                            next_seller.lower(),
                        )
                    )
                ),
                "next_seller_pos": int(
                    bool(
                        re.search(
                            r"\bда\b|хорошо|договорились|ок\b|давайте|можно|согласен|согласна|забирайте",
                            next_seller.lower(),
                        )
                    )
                ),
                "n_nums_in_msg": len(starts),
                "pos_in_msg": pos_in_msg,
                "is_last_in_msg": int(pos_in_msg == len(starts) - 1) if pos_in_msg >= 0 else -1,
                "seller_same_before": _same(s_before, c.value) or _same(sb_raw, c.raw_value),
                "seller_same_after": _same(s_after, c.value),
                "s_before_max_log": _log(max(s_before)) if s_before else -1,
                "ratio_sbefore": _log(c.value) - _log(max(s_before)) if s_before and c.value else -9,
                "ratio_sbefore_min": _log(c.value) - _log(min(s_before)) if s_before and c.value else -9,
                "ratio_safter": _log(c.value) - _log(min(s_after)) if s_after and c.value else -9,
                "prev_seller_ask": int(
                    bool(
                        re.search(
                            r"за сколько|ваша цена|ваше предложение|предлагайте|сколько (?:готовы|хотите|предлож)|ваш бюджет|какой бюджет|в каком бюджете|сколько дадите|ваш вариант",
                            prev_seller,
                        )
                    )
                ),
                "prev_seller_has_num": int(bool(re.search(r"\d", prev_seller))),
                "loc_neg_r": int(bool(re.match(r"[\s,.)]*(не|нет)\b", local_r))),
                "loc_neg_l": int(bool(re.search(r"(?:^|[^а-яё])(не|нет)\s+(?:за\s*)?$", local_l))),
                "next_buyer_bad": int(bool(re.search(r"ужас|дорог|много|нет|не\b", next_buyer))),
                "loc_model_l": int(
                    bool(re.search(r"[a-zа-яё]{2,}\s*$", before[-12:].lower()))
                    and not re.search(
                        r"(за|до|от|по|бюджет|максимум|предлагаю|готов|могу|около|примерно|где-то|в районе|тыс|ну)\s*$",
                        local_l,
                    )
                ),
                "ctx": " ".join(
                    ["L_" + w for w in lw]
                    + ["R_" + w for w in rw]
                    + ["L1_" + (lw[-1] if lw else "^"), "R1_" + (rw[0] if rw else "$")]
                ),
                "msg_bow": text.lower()[:400],
                "k_start": c.start,
                "tf_text": _tf_text(
                    vert, prev_seller_full(msgs, c.msg_idx), text, c.start, c.end, next_seller
                ),
            }
            r.update({k: v for k, v in msg_kw[c.msg_idx].items()})
            rows.append(r)
    out = pd.DataFrame(rows)
    for v in VERTICALS:
        col = "v_" + v
        if col not in out:
            out[col] = 0
        out[col] = out[col].fillna(0)
    return out
