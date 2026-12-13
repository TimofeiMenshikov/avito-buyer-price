"""Generate missing buyer price spans and score them using their observed subspans."""

import json
import re
from collections import defaultdict

# Amounts may be written out in full, abbreviated, or split into two scales.
UNITS = r"(?:один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять)"
TENS = r"(?:десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|(?:пять|шесть|семь|восемь)(?:де)?сят|девяносто)"
HUNDREDS = r"(?:сто|двести|триста|четыреста|(?:пять|шесть|семь|восемь|девять)сот)"
WORD = rf"(?:{HUNDREDS}(?:\s+{TENS})?(?:\s+{UNITS})?|{TENS}(?:\s+{UNITS})?|{UNITS}|полтора|полторы)"
M = r"(?:миллион(?:а|ов)?|мил+ь?|млн|лям(?:а|ов|чик)?|лимон(?:а|ов)?)"
K = r"(?:тыс(?:яч(?:а|и|у)?)?|тыщ(?:а|у|и)?|т[.]?\s?[рp]|[тkк])"
R = r"(?:руб(?:ль|ля|лей)?|[рp₽])"
FOREIGN = r"(?:евро|доллар(?:а|ов|ы)?|бакс(?:а|ов|ы)?|дирхам(?:а|ов|ы)?|тенге|юан(?:ь|я|ей)|[$€])"
SCALE = rf"(?:{K}(?:\.?\s*{R})?|{R})"
NUM = r"\d{1,7}(?:[.,]\d{1,3})?"
# Misspellings and informal currency words. Do not repair the spelling in output.
SLANG = r"(?:т[ыи]с[яа]?ч[аиу]?|т[ыи][мшщчс]ь?|т[ыи]?с?ч|тс[чя]|тыш[аи]?|т[ыи]щ[ьиа]?|тыс[ьъ]|тысячь|рубл[её]в|руб[а-я]й|ру[лпв]|урб|рбу|рубъ|рэ|ре|рупий|рупи[йя]|рубле[йи]|рубас(?:а|ов|ик)?|р[тб]|косар(?:ь|я|ей)|штук[аиу]?|кос(?:а|ов)?|тонн[аыу]?)"
RATE = r"(?:кв\.?\s*м(?:[2²])?|квадрат|метр|м[2²]|час|сутки|день|смену|месяц|человека|кг|км)"
PATTERNS = {
    "million": rf"(?:(?:\d{{1,2}}|{WORD})\s*(?:{M}|[мл])|{M})\.?\s*(?:\d{{2,3}}|{WORD})(?:\s*{SCALE})?",
    "prefix": rf"(?:тысяч[аиу]?|тыс\.?|тыщ[аиу]?|рубл(?:ей|я)|{M})\s+(?:за\s+)?{NUM}",
    "split": rf"\d{{1,3}}(?:\s+[.,]\s*|[.,]\s+|:)\d{{3}}(?:\s*\.?\s*{SCALE})?",
    "unit": rf"{NUM}(?:[.,]\d{{3}})*\s*[.,]\s*{SCALE}",
    "slang": rf"{NUM}\s*(?:{SLANG}|{FOREIGN})",
    "diminutive": rf"{M}\s+(?:чик|ок|ик)",
    "words": rf"{WORD}(?:\s+(?:{M}|{K})(?:\s+{WORD})?)?\s*(?:{SCALE}|{FOREIGN})",
    "rate": rf"{NUM}\s*(?:{SCALE})?\s*(?:/|за\s+(?:1\s*)?){RATE}",
    "utilities": rf"{NUM}\s*(?:{SCALE}\.?)?\s*(?:\+|с)\s*к\.?\s*у",
}
RULES = {k: re.compile(r"(?<!\w)(?:" + p + r")(?!\w)", re.I) for k, p in PATTERNS.items()}
OFFER = re.compile(
    r"\b(?:предлагаю|предложу|бюджет|заберу|готов\w*|отдадите|возьму|куплю|согласен|рассчитываю|максимум|плачу|дам)\b",
    re.I,
)
PRIOR = re.compile(r"(?:\d|" + WORD + r")\s*$", re.I)


def proposals(row, candidates):
    known = {c.cand for c in candidates}
    bymsg = defaultdict(list)
    for c in candidates:
        bymsg[c.msg_idx].append(c)
    for i, msg in enumerate(json.loads(row.payload)):
        if msg["side"]:
            continue
        text = msg["text"]
        for rule, pattern in RULES.items():
            for match in pattern.finditer(text):
                a, b = match.span()
                value = match.group()
                if value in known or ("\n" in value):
                    continue
                if rule in ("prefix", "million") and PRIOR.search(text[:a]):
                    continue
                # Avoid attaching a preposition from the next clause or
                # a currency word belonging to a preceding price.
                if rule == "unit" and re.search(r"[,\.]\s+[ктр]\Z", value, re.I):
                    continue
                if rule == "prefix" and re.search(r"(?:^руб\w*\s+за\b|\d{4,})", value, re.I):
                    continue
                if rule == "utilities" and row.vertical != "Realty":
                    continue
                parts = [c for c in bymsg[i] if a <= c.k_start and c.k_start + len(c.cand) <= b]
                if row.base != "NONE" and not any(c.cand == row.base for c in parts):
                    continue
                score = max((c.base for c in parts), default=0.0)
                span = max((max(c.span, c.span_long) for c in parts), default=0.0)
                cue = OFFER.search(text[max(0, a - 35) : b + 35]) is not None
                if rule in ("rate", "utilities"):
                    # Qualifiers are inconsistently included, keep confident answers.
                    ok = (
                        0.10 <= score < 0.4
                        and span >= 0.45
                        and (score >= 0.30 or "/" in value or rule == "utilities")
                    ) or (score >= 0.4 and rule == "utilities")
                elif rule in ("words", "million"):
                    ok = score >= 0.2 or span >= 0.55 or (cue and (span >= 0.1 or rule == "words"))
                elif rule == "split":
                    ok = span >= 0.48 and (score < 0.4 or cue)
                elif rule == "prefix":
                    ok = score >= 0.30 or span >= 0.7 or (cue and score >= 0.10)
                else:
                    ok = score >= 0.25 or span >= 0.48 or (cue and span >= 0.10)
                if rule not in ("million", "slang") and score >= 0.95:
                    continue
                if ok:
                    yield score + span * 0.25, value, rule


def predict(train, tc, query, qc):
    grouped = defaultdict(list)
    for c in qc.itertuples():
        grouped[c.chat_id].append(c)
    return [
        max(proposals(row, grouped[row.chat_id]), default=(0, row.base, ""))[1]
        for row in query.itertuples()
    ]


if __name__ == "__main__":
    from forms import run

    run(
        predict,
        "price_words",
        "Дополнение границ сумм по словарю и оценкам фрагментов. Пороги base 0.1–0.4, span 0.45–0.7, контекст ±35 символов. Без случайности.",
    )
