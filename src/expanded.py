"""Генерация кандидатов-цен из реплик диалога.

Кандидат — это точный фрагмент текста реплики (подстрока), который может
оказаться ответом. Для одного числа генерируется несколько вариантов границ:
только число, число + единица («к», «тыс», «₽», «т.р.» ...), с точкой и без.
Какой вариант верный, решает модель ранжирования.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Группы цифр могут разделяться обычными и неразрывными пробелами, апострофами или точками.
SEP_CHARS = " \u00a0\u202f.,'\u2019"
# точка с пробелами вокруг или «:» — только перед группой ровно из трёх цифр:
# Запятую с пробелом считаю разделителем элементов перечисления.
SPACED_SEP = re.compile(r"[ \u00a0\u202f]?[.:][ \u00a0\u202f]?")
DIGIT_RUN = re.compile(r"\d+")

# Единицы после числа. Порядок важен: длинные раньше коротких.
UNIT_TOKENS = [
    "миллионов",
    "миллиона",
    "миллион",
    "миллиончиков",
    "мильонов",
    "мильона",
    "мильон",
    "милионов",
    "милиона",
    "милион",
    "миль",
    "тыр",
    "тис",
    "тысяче",
    "млрд",
    "млн",
    "мил",
    "мл",
    "лямов",
    "ляма",
    "лям",
    "тысячами",
    "тысячах",
    "тысячи",
    "тысяча",
    "тысячу",
    "тысяч",
    "тыщи",
    "тыщу",
    "тыщ",
    "тыс",
    "косаря",
    "косарей",
    "косарь",
    "кос",
    "рублями",
    "рублях",
    "рублей",
    "рубля",
    "рубль",
    "руб",
    "р",
    "тр",
    "т",
    "кк",
    "к",
    "k",
    "м",
    "₽",
    "$",
    "usd",
    "евро",
    "€",
    "долларов",
    "доллара",
    "баксов",
    # опечатки и жаргон — в разметке такие хвосты входят в ответ
    "тысч",
    "тысячь",
    "тисяч",
    "тисич",
    "тиш",
    "тсч",
    "тыч",
    "тч",
    "тым",
    "рэ",
    "рт",
    "мр",
    "лимонов",
    "лимона",
    "лимон",
    "лур",
]
# нормализация опечаток к основной форме (для множителя и признака единицы)
UNIT_ALIAS = {
    "тысч": "тысяч",
    "тысячь": "тысяч",
    "тисяч": "тысяч",
    "тисич": "тысяч",
    "тиш": "тыщ",
    "тсч": "тыс",
    "тыч": "тыс",
    "тч": "тыс",
    "тым": "тыс",
    "рэ": "р",
    "рт": "тр",
    "мр": "млн",
    "лимонов": "лям",
    "лимона": "лям",
    "лимон": "лям",
}
SYMBOLS = ["₽", "$", "€"]
_unit_alt = "|".join(re.escape(u) for u in sorted(UNIT_TOKENS, key=len, reverse=True) if u not in SYMBOLS)
# После буквенной единицы нужна граница слова. Валютный знак сам задаёт границу.
UNIT_RE = re.compile(
    r"(?:%s)|(?:(?:%s)(?![a-zа-яё0-9]))" % ("|".join(map(re.escape, SYMBOLS)), _unit_alt), re.IGNORECASE
)
SPACES = "   "

# Суммы, записанные словами.
NUM_WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "трёхсот": 300,
    "трехсот": 300,
    "двухсот": 200,
    "пятисот": 500,
    "полтора": 1.5,
    "полторы": 1.5,
    "пол": 0.5,
    "сотку": 100,
    "сотка": 100,
    "сотня": 100,
    "сотни": 100,
    "полтинник": 50,
    "полтос": 50,
    "десятку": 10,
    "десятка": 10,
    "пятёрку": 5,
    "пятерку": 5,
    "пятихатку": 500,
    "двестиписят": 250,
    "двестипятьдесят": 250,
    "пару": 2,
    "пара": 2,
    "тысячу": 1000,
    "тысяча": 1000,
    "тысяч": 1000,
    "тысячи": 1000,
    "тыщу": 1000,
    "косарь": 1000,
    "миллион": 1e6,
    "миллиона": 1e6,
    "миллионов": 1e6,
    "мильон": 1e6,
    "лям": 1e6,
    "лямон": 1e6,
    "ляма": 1e6,
    "полмиллиона": 5e5,
    "пол-миллиона": 5e5,
    "лимон": 1e6,
    "лимона": 1e6,
    "милион": 1e6,
    "единичку": 1,
}
WORD_TAIL = {"рублей", "руб", "рубля", "р", "т", "тр", "к", "цены"}
WORD_RE = re.compile(r"[а-яёa-z\-]+", re.IGNORECASE)

MULT = {
    "к": 1e3,
    "k": 1e3,
    "т": 1e3,
    "тр": 1e3,
    "тыс": 1e3,
    "тысяч": 1e3,
    "тысячи": 1e3,
    "тысяча": 1e3,
    "тысячу": 1e3,
    "тыщ": 1e3,
    "тыщи": 1e3,
    "тыщу": 1e3,
    "кос": 1e3,
    "косарь": 1e3,
    "косаря": 1e3,
    "косарей": 1e3,
    "тысячах": 1e3,
    "тысячами": 1e3,
    "кк": 1e6,
    "млн": 1e6,
    "мл": 1e6,
    "мил": 1e6,
    "лям": 1e6,
    "ляма": 1e6,
    "лямов": 1e6,
    "миллион": 1e6,
    "миллиона": 1e6,
    "миллионов": 1e6,
    "мильон": 1e6,
    "мильона": 1e6,
    "мильонов": 1e6,
    "м": 1e6,
    "млрд": 1e9,
    "милион": 1e6,
    "милиона": 1e6,
    "милионов": 1e6,
    "миль": 1e6,
    "тыр": 1e3,
    "тис": 1e3,
    "тысяче": 1e3,
}


@dataclass
class Candidate:
    text: str  # точный фрагмент — то, что пойдёт в ответ
    msg_idx: int  # номер реплики в диалоге
    start: int  # позиция в тексте реплики
    end: int
    core: str  # числовая часть
    unit: str  # нормализованная единица ("" если нет)
    unit_raw: str  # хвост после числа как в тексте
    value: float  # грубая оценка суммы в рублях (с учётом множителя)
    raw_value: float  # число без множителя
    kind: str  # digits / words
    n_groups: int  # число групп цифр в ядре
    core_sub: int  # 1 если ядро — не максимальная цепочка групп
    extra: dict = field(default_factory=dict)


def parse_core(core: str) -> float:
    """Преобразовать числовую часть суммы для сравнения величин."""
    s = re.sub(r"[ \u00a0\u202f]*([.,:'\u2019])[ \u00a0\u202f]*", r"\1", core)
    for ch in "\u00a0\u202f'\u2019:":
        s = s.replace(ch, " ")
    groups = re.split(r"[ .,]", s)
    seps = re.findall(r"[ .,]", s)
    if not seps:
        return float(groups[0])
    # последний разделитель — десятичный, если после него 1-2 цифры и это , или .
    if seps[-1] in ",." and len(groups[-1]) in (1, 2) and all(len(g) == 3 for g in groups[1:-1]):
        intpart = "".join(groups[:-1])
        return float(intpart + "." + groups[-1])
    return float("".join(groups))


def _unit_chains(text: str, pos: int, max_tokens: int = 3):
    """Варианты хвоста-единицы, начинающегося с pos. Возвращает [(end, unit_raw, unit_norm)]."""
    out = []
    i = pos
    norm_tokens: list[str] = []
    for _ in range(max_tokens):
        j = i
        # до 1 пробела перед единицей
        if j < len(text) and text[j] in SPACES:
            j += 1
        # «т. р.» / «т.р» — после точки может идти единица
        m = UNIT_RE.match(text, j)
        if not m:
            break
        tok = m.group(0).lower()
        tok = UNIT_ALIAS.get(tok, tok)
        # одиночная «р»/«т»/«м»/«к» после пробела + буква-кириллица дальше уже отсечены lookahead'ом
        norm_tokens.append(tok)
        e = m.end()
        out.append((e, text[pos:e], " ".join(norm_tokens)))
        if e < len(text) and text[e] == ".":
            out.append((e + 1, text[pos : e + 1], " ".join(norm_tokens)))
            e += 1
        i = e
    return out


def digit_candidates(text: str, msg_idx: int) -> list[Candidate]:
    runs = [(m.start(), m.end()) for m in DIGIT_RUN.finditer(text)]
    if not runs:
        return []
    # цепочки групп, соединённых ровно одним символом-разделителем
    chains: list[list[tuple[int, int]]] = []
    cur = [runs[0]]
    for a, b in zip(runs, runs[1:]):
        gap = text[a[1] : b[0]]
        if (len(gap) == 1 and gap in SEP_CHARS) or (b[1] - b[0] == 3 and SPACED_SEP.fullmatch(gap)):
            cur.append(b)
        else:
            chains.append(cur)
            cur = [b]
    chains.append(cur)

    cands = []
    for ch in chains:
        n = len(ch)
        for i in range(n):
            for j in range(i, min(n, i + 4)):
                s, e = ch[i][0], ch[j][1]
                # не начинаем ядро сразу после цифры/буквы (кроме перехода через разделитель)
                core = text[s:e]
                try:
                    raw = parse_core(core)
                except ValueError:
                    continue
                is_sub = int(not (i == 0 and j == n - 1))
                variants = [(e, "", "")] + _unit_chains(text, e)
                extra = []
                for end, unit_raw, unit_norm in variants:
                    # После миллионов могут идти тысячи без явного обозначения единицы.
                    if MULT.get(unit_norm.split(" ")[0]) == 1e6:
                        m2 = re.match(r"[ \u00a0]?\d+(?:[ .]\d{3})*", text[end:])
                        if m2:
                            e2 = end + m2.end()
                            extra.append((e2, text[e:e2], unit_norm + " +"))
                            # Часть с тысячами может иметь свою единицу и обозначение валюты.
                            for e3, _, un3 in _unit_chains(text, e2):
                                extra.append((e3, text[e:e3], unit_norm + " + " + un3))
                    # Учитываю указание периода оплаты за месяц.
                    m3 = re.match(r" ?/ ?(?:мес(?:яц)?|час|сутки|м2)(?![а-яё0-9])", text[end:], re.I)
                    if m3:
                        extra.append(
                            (end + m3.end(), text[e : end + m3.end()], (unit_norm + " /мес").strip())
                        )
                    # Учитываю приписку о налогах и коммунальных услугах.
                    m4 = re.match(r"\.?[ \u00a0]?с[ \u00a0]?(?:ку|ндс)(?![а-яё])", text[end:], re.I)
                    if m4:
                        extra.append(
                            (end + m4.end(), text[e : end + m4.end()], (unit_norm + " +ку").strip())
                        )
                variants += extra
                seen_end = set()
                for end, unit_raw, unit_norm in variants:
                    if end in seen_end:
                        continue
                    seen_end.add(end)
                    first = unit_norm.split(" ")[0] if unit_norm else ""
                    mult = MULT.get(first, 1.0)
                    cands.append(
                        Candidate(
                            text=text[s:end],
                            msg_idx=msg_idx,
                            start=s,
                            end=end,
                            core=core,
                            unit=unit_norm,
                            unit_raw=unit_raw,
                            value=raw * mult,
                            raw_value=raw,
                            kind="digits",
                            n_groups=j - i + 1,
                            core_sub=is_sub,
                        )
                    )
    return cands


def word_candidates(text: str, msg_idx: int) -> list[Candidate]:
    toks = [(m.start(), m.end(), m.group(0).lower()) for m in WORD_RE.finditer(text)]
    cands = []
    i = 0
    while i < len(toks):
        if toks[i][2] not in NUM_WORDS:
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and toks[j + 1][2] in NUM_WORDS and toks[j + 1][0] - toks[j][1] <= 2:
            j += 1
        # все подпоследовательности, начинающиеся в i..j, + хвост-единица
        for a in range(i, j + 1):
            for b in range(a, min(j + 1, a + 4)):
                ends = [b]
                if b + 1 < len(toks) and toks[b + 1][2] in WORD_TAIL and toks[b + 1][0] - toks[b][1] <= 2:
                    ends.append(b + 1)
                for eb in ends:
                    s, e = toks[a][0], toks[eb][1]
                    words = [t[2] for t in toks[a : b + 1]]
                    val = 0.0
                    for w in words:
                        v = NUM_WORDS[w]
                        if v >= 1000 and val:
                            val *= v
                        elif v >= 1000:
                            val = v
                        else:
                            val += v
                    cands.append(
                        Candidate(
                            text=text[s:e],
                            msg_idx=msg_idx,
                            start=s,
                            end=e,
                            core=text[s : toks[b][1]],
                            unit=toks[eb][2] if eb > b else "",
                            unit_raw=text[toks[b][1] : e],
                            value=val,
                            raw_value=val,
                            kind="words",
                            n_groups=b - a + 1,
                            core_sub=0,
                        )
                    )
        i = j + 1
    return cands


# Единица перед числом без явного множителя слева.
PREFIX_RE = re.compile(
    r"(?<![\dа-яёa-z])(?<!\d[ \u00a0])(тысяч|тыс|тыщ|мил|милион|миллион|лям)[ \u00a0]+(?:за[ \u00a0]+)?(\d+)(?!\d)",
    re.IGNORECASE,
)


def prefix_candidates(text: str, msg_idx: int) -> list[Candidate]:
    out = []
    for m in PREFIX_RE.finditer(text):
        unit = m.group(1).lower()
        n = float(m.group(2))
        # После миллиона число может обозначать дополнительную сумму в тысячах.
        value = n * 1e3 if MULT.get(unit) == 1e3 else 1e6 + (n * 1e3 if n < 1000 else n)
        out.append(
            Candidate(
                text=m.group(0),
                msg_idx=msg_idx,
                start=m.start(),
                end=m.end(),
                core=m.group(2),
                unit=unit,
                unit_raw=text[m.start() : m.start(2)],
                value=value,
                raw_value=n,
                kind="digits",
                n_groups=1,
                core_sub=0,
                extra={"prefix": 1},
            )
        )
    return out


def message_candidates(text: str, msg_idx: int) -> list[Candidate]:
    return (
        digit_candidates(text, msg_idx)
        + word_candidates(text, msg_idx)
        + prefix_candidates(text, msg_idx)
    )
