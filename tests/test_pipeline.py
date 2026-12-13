"""Small deterministic tests. All text here is synthetic, no project data required."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bench import decide, metrics, save, top
from forms import choose
from price_words import proposals
from split import buckets, load, template
from verify import check


def payload(buyer, seller=""):
    return json.dumps(
        [{"side": False, "text": buyer}, {"side": True, "text": seller}], ensure_ascii=False
    )


class PipelineTests(unittest.TestCase):
    def test_exact_span_macro_and_none(self):
        df = pd.DataFrame(
            {
                "vertical": ["Goods"] * 5 + ["Transport", "Realty", "Services"],
                "target": ["20", "2,5к", "7", "NONE", "NONE", "8", "17", "30 руб."],
            }
        )
        result = metrics(df, ["20", "2500", "NONE", "9", "NONE", "8", "17", "30 руб"])
        self.assertEqual(result["Goods"], dict(P=3, T=3, C=1, F1=1 / 3, extra=1, miss=1, wrong=1))
        self.assertEqual(result["Services"]["wrong"], 1)
        self.assertAlmostEqual(result["macro"], (1 / 3 + 1 + 1 + 0) / 4)

    def test_template_ignores_case_punctuation_numbers_and_label(self):
        a, b = payload("ТЕСТ 42?"), payload("тест 888")
        self.assertEqual(template(a), template(b))
        self.assertNotEqual(template(a), template(payload("", "ТЕСТ 42?")))
        df = pd.DataFrame({"chat_id": ["007", "7"], "payload": [a, b], "target": ["42", "NONE"]})
        self.assertEqual(buckets(df).nunique(), 1)

    def test_top_follows_id_order_and_handles_missing_candidate(self):
        df = pd.DataFrame({"chat_id": ["1", "001", "3"], "vertical": ["Goods"] * 3})
        fr = pd.DataFrame({"chat_id": ["001", "1", "001"], "cand": ["7", "9", "7к"]})
        c, z = top(df, fr, np.array([0.22, 0.39, 0.40]))
        self.assertEqual(c.tolist(), ["9", "7к", "NONE"])
        self.assertEqual(decide(df, c, z, {"Goods": 0.40}).tolist(), ["NONE", "7к", "NONE"])

    def test_strict_submission_with_string_ids(self):
        df = pd.DataFrame(
            {
                "chat_id": ["007", "7"],
                "vertical": ["Goods", "Transport"],
                "payload": [payload("12,5к", "91"), payload("x")],
            }
        )
        with tempfile.TemporaryDirectory() as root:
            data, answer = Path(root) / "test.csv", Path(root) / "answer.csv"
            df.to_csv(data, index=False)
            save(df, ["12,5к", "NONE"], answer)
            self.assertEqual(load(answer).chat_id.tolist(), ["007", "7"])
            report = check(data, answer, expected=2)
            self.assertEqual(report["prices"], 1)
            self.assertEqual(report["with_comma"], 1)
            self.assertEqual(report["leading_zero_ids"], 1)
            for bad_id, bad_text in [
                ("7", "12,5к"),
                ("008", "12,5к"),
                ("007", "91"),
                ("007", ""),
                ("007", "12500"),
                ("007", "12,5к "),
            ]:
                with self.subTest(chat_id=bad_id, text=bad_text):
                    with answer.open("w", encoding="utf-8", newline="") as out:
                        csv.writer(out).writerows(
                            [["chat_id", "target_price"], [bad_id, bad_text], ["7", "NONE"]]
                        )
                    with self.assertRaises(ValueError):
                        check(data, answer, expected=2)


class AnswerTests(unittest.TestCase):
    def test_priority(self):
        base = np.array(["NONE", "10", "9 р"])
        right = np.array(["NONE", "10 р", "9 р."])
        extension = np.array(["тысяч 8", "10", "9 рублей"])
        self.assertEqual(choose(base, right, extension).tolist(), ["тысяч 8", "10 р", "9 рублей"])

    def test_prefix(self):
        text = "Дам тысяч 67"
        c = SimpleNamespace(
            msg_idx=0, k_start=text.index("67"), cand="67", base=0.6, span=0.7, span_long=0.6
        )
        for side in [False, True]:
            d = SimpleNamespace(
                payload=json.dumps([dict(text=text, side=side)]), base="67", vertical="Goods"
            )
            result = [p[1] for p in proposals(d, [c])]
            self.assertEqual(result, [] if side else ["тысяч 67"])


if __name__ == "__main__":
    unittest.main()
