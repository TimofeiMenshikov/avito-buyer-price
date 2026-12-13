"""Small synthetic checks, no dialogs from the task."""

import unittest
from types import SimpleNamespace
import json
import numpy as np
from h07 import proposals
from forms import choose


class AnswerTests(unittest.TestCase):
    def test_priority(self):
        base = np.array(["NONE", "10", "9 р"])
        right = np.array(["NONE", "10 р", "9 р."])
        extension = np.array(["тысяч 8", "10", "9 рублей"])
        self.assertEqual(choose(base, right, extension).tolist(), ["тысяч 8", "10 р", "9 рублей"])

    def test_prefix(self):
        text = "Дам тысяч 15"
        c = SimpleNamespace(msg_idx=0, k_start=text.index("15"), cand="15", base=0.6, span=0.7, span_long=0.6)
        for side in [False, True]:
            d = SimpleNamespace(payload=json.dumps([dict(text=text, side=side)]), base="15", vertical="Goods")
            result = [p[1] for p in proposals(d, [c])]
            self.assertEqual(result, [] if side else ["тысяч 15"])


if __name__ == "__main__":
    unittest.main()
