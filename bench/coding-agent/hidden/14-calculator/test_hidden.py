import pathlib
import re
import unittest

from calc.parse import evaluate


class Hidden(unittest.TestCase):
    def test_values(self):
        for text, want in {
            "2^3^2": 512, "-2^2": -4, "2*-3": -6, "2^-1": 0.5, "--2": 2, "(-2)^2": 4, "2*3^2": 18,
            "10 - 4 - 3": 3, "16 / 4 / 2": 2, "-(1 + 2)": -3, "1 - -1": 2, "1.5 * 2": 3, "2^-1^2": 0.5,
            "max(1, 2+3)": 5, "min(4)": 4, "min(3, -max(1, 2), 0) * 2": -4,
        }.items():
            self.assertEqual(evaluate(text), want, text)

    def test_names(self):
        self.assertAlmostEqual(evaluate("rate * 100", {"rate": 0.19}), 19)
        self.assertEqual(evaluate("-a_1^2 + b", {"a_1": 3, "b": 1}), -8)
        with self.assertRaisesRegex(ValueError, "price"):
            evaluate("price + 1", {"rate": 1})

    def test_errors(self):
        for text in ("", " ", "2 +", "2 3", "(1", "1)", "()", "*2", "2 $ 3", "max()", "max(1,)", "max(1 2)", "1,2", "2 ^", "foo(1)"):
            with self.assertRaises(ValueError, msg=text):
                evaluate(text)

    def test_no_eval(self):
        for f in pathlib.Path("calc").rglob("*.py"):
            self.assertIsNone(re.search(r"\b(eval|exec)\(", f.read_text()))
