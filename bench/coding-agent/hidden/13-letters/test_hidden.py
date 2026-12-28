import unittest

from letters.fill import MissingFields, fill


class Hidden(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(fill("{{ a }}{{a}}{{  a}}", {"a": 0}), "000")

    def test_filters(self):
        self.assertEqual(fill("{{a|upper}} {{ a | lower }}", {"a": "Bo"}), "BO bo")
        self.assertEqual(fill('{{a|or "you"}} {{b|or "you"}}', {"a": ""}), "you you")
        self.assertEqual(fill('{{a|or "dear customer"|upper}}', {}), "DEAR CUSTOMER")
        self.assertEqual(fill('{{a|upper|or "x"}}', {"a": "b"}), "B")

    def test_filled_once(self):
        self.assertEqual(fill("{{a}} {{b}}", {"a": "{{b}}", "b": "{{a}}"}), "{{b}} {{a}}")
        self.assertEqual(fill("{{a}}", {"a": r"\1 \{{x"}), r"\1 \{{x")

    def test_escape(self):
        self.assertEqual(fill(r"write \{{name}} for {{name}}", {"name": "Ann"}), "write {{name}} for Ann")

    def test_missing(self):
        with self.assertRaises(MissingFields) as e:
            fill('{{b}} {{a}} {{b|upper}} {{c|or "x"}} {{d}}', {"d": 1})
        self.assertEqual(list(e.exception.names), ["b", "a"])
        self.assertIsInstance(e.exception, KeyError)

    def test_unknown_word(self):
        with self.assertRaisesRegex(ValueError, "title"):
            fill("{{a|title}}", {"a": "x"})
