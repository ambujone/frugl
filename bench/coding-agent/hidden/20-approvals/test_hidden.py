import copy
import unittest

from office.order import Circle, blocked_by, rounds
from office.steps import parse

TEXT = """
pay: order, invoice
order: budget, legal
budget: team
invoice: order
legal:
"""


class Hidden(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("a: b, c\nb: c"), {"a": {"b", "c"}, "b": {"c"}, "c": set()})

    def test_rounds(self):
        rules = parse(TEXT)
        before = copy.deepcopy(rules)
        self.assertEqual(rounds(rules), [["legal", "team"], ["budget"], ["order"], ["invoice"], ["pay"]])
        self.assertEqual(rules, before)
        self.assertEqual(rounds({}), [])

    def test_circle(self):
        with self.assertRaises(Circle) as e:
            rounds(parse("x: c\nc: b\nb: a\na: c\nfree:"))
        self.assertEqual(list(e.exception.steps), ["a", "c", "b"])
        self.assertIsInstance(e.exception, ValueError)
        with self.assertRaises(Circle) as e:
            rounds(parse("z: z"))
        self.assertEqual(list(e.exception.steps), ["z"])

    def test_blocked_by(self):
        rules = parse(TEXT)
        self.assertEqual(blocked_by(rules, "order"), {"budget", "legal", "team"})
        self.assertEqual(blocked_by(rules, "legal"), set())
        with self.assertRaises(KeyError):
            blocked_by(rules, "party")
