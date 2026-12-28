import unittest

from office.steps import parse


class Steps(unittest.TestCase):
    def test_parse(self):
        got = parse("order: budget, legal # both\nbudget:\nlegal\n")
        self.assertEqual(got, {"order": {"budget", "legal"}, "budget": set(), "legal": set()})
