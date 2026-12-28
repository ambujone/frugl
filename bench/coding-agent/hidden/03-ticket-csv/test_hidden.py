import unittest

from tickets.load import load
from tickets.stats import by_status


class Hidden(unittest.TestCase):
    def test_quotes(self):
        text = 'id,subject,status\r\n1,"Hello, it says ""no""",open\r\n2,"two\nlines",closed\r\n'
        got = load(text)
        self.assertEqual([t["subject"] for t in got], ['Hello, it says "no"', "two\nlines"])
        self.assertEqual(by_status(text), {"open": 1, "closed": 1})

    def test_header(self):
        self.assertEqual(load("ID, Subject ,STATUS\n1,a,open\n"), [{"id": "1", "subject": "a", "status": "open"}])

    def test_empty_rows(self):
        self.assertEqual(len(load("id,status\n\n1,open\n\n\n2,open\n\n")), 2)

    def test_wrong_rows(self):
        for bad in ("2", "2,open,x"):
            with self.assertRaisesRegex(ValueError, r"row 2\b"):
                load(f"id,status\n1,open\n\n{bad}\n")
