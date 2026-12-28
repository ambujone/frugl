import json
import os
import subprocess
import sys
import tempfile
import unittest

ROWS = """date,category,amount
2026-05-02,travel,80.00
2026-05-03,food,12.50
2026-06-01,food,90.00
2025-05-09,office,7.00
"""


class Hidden(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "e.csv")
        with open(self.path, "w") as f:
            f.write(ROWS)

    def tearDown(self):
        self.dir.cleanup()

    def run_it(self, *args):
        cmd = [sys.executable, "-m", "expenses", *args]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

    def test_plain(self):
        want = "food            102.50\ntravel           80.00\noffice            7.00\ntotal           189.50\n"
        self.assertEqual(self.run_it(self.path).stdout, want)

    def test_json(self):
        got = json.loads(self.run_it(self.path, "--json").stdout)
        self.assertEqual(got["total"], 189.5)
        self.assertEqual(list(got["categories"].items()), [("food", 102.5), ("travel", 80.0), ("office", 7.0)])

    def test_month(self):
        got = json.loads(self.run_it("--month", "2026-05", "--json", self.path).stdout)
        self.assertEqual(got, {"total": 92.5, "categories": {"travel": 80.0, "food": 12.5}})
        self.assertIn("92.50", self.run_it(self.path, "--month", "2026-05").stdout)

    def test_wrong_month(self):
        for bad in ("May", "2026-13", "2026-5"):
            r = self.run_it(self.path, "--month", bad)
            self.assertEqual(r.returncode, 2)
            self.assertIn(bad, r.stderr)

    def test_no_file(self):
        r = self.run_it("nowhere.csv")
        self.assertEqual(r.returncode, 1)
        self.assertIn("nowhere.csv", r.stderr)
        self.assertEqual(len(r.stderr.strip().splitlines()), 1)
