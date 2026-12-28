import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime as T

from desk.deadline import deadline


class Hidden(unittest.TestCase):
    def test_over_night(self):
        self.assertEqual(deadline(T(2026, 6, 1, 16), 2), T(2026, 6, 2, 10))

    def test_over_the_weekend(self):
        self.assertEqual(deadline(T(2026, 6, 5, 16, 30), 1), T(2026, 6, 8, 9, 30))
        self.assertEqual(deadline(T(2026, 6, 6, 12), 3), T(2026, 6, 8, 12))

    def test_before_and_after_work(self):
        self.assertEqual(deadline(T(2026, 6, 1, 7), 0.5), T(2026, 6, 1, 9, 30))
        self.assertEqual(deadline(T(2026, 6, 1, 20), 1), T(2026, 6, 2, 10))
        self.assertEqual(deadline(T(2026, 6, 5, 17), 1), T(2026, 6, 8, 10))

    def test_end_of_a_day(self):
        self.assertEqual(deadline(T(2026, 6, 1, 9), 8), T(2026, 6, 1, 17))
        self.assertEqual(deadline(T(2026, 6, 1, 13), 12), T(2026, 6, 2, 17))

    def test_no_hours(self):
        self.assertEqual(deadline(T(2026, 6, 6, 12), 0), T(2026, 6, 8, 9))
        self.assertEqual(deadline(T(2026, 6, 1, 11, 5), 0), T(2026, 6, 1, 11, 5))

    def test_many_hours(self):
        self.assertEqual(deadline(T(2026, 6, 1, 9), 80), T(2026, 6, 12, 17))

    def test_other_hours(self):
        # The file says other hours, so a new process reads them in any way.
        with tempfile.TemporaryDirectory() as t:
            desk = pathlib.Path(t) / "desk"
            shutil.copytree("desk", desk, ignore=shutil.ignore_patterns("__pycache__"))
            (desk / "hours.py").write_text("OPENS = 8\nCLOSES = 12\nWORKDAYS = (0, 1)\n")
            code = "from datetime import datetime as T; from desk.deadline import deadline; print(deadline(T(2026, 6, 2, 11), 2))"
            out = subprocess.run([sys.executable, "-B", "-c", code], cwd=t, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout, "2026-06-08 09:00:00\n", out.stderr)
