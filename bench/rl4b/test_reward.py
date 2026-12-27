"""python3 -m unittest bench/rl4b/test_reward.py"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from reward import score  # noqa: E402

TASK = {"numbers": [25, 7, 3, 4], "target": 58}


class Reward(unittest.TestCase):
    def test_right(self):
        for reply in ["(25 - 7) * 3 + 4", "4+3*(25-7)", " 3 * (25 - 7) + 4 "]:
            self.assertEqual(score(TASK, f"I try.\nAnswer: 1\nAnswer:{reply}\n"), 1.0, reply)

    def test_wrong(self):
        for reply in ["58", "25 + 7 * 3 + 4", "(25 - 7) * 3 + 4 + 0", "25 * 2 + 8", "(25 - 7) * 3 + 4 = 58", "1 / 0",
                      "9 ** 9 ** 9", "9" * 61, "(" * 60, "", "__import__('os')", "-(7 - 25) * 3 + 4", "25 // 7", "007"]:
            self.assertEqual(score(TASK, f"Answer: {reply}"), 0.0, reply)
        self.assertEqual(score(TASK, "(25 - 7) * 3 + 4"), 0.0)


if __name__ == "__main__":
    unittest.main()
