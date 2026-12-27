"""python3 examples/calendar/test_score.py"""
import unittest

from score import Nearest, fill, right, tree

A = '(Yield (F (& (a (?= "work (x)")) (& (b (Noon)) (c 3L)))))'


class Score(unittest.TestCase):
    def test_same_program(self):
        for same in (A, f"```lisp\n{A}\n```", f"Program: {A}", f"Here it is:\n```\n{A}\n```", f"<think>so</think>\n{A}\n", A.replace("(F (", "( F\n  ("), '(Yield (F (& (& (c 3L) (a (?= "work (x)"))) (b (Noon)))))'):
            self.assertTrue(right(same, A), same)

    def test_other_program(self):
        for other in ("", "(", A[:-1], A + ")", A + " " + A, "The program is " + A, A.replace("3L", "4L"), A.replace("work", "Work"),
                      A.replace(" (c 3L)", ""), A.replace("(b (Noon))", "(b (Noon)) (b (Noon))"), A.replace("Noon", '"')):
            self.assertFalse(right(other, A), other)

    def test_order_counts_outside_of_conditions(self):
        self.assertFalse(right("(f b a)", "(f a b)"))
        self.assertEqual(tree('(f "a b" (g))'), ("f", '"a b"', ("g",)))

    def test_nearest_and_fill(self):
        known = [{"input": "Set lunch with Ann on Friday at 3", "right": '(Yield (New "Ann" (Friday) 3L))'}, {"input": "Is it cold in Oslo", "right": "(Cold)"}]
        near = Nearest(known)("Set lunch with Bob on Monday at 5")[0]
        self.assertEqual(near, known[0])
        self.assertEqual(fill(near, "Set lunch with Bob on Monday at 5"), '(Yield (New "Bob" (Monday) 5L))')


if __name__ == "__main__":
    unittest.main()
