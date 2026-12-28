import unittest

from form.editor import Editor


class Hidden(unittest.TestCase):
    def setUp(self):
        self.e = Editor()

    def test_all_the_way(self):
        e = self.e
        e.set("a", 1)
        e.set("a", 2)
        e.set("b", 3)
        self.assertEqual([e.undo() for _ in range(4)], [True, True, True, False])
        self.assertEqual(e.values, {})
        self.assertEqual([e.redo() for _ in range(4)], [True, True, True, False])
        self.assertEqual(e.values, {"a": 2, "b": 3})

    def test_new_change_drops_redo(self):
        e = self.e
        e.set("a", 1)
        e.undo()
        e.set("a", 5)
        self.assertFalse(e.redo())
        self.assertEqual(e.values, {"a": 5})

    def test_no_change(self):
        e = self.e
        e.set("a", 1)
        e.set("b", 1)
        e.undo()
        e.set("a", 1)
        e.clear("zzz")
        self.assertTrue(e.redo())
        self.assertEqual(e.values, {"a": 1, "b": 1})
        e.set("n", None)
        self.assertEqual(e.values["n"], None)
        self.assertTrue(e.undo())
        self.assertNotIn("n", e.values)

    def test_clear(self):
        e = self.e
        e.set("a", 1)
        e.clear("a")
        self.assertEqual(e.values, {})
        e.undo()
        self.assertEqual(e.values, {"a": 1})
        e.redo()
        self.assertEqual(e.values, {})

    def test_group(self):
        e = self.e
        e.set("a", 0)
        with e.group():
            e.set("a", 1)
            with e.group():
                e.set("a", 2)
                e.set("b", 3)
            e.clear("b")
            e.set("c", 4)
        with e.group():
            pass
        self.assertEqual(e.values, {"a": 2, "c": 4})
        self.assertTrue(e.undo())
        self.assertEqual(e.values, {"a": 0})
        self.assertTrue(e.redo())
        self.assertEqual(e.values, {"a": 2, "c": 4})

    def test_group_that_fails(self):
        e = self.e
        e.set("a", 0)
        with self.assertRaises(KeyError):
            with e.group():
                e.set("a", 1)
                e.set("b", 1)
                raise KeyError("x")
        self.assertEqual(e.values, {"a": 0})
        self.assertTrue(e.undo())
        self.assertEqual(e.values, {})
        self.assertFalse(e.undo())
