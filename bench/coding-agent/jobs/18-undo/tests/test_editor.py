import unittest

from form.editor import Editor


class Edit(unittest.TestCase):
    def test_undo(self):
        e = Editor()
        e.set("name", "Ann")
        e.set("name", "Bob")
        e.undo()
        self.assertEqual(e.values, {"name": "Ann"})
