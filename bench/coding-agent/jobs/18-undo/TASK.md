The form editor in `form/editor.py` can undo one change. Make it a real history:

- `undo()` and `redo()` go through all changes, one at a time. Each returns `True` if it did something and `False` if there was nothing to do.
- A new change after an undo drops what could be redone.
- Setting a field to the value that it already has is no change. A field that was never set has no value, and an undo takes it out of `values` again.
- `clear(name)` removes a field and can be undone. Removing a field that is not there is no change.
- Changes inside `with editor.group():` are undone and redone together. Groups can be inside each other, and only the outer one counts. A group without a change leaves no trace. If the block raises, all its changes are taken back, nothing is added to the history and the error goes on.
