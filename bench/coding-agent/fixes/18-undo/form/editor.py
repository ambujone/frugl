from contextlib import contextmanager

GONE = object()


class Editor:
    def __init__(self):
        self.values = {}
        self._done, self._undone = [], []  # lists of groups of (name, old, new)
        self._open = None

    def set(self, name, value):
        self._change(name, value)

    def clear(self, name):
        self._change(name, GONE)

    def _put(self, name, value):
        if value is GONE:
            self.values.pop(name, None)
        else:
            self.values[name] = value

    def _change(self, name, new):
        old = self.values.get(name, GONE)
        if old is new or (GONE not in (old, new) and old == new):
            return
        self._put(name, new)
        if self._open is not None:
            self._open.append((name, old, new))
        else:
            self._add([(name, old, new)])

    def _add(self, group):
        self._done.append(group)
        self._undone.clear()

    def _back(self, group):
        for name, old, _ in reversed(group):
            self._put(name, old)

    def undo(self):
        if not self._done:
            return False
        self._undone.append(self._done.pop())
        self._back(self._undone[-1])
        return True

    def redo(self):
        if not self._undone:
            return False
        self._done.append(self._undone.pop())
        for name, _, new in self._done[-1]:
            self._put(name, new)
        return True

    @contextmanager
    def group(self):
        if self._open is not None:
            yield
            return
        self._open = []
        try:
            yield
        except BaseException:
            self._back(self._open)
            self._open = None
            raise
        group, self._open = self._open, None
        if group:
            self._add(group)
