import time


class Cache:
    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self.entries = {}  # the one used longest ago first

    def _drop_old(self):
        now = self.clock()
        self.entries = {k: e for k, e in self.entries.items() if now - e[1] < self.ttl}

    def set(self, key, value):
        self._drop_old()
        self.entries.pop(key, None)
        if len(self.entries) >= self.size:
            del self.entries[next(iter(self.entries))]
        self.entries[key] = (value, self.clock())

    def get(self, key, default=None):
        self._drop_old()
        if key not in self.entries:
            return default
        self.entries[key] = self.entries.pop(key)
        return self.entries[key][0]

    def get_or(self, key, make):
        missing = object()
        value = self.get(key, missing)
        if value is missing:
            value = make()
            self.set(key, value)
        return value

    def __len__(self):
        self._drop_old()
        return len(self.entries)
