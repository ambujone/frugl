import time


class Cache:
    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self.entries = {}

    def set(self, key, value):
        if len(self.entries) >= self.size:
            del self.entries[next(iter(self.entries))]
        self.entries[key] = (value, self.clock())

    def get(self, key, default=None):
        if key not in self.entries:
            return default
        return self.entries[key][0]

    def __len__(self):
        return len(self.entries)
