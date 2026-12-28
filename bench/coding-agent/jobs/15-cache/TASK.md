`store/cache.py` keeps the last results of slow reports. Users see two faults: a report that they open all the time is thrown out, and old reports come back.

- When the cache is full, `set` throws out the entry that was read or written longest ago. Today it throws out the oldest one written. Writing a key that is already there throws out nothing.
- An entry is gone `ttl` seconds after it was last written, exactly at that second too. Reading does not make it live longer.
- Entries that are gone are thrown out before any that are not, and `len(cache)` does not count them.
- Add `get_or(key, make)`: the entry of `key`, or the result of `make()`, which it stores. A stored `None` is an entry like any other. If `make` raises, nothing is stored.

The clock is given as `clock`, so that tests can turn it.
