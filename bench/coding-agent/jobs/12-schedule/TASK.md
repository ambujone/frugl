`billing/schedule.py` lists the days on which a subscription is billed. For a contract that starts on 31 January it crashes in February.

- Bill on the last day of a month that is too short, and on the day of the start again in the months after it: 31 January, 28 February, 31 March.
- Add `every="quarter"` and `every="year"` next to `every="month"`. Any other word raises `ValueError`.
- Add the optional argument `until`, the last date on which a bill may fall. `count` becomes optional too. If both are given, stop at whichever comes first. If neither is given, raise `ValueError`.
