Support promises a first reply within some hours of work. `desk/deadline.py` adds the hours to the time at which the ticket came in and ignores that nobody works at night.

Make `deadline(created, hours)` count only the hours of work in `desk/hours.py`: Monday to Friday from 9:00 to 17:00. A ticket from outside these hours starts to count when work starts next. A deadline that falls on the end of a day is 17:00 of that day and not 9:00 of the next one. `hours` can be a fraction such as 0.5. With 0 hours the deadline is the moment at which the ticket starts to count.

Read the hours from `desk/hours.py`, since they may change.
