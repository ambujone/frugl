Our help desk exports its tickets as CSV. `tickets.load.load(text)` splits each line at the commas, which breaks when a customer writes a comma, a quote or a line break into the subject.

Make `load` read such files the way spreadsheets write them. Header names may have spaces around them and any case: `" Subject "` is the field `subject`. Skip rows that are empty. A row with too few or too many fields raises `ValueError` with the text `row N` in its message, where N counts the rows after the header from 1 and leaves out the empty ones.

`tickets/stats.py` uses `load` and must go on working.
