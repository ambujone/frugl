`python3 -m expenses FILE` prints the expenses of a CSV file by category. Add two options:

- `--json` prints one JSON object in place of the table: `{"total": 12.5, "categories": {"travel": 10.0, "food": 2.5}}` with the categories in the order of the table.
- `--month 2026-05` counts only the expenses of that month. A month that is not written like this ends the program with exit code 2 and a message on stderr that has the wrong text in it.

A file that does not exist ends the program with exit code 1 and one line on stderr with its name, not with a traceback. Without the new options the output stays as it is.
