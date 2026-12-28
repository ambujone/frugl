`calc/parse.py` works out formulas such as `2 + 3 * 4`. Add to it:

- `^` for powers, which binds stronger than `*` and goes from right to left: `2^3^2` is 512.
- A minus sign in front of a value, which binds weaker than `^` and stronger than `*`: `-2^2` is -4 and `2*-3` is -6. `2^-1` is 0.5. `--2` is 2.
- Names: `evaluate(text, names)` takes an optional dict, so `evaluate("rate * 100", {"rate": 0.19})` works. An unknown name raises `ValueError` with the name in it.
- The functions `min` and `max` with one or more arguments: `max(1, 2+3)`.

Any text that is not a full formula, such as `2 +`, `2 3`, `(1` or an empty one, raises `ValueError`. Do not use `eval` or `exec`.
