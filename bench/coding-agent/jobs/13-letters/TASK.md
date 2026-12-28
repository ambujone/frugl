`letters/fill.py` fills the fields of our letters: `Dear {{name}}`. It has to do more:

- Spaces inside the braces do not matter: `{{ name }}`.
- `{{name|upper}}` and `{{name|lower}}` change the text, and `{{name|or "customer"}}` takes the text in quotes if the field is missing or empty. They can follow each other and run from left to right: `{{name|or "customer"|upper}}`.
- Text that comes from a field is not filled again, also if it has braces in it.
- `\{{` is the text `{{`.
- If fields without an `or` are missing, raise `MissingFields` (a `KeyError`) once, with all their names in the order of the letter and without repeats in its attribute `names`.
- An unknown word after `|` raises `ValueError` with that word in the message.
