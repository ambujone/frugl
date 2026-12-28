We import statements of many banks. `bank/amount.py` reads only amounts such as `1234.56`. Make `parse_amount(text)` return whole cents (`int`) for all of these:

- `1,234.56` and `1.234,56`, also `1 234,56` and `1'234.56`
- `1234` and `1.234` and `1,234` (a single separator followed by three digits groups thousands) and `12,5` (one digit after it means tenths)
- a currency before or after the number: `€ 12.00`, `12,00 EUR`, `$5`
- negative ones: `-12.00`, `12.00-`, `(12.00)`, `- 12.00` and `€ -12.00`

Any other text raises `ValueError` with the text in the message. That is true for an empty text, `12.345,6.7`, `1,23,456.00`, `1.2345`, two signs and letters that are no currency. A currency is one of `€ $ £ EUR USD GBP CHF`.

`bank/statement.py` adds up a statement and has to work with all of them too. Its result is in cents.
