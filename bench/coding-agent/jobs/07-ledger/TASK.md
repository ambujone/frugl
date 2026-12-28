`books/ledger.py` keeps accounts in cents. A posting is a list of `(account, amount)` pairs. Today a wrong posting still changes some of the accounts.

Make `Ledger.post`:
- raise `Unbalanced` (in `books/errors.py`) if the amounts do not add up to 0 or the posting is empty,
- raise `UnknownAccount` if an account was never opened,
- raise `Overdrawn` if an account opened with `limit=N` would end below `-N` after the whole posting. An account may be in a posting more than once. An account without a limit can go as low as it likes.

After an error no balance and no history has changed. Check in the order above. `history(account)` returns the list of `(text, amount)` of an account in the order in which they were posted, with one entry for each pair.
