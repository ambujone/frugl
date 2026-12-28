from .errors import UnknownAccount


class Ledger:
    def __init__(self):
        self._balances = {}

    def open(self, account):
        self._balances[account] = 0

    def balance(self, account):
        if account not in self._balances:
            raise UnknownAccount(account)
        return self._balances[account]

    def post(self, text, pairs):
        for account, amount in pairs:
            if account not in self._balances:
                raise UnknownAccount(account)
            self._balances[account] += amount
