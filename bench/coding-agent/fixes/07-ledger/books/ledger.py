from .errors import Overdrawn, Unbalanced, UnknownAccount


class Ledger:
    def __init__(self):
        self._balances = {}
        self._limits = {}
        self._history = {}

    def open(self, account, limit=None):
        self._balances[account] = 0
        self._limits[account] = limit
        self._history[account] = []

    def balance(self, account):
        if account not in self._balances:
            raise UnknownAccount(account)
        return self._balances[account]

    def history(self, account):
        self.balance(account)
        return list(self._history[account])

    def post(self, text, pairs):
        pairs = list(pairs)
        if not pairs or sum(amount for _, amount in pairs):
            raise Unbalanced(text)
        after = {}
        for account, amount in pairs:
            after[account] = after.get(account, self.balance(account)) + amount
        for account, balance in after.items():
            limit = self._limits[account]
            if limit is not None and balance < -limit:
                raise Overdrawn(account)
        self._balances.update(after)
        for account, amount in pairs:
            self._history[account].append((text, amount))
