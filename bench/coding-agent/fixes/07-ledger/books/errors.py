class LedgerError(Exception):
    pass


class UnknownAccount(LedgerError):
    pass


class Unbalanced(LedgerError):
    pass


class Overdrawn(LedgerError):
    pass
