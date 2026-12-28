class LedgerError(Exception):
    pass


class UnknownAccount(LedgerError):
    pass
