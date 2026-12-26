"""STUB. The interface a QuickBooks or Xero connector would have to satisfy.

Nothing here talks to a network. Every method raises, so no caller can mistake it for a working
integration or believe that books were updated.
"""

from __future__ import annotations

from datetime import date
from typing import NoReturn, Protocol

import pandas as pd


class LedgerSource(Protocol):
    def fetch_transactions(self, start: date, end: date) -> pd.DataFrame:
        """Return rows with the columns in `cokeeper.schema.FEATURE_COLUMNS`, plus a date."""
        ...

    def write_account(self, transaction_id: str, account: str) -> None:
        """Set a transaction's account. Must raise unless the platform confirmed the change."""
        ...


class _NotImplementedSource:
    platform = "This platform"

    def _refuse(self) -> NoReturn:
        raise NotImplementedError(
            f"{self.platform} is not implemented in this rebuild; see docs/integrations.md"
        )

    def fetch_transactions(self, start: date, end: date) -> pd.DataFrame:
        self._refuse()

    def write_account(self, transaction_id: str, account: str) -> None:
        self._refuse()


class QuickBooksSource(_NotImplementedSource):
    platform = "QuickBooks Online"


class XeroSource(_NotImplementedSource):
    platform = "Xero"
