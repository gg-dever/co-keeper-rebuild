"""Rule-based merchant-name normalization.

Stateless on purpose: there is nothing to fit, so nothing can leak from test data. Matching of
near-identical names is learned separately (see `vendors.py`), from training rows only.
"""

from __future__ import annotations

import re
import unicodedata

_PREFIX = re.compile(
    r"^(?:POS (?:DEBIT|CREDIT|PURCHASE)|ACH (?:DEBIT|CREDIT)|CHECKCARD(?: \d{4})?|DEBIT CARD"
    r"|RECURRING|REFUND|SQ ?\*|TST ?\*|PP ?\*|PAYPAL ?\*)[ -]*"
)
_PHONE = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
_DATE = re.compile(r"\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\b")
_WEB = re.compile(r"\bWWW\.|\.(?:COM|NET|ORG|IO|APP|CO)\b")
_NUMBERED = re.compile(r"#\s*\w+|\b\w*\d{3,}\w*\b")
_LEGAL = re.compile(r"\b(?:LLC|INC|LTD|CORP|CO|PLC|INCORPORATED|LIMITED|CORPORATION)\b\.?")
_STATES = frozenset(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
    "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()
)


def normalize_text(text: str | None) -> str:
    """Upper-case noise out of a bank string and return a lower-case name ('' if nothing left)."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().upper().strip()
    previous = None
    while s != previous:  # prefixes can be stacked, e.g. "POS DEBIT SQ *"
        previous, s = s, _PREFIX.sub("", s)
    for pattern in (_PHONE, _DATE, _WEB, _NUMBERED, _LEGAL):
        s = pattern.sub(" ", s)
    tokens = re.sub(r"[^A-Z0-9 ]", " ", s).split()
    if len(tokens) > 2 and tokens[-1] in _STATES:
        tokens.pop()
    return " ".join(tokens).lower()


def merchant_key(vendor_name: str | None, memo: str | None) -> str:
    """Best available merchant identity: the payee field if filled in, else the bank memo."""
    return normalize_text(vendor_name) or normalize_text(memo)
