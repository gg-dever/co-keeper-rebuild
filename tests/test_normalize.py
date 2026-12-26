import pytest

from cokeeper.normalize import merchant_key, normalize_text


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("SQ *TARNOVA CAFE", "tarnova cafe"),
        ("POS DEBIT SQ *TARNOVA CAFE #1234", "tarnova cafe"),
        ("CHECKCARD 0412 PELLWICK FUEL EASTMERE WA", "pellwick fuel eastmere"),
        ("Pellwick Fuel, Inc.", "pellwick fuel"),
        ("PELLWICK.COM 800-555-0100", "pellwick"),
        ("REFUND ACH DEBIT PELLWICK 03/14/2024", "pellwick"),
        ("Café Tarnóva", "cafe tarnova"),
        ("Tarn & Co", "tarn"),
        ("#4821", ""),
        ("", ""),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize(raw, clean):
    assert normalize_text(raw) == clean


def test_normalize_is_idempotent(ledger):
    once = ledger["memo"].head(1000).map(normalize_text)
    assert (once.map(normalize_text) == once).mean() > 0.99


def test_key_prefers_payee_then_memo():
    assert merchant_key("Pellwick LLC", "SQ *OTHER") == "pellwick"
    assert merchant_key("", "SQ *OTHER") == "other"
