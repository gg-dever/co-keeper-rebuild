import hashlib

import pandas as pd

from cokeeper.schema import LABEL
from cokeeper.synth import ACCOUNTS, DEFAULT_PATH, Config, LedgerGenerator


def test_committed_ledger_is_exactly_what_the_generator_writes(tmp_path):
    out = tmp_path / "ledger.csv"
    LedgerGenerator().generate().to_csv(
        out, index=False, date_format="%Y-%m-%d", lineterminator="\n"
    )
    digest = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (out, DEFAULT_PATH)]
    assert digest[0] == digest[1]


def test_seed_changes_the_data():
    a, b = (LedgerGenerator(Config(seed=s, last_year=2021)).generate() for s in (1, 2))
    assert not a.equals(b)


def test_shape_and_imbalance(ledger):
    assert 5000 <= len(ledger) <= 8000
    assert 28 <= ledger[LABEL].nunique() <= 40
    counts = ledger[LABEL].value_counts()
    assert counts.iloc[0] > 10 * counts.iloc[-1]
    assert (ledger["amount"] != 0).all()
    assert ((ledger["vendor_name"] != "") | (ledger["memo"] != "")).all()


def test_accounts_open_and_close_on_schedule(ledger):
    years = ledger["date"].dt.year
    for account in ACCOUNTS:
        seen = years[ledger[LABEL] == account.label]
        assert seen.min() >= account.start and seen.max() <= account.end


def test_sibling_codes_exist():
    codes = {a.code for a in ACCOUNTS}
    assert all(set(a.siblings) <= codes - {a.code} for a in ACCOUNTS)
    assert pd.Series([a.name for a in ACCOUNTS]).is_unique
