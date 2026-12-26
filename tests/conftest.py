import pytest

from cokeeper.schema import DATE
from cokeeper.synth import DEFAULT_PATH, load_ledger


@pytest.fixture(scope="session")
def ledger():
    return load_ledger(DEFAULT_PATH)


@pytest.fixture(scope="session")
def small(ledger):
    """Two years of rows: enough to train every model quickly."""
    return ledger[ledger[DATE].dt.year <= 2022]


@pytest.fixture(scope="session")
def halves(small):
    years = small[DATE].dt.year
    return small[years == 2021], small[years == 2022].head(300)
