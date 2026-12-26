"""Train/test splits. Each yields (name, train, test) and never drops a test row."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .schema import DATE

Split = tuple[str, pd.DataFrame, pd.DataFrame]


def by_year(df: pd.DataFrame) -> Iterator[Split]:
    """Train on every earlier year, test on the next one."""
    years = df[DATE].dt.year
    for year in sorted(years.unique())[1:]:
        yield str(year), df[years < year], df[years == year]


def by_random(df: pd.DataFrame, seeds: int = 5, test_size: float = 0.2) -> Iterator[Split]:
    for seed in range(seeds):
        train, test = train_test_split(df, test_size=test_size, random_state=seed)
        yield f"seed {seed}", train, test


def by_vendor(
    df: pd.DataFrame, groups: pd.Series, seeds: int = 5, test_size: float = 0.2
) -> Iterator[Split]:
    """No vendor appears on both sides."""
    for seed in range(seeds):
        splitter = GroupShuffleSplit(1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(np.zeros(len(df)), groups=groups))
        yield f"seed {seed}", df.iloc[train], df.iloc[test]
