"""
Unit tests for the CacheManager class.

This module contains pytest-based tests for the CacheManager,
verifying correct behavior for cache path construction, freshness
validation, schema version enforcement, and file I/O handling.

The tests cover:

- Proper generation of cache file paths.
- Freshness evaluation for recent, outdated, and empty datasets.
- Saving and loading of cached data with valid schema metadata.
- Rejection of cached data with mismatched schema versions.
- Graceful handling of missing or corrupted cache files.

Temporary directories are used to ensure filesystem isolation and to
avoid side effects between test runs.
"""

import os
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from marketecbanalysis.cachemanager import CacheManager


@pytest.fixture
def cache_manager(tmp_path: Path) -> CacheManager:
    """Provide CacheManager with isolated temporary directory."""
    return CacheManager(cache_dir=str(tmp_path), schema_version="test_schema")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a simple DataFrame with recent business-day index."""
    today = pd.Timestamp.now().normalize()
    index = pd.bdate_range(start=today - pd.tseries.offsets.BDay(4), periods=5)
    df = pd.DataFrame({"Close": range(5)}, index=index)
    return df


def test_get_cache_path(cache_manager: CacheManager) -> None:
    ticker = "TEST"
    path = cache_manager.get_cache_path(ticker)

    assert str(path).endswith(os.path.join(cache_manager.cache_dir, "TEST.parquet"))


def test_is_fresh_with_recent_data(
    cache_manager: CacheManager, sample_df: pd.DataFrame
) -> None:
    assert cache_manager.is_price_data_fresh(sample_df) is True


def test_is_fresh_with_old_data(cache_manager: CacheManager) -> None:
    old_date = pd.Timestamp.now().normalize() - timedelta(days=365)
    index = pd.bdate_range(start=old_date - pd.tseries.offsets.BDay(4), periods=5)
    df = pd.DataFrame({"Close": range(5)}, index=index)

    assert cache_manager.is_price_data_fresh(df) is False


def test_is_fresh_empty_dataframe(cache_manager: CacheManager) -> None:
    df = pd.DataFrame()
    assert cache_manager.is_price_data_fresh(df) is False


def test_save_and_load_valid_schema(
    cache_manager: CacheManager, sample_df: pd.DataFrame
) -> None:
    ticker = "VALID"

    cache_manager.save(sample_df, ticker)
    loaded = cache_manager.load(ticker)

    assert loaded is not None
    assert loaded.equals(sample_df)
    assert loaded.attrs.get("schema_version") == "test_schema"


def test_load_returns_none_for_wrong_schema(
    cache_manager: CacheManager, sample_df: pd.DataFrame
) -> None:
    ticker = "WRONG_SCHEMA"

    # Save with different schema version
    df = sample_df.copy()
    df.attrs["schema_version"] = "other_schema"
    path = cache_manager.get_cache_path(ticker)
    df.to_parquet(path)

    loaded = cache_manager.load(ticker)

    assert loaded is None


def test_load_returns_none_if_file_missing(cache_manager: CacheManager) -> None:
    assert cache_manager.load("DOES_NOT_EXIST") is None


def test_load_handles_corrupted_file(cache_manager: CacheManager) -> None:
    ticker = "CORRUPTED"
    path = cache_manager.get_cache_path(ticker)

    # Create invalid parquet file
    with open(path, "w") as f:
        f.write("not a parquet file")

    loaded = cache_manager.load(ticker)

    assert loaded is None


def test_is_file_fresh_missing_file(cache_manager: CacheManager) -> None:
    assert cache_manager.is_cache_file_fresh("DOES_NOT_EXIST", max_age_days=1) is False


def test_is_file_fresh_with_recent_file(
    cache_manager: CacheManager, sample_df: pd.DataFrame
) -> None:
    cache_manager.save(sample_df, "ECB_RATES")

    assert cache_manager.is_cache_file_fresh("ECB_RATES", max_age_days=1) is True


def test_is_file_fresh_with_stale_file(
    cache_manager: CacheManager, sample_df: pd.DataFrame
) -> None:
    cache_manager.save(sample_df, "ECB_RATES_STALE")
    path = cache_manager.get_cache_path("ECB_RATES_STALE")
    old_time = (pd.Timestamp.now() - pd.Timedelta(days=2)).timestamp()
    os.utime(path, (old_time, old_time))

    assert cache_manager.is_cache_file_fresh("ECB_RATES_STALE", max_age_days=1) is False


def test_save_and_load_non_ticker_cache_key(cache_manager: CacheManager) -> None:
    df = pd.DataFrame(
        {
            "TIME_PERIOD": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "OBS_VALUE": [4.0, 3.75],
        }
    )

    cache_manager.save(df, "ecb_deposit_facility_rate")
    loaded = cache_manager.load("ecb_deposit_facility_rate")

    assert loaded is not None
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), df)
    assert loaded.attrs.get("schema_version") == "test_schema"
