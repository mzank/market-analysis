"""
Concurrent asset loading and ECB rate download utilities.

This module defines the DataFetcher class, which creates Asset
instances and downloads their data in parallel using threads.
It also provides helpers for downloading ECB reference rate data.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO

import pandas as pd
import requests

from .asset import Asset
from .cachemanager import CacheManager
from .config import (
    CACHE_MAX_AGE,
    DEPOSIT_RATE_URL,
    ECB_CACHE_NAME,
    MAX_WORKERS,
    REQUEST_TIMEOUT,
)


class DataFetcher:
    """
    Load and manage multiple Asset objects concurrently.

    DataFetcher initializes Asset instances from a ticker
    configuration mapping and retrieves their historical
    data using a ThreadPoolExecutor.
    """

    def __init__(
        self, ticker_config: dict[str, dict[str, str]], max_workers: int = MAX_WORKERS
    ) -> None:
        """
        Initialize the DataFetcher.

        Parameters
        ----------
        ticker_config : dict[str, dict[str, str]]
            Mapping of ticker symbols to configuration dictionaries.
            Each configuration must include a "label" key
            (e.g., {"^ATX": {"label": "ATX"}}).
        max_workers : int, optional
            Maximum number of threads used for concurrent downloads.
        """

        self.ticker_config = ticker_config
        self.max_workers = max_workers
        self.cache_manager = CacheManager()

    def load_assets(self) -> dict[str, Asset]:
        """
        Create Asset instances and fetch their data concurrently.

        Assets are created in the order defined by ``ticker_config``.
        Only assets whose data was successfully fetched are included
        in the result.

        Returns
        -------
        dict[str, Asset]
            Mapping of ticker symbols to Asset instances with
            successfully loaded data.
        """

        # Create assets in ticker_config order
        assets = [
            Asset(ticker, cfg["label"], self.cache_manager)
            for ticker, cfg in self.ticker_config.items()
        ]

        assets_by_ticker = {asset.ticker: asset for asset in assets}

        # Fetch concurrently
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {asset.ticker: executor.submit(asset.fetch) for asset in assets}

        # Assemble results in ticker_config order
        results: dict[str, Asset] = {}
        for ticker in self.ticker_config:
            future = futures.get(ticker)
            if future is None:
                continue
            df = future.result()
            if df is not None:
                results[ticker] = assets_by_ticker[ticker]

        return results

    def load_deposit_rate_data(self, url: str = DEPOSIT_RATE_URL) -> pd.DataFrame:
        """Load the ECB deposit facility rate series using this fetcher's cache.

        Parameters
        ----------
        url : str, default DEPOSIT_RATE_URL
            ECB Data Portal series URL.

        Returns
        -------
        pd.DataFrame
            CSV data with ``TIME_PERIOD`` parsed as datetime.
        """

        return fetch_deposit_rate_data(url=url, cache_manager=self.cache_manager)


def _ecb_cache_key(url: str) -> str:
    """Return a stable cache key for an ECB deposit rate series URL."""
    url_hash = sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{ECB_CACHE_NAME}_{url_hash}"


def fetch_deposit_rate_data(
    url: str = DEPOSIT_RATE_URL,
    cache_manager: CacheManager | None = None,
) -> pd.DataFrame:
    """Load the ECB deposit facility rate series, using a local cache.

    Parameters
    ----------
    url : str, default DEPOSIT_RATE_URL
        ECB Data Portal series URL.
    cache_manager : CacheManager | None, optional
        Cache manager used to store and reuse the downloaded series.
        When omitted, a default cache manager is created.

    Returns
    -------
    pd.DataFrame
        CSV data with ``TIME_PERIOD`` parsed as datetime.
    """
    if cache_manager is None:
        cache_manager = CacheManager()

    cache_key = _ecb_cache_key(url)
    cached = cache_manager.load(cache_key)
    if cached is not None and cache_manager.is_file_fresh(
        cache_key, max_age_days=CACHE_MAX_AGE
    ):
        return cached

    response = requests.get(
        url,
        params={"format": "csvdata"},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text))
    data["TIME_PERIOD"] = pd.to_datetime(data["TIME_PERIOD"])
    cache_manager.save(data, cache_key)

    return data
