"""
Concurrent asset loading and ECB rate download utilities.

This module defines the DataFetcher class, which creates Asset
instances and downloads their data in parallel using threads.
It also provides helpers for loading ECB reference rate data.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .asset import Asset
from .cachemanager import CacheManager
from .config import DEPOSIT_RATE_URL, MAX_WORKERS
from .deposit_rate import DepositRateSeries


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

    def get_deposit_rate_series(self, url: str = DEPOSIT_RATE_URL) -> DepositRateSeries:
        """Create a deposit rate series using this fetcher's cache manager."""

        return DepositRateSeries(url=url, cache_manager=self.cache_manager)

    def load_deposit_rate_data(
        self, url: str = DEPOSIT_RATE_URL
    ) -> pd.DataFrame | None:
        """Load the ECB deposit facility rate series using this fetcher's cache.

        Parameters
        ----------
        url : str, default DEPOSIT_RATE_URL
            ECB Data Portal series URL.

        Returns
        -------
        pd.DataFrame | None
            CSV data with ``TIME_PERIOD`` parsed as datetime.
        """

        return self.get_deposit_rate_series(url=url).fetch()


def fetch_deposit_rate_data(
    url: str = DEPOSIT_RATE_URL,
    *,
    cache_manager: CacheManager,
) -> pd.DataFrame | None:
    """Load the ECB deposit facility rate series using an explicit cache manager.

    Parameters
    ----------
    url : str, default DEPOSIT_RATE_URL
        ECB Data Portal series URL.
    cache_manager : CacheManager
        Cache manager used to store and reuse the downloaded series.

    Returns
    -------
    pd.DataFrame | None
        CSV data with ``TIME_PERIOD`` parsed as datetime.
    """

    return DepositRateSeries(url=url, cache_manager=cache_manager).fetch()
