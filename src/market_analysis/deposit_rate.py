"""
ECB deposit facility rate series download and caching.

This module defines DepositRateSeries, which encapsulates downloading,
caching, and access to the ECB deposit facility rate series.
"""

from hashlib import sha256
from io import StringIO

import pandas as pd
import requests

from .cachemanager import CacheManager
from .config import CACHE_MAX_AGE, DEPOSIT_RATE_URL, ECB_CACHE_NAME, REQUEST_TIMEOUT


def _ecb_cache_key(url: str) -> str:
    """Return a stable cache key for an ECB deposit rate series URL."""
    url_hash = sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{ECB_CACHE_NAME}_{url_hash}"


class DepositRateSeries:
    """Represent the ECB deposit facility rate series with local caching."""

    def __init__(
        self,
        url: str = DEPOSIT_RATE_URL,
        label: str = "ECB deposit facility rate",
        cache_manager: CacheManager | None = None,
    ) -> None:
        """Initialize a DepositRateSeries instance.

        Parameters
        ----------
        url : str, default DEPOSIT_RATE_URL
            ECB Data Portal series URL.
        label : str, default "ECB deposit facility rate"
            Human-readable name for the series.
        cache_manager : CacheManager | None, optional
            Instance responsible for loading and saving cached data.
        """

        self.url = url
        self.label = label
        self.cache_manager = cache_manager
        self.df: pd.DataFrame | None = None

    def fetch(self) -> pd.DataFrame | None:
        """Fetch the ECB deposit facility rate series.

        The method first attempts to load cached data. If no valid or
        fresh cache is available, data is downloaded from the ECB Data
        Portal.

        Returns
        -------
        pandas.DataFrame | None
            DataFrame containing the ECB CSV data with ``TIME_PERIOD``
            parsed as datetime. Returns None if no data is available.
        """

        if self.cache_manager is None:
            raise TypeError(
                "No cache manager available. Pass cache_manager to fetch()."
            )

        cache_key = _ecb_cache_key(self.url)
        cached = self.cache_manager.load(cache_key)
        if cached is not None and self.cache_manager.is_file_fresh(
            cache_key, max_age_days=CACHE_MAX_AGE
        ):
            self.df = cached
            return self.df

        print(f"Downloading data for {self.label}")
        try:
            response = requests.get(
                self.url,
                params={"format": "csvdata"},
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Failed to download data for {self.label}: {exc}")
            return None

        try:
            data = pd.read_csv(StringIO(response.text))
        except Exception as exc:
            print(f"No usable data for {self.label}: {exc}")
            return None

        if data.empty or "TIME_PERIOD" not in data.columns:
            print(f"No usable data for {self.label}")
            return None

        data["TIME_PERIOD"] = pd.to_datetime(data["TIME_PERIOD"], errors="coerce")
        data = data.dropna(subset=["TIME_PERIOD"])
        if data.empty:
            print(f"No usable data for {self.label}")
            return None

        self.df = data
        self.cache_manager.save(data, cache_key)
        return self.df
