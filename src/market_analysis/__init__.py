"""
market_analysis

A Python toolkit for downloading, caching, and analyzing financial market data.

The package provides a simple interface to retrieve historical asset prices,
compute performance metrics (e.g. return, volatility, drawdown), and generate
visualizations for financial analysis.

Public API:
    - DataFetcher: Load and manage multiple financial assets
    - Asset: Analyze and visualize individual asset performance
    - DepositRateSeries: Load and cache ECB deposit facility rate data
    - fetch_deposit_rate_data: Download ECB deposit facility rate data
    - calculate_daily_interest: Compound daily interest with ECB rates
    - print_period_summary: Print period summary for interest calculations
    - print_month_starts: Print month-start states for interest calculations
"""

from importlib.metadata import PackageNotFoundError, version

from .asset import Asset, calculate_daily_interest
from .cachemanager import CacheManager
from .cli import print_month_starts, print_period_summary
from .datafetcher import DataFetcher, fetch_deposit_rate_data
from .deposit_rate import DepositRateSeries

__all__ = [
    "DataFetcher",
    "Asset",
    "CacheManager",
    "DepositRateSeries",
    "fetch_deposit_rate_data",
    "calculate_daily_interest",
    "print_period_summary",
    "print_month_starts",
    "__version__",
]

try:
    # The version is defined once, in pyproject.toml.
    __version__ = version("market-analysis")
except PackageNotFoundError:  # running from an uninstalled source checkout
    __version__ = "0.0.0"
