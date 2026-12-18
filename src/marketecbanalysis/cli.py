"""
Command-line interface for the marketecbanalysis project.

This module provides a CLI entry point that allows users to fetch
asset data and compute summary statistics over a specified date range.
It also supports printing the installed package version with ``--version``.
"""

import argparse
from datetime import datetime

from . import __version__
from .datafetcher import DataFetcher


def main() -> None:
    """
    Execute the command-line interface.

    Parses user-provided tickers and date range arguments, loads
    historical data, and prints summary statistics for each asset.

    Returns
    -------
    None
    """

    parser = argparse.ArgumentParser(description="Market Analysis Tool")

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print the package version and exit",
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
        help="List of tickers (e.g. ^ATX ^GSPC BTC-USD GC=F)",
    )

    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")

    parser.add_argument(
        "--end",
        default=datetime.now().strftime("%Y-%m-%d"),
        help="End date (YYYY-MM-DD)",
    )

    args = parser.parse_args()

    ticker_config = {ticker: {"label": ticker} for ticker in args.tickers}

    fetcher = DataFetcher(ticker_config)
    assets = fetcher.load_assets()

    frequency = "D"
    for asset in assets.values():
        asset.print_asset_stats(args.start, args.end, frequency=frequency)
        asset.plot_asset_stats(
            start_date=args.start,
            end_date=args.end,
            frequency=frequency,
            log_price=True,
            sharpe_window=126,
            risk_free_rate=0.02,
            save_path=f"Stats_{asset.label}.pdf",
        )
