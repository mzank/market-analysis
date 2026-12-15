"""
Command-line interface for the market_analysis project.

This module provides a CLI entry point that allows users to fetch
asset data and compute summary statistics over a specified date range.
"""

import argparse
from datetime import datetime

import pandas as pd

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

    for asset in assets.values():
        asset.print_asset_stats(args.start, args.end, frequency="ME")
        asset.plot_asset_stats(
            start_date=args.start,
            end_date=args.end,
            log_price=True,
            sharpe_window=126,
            risk_free_rate=0.02,
            save_path=f"Stats_{asset.label}.pdf",
        )


def _print_table(data: pd.DataFrame, title: str) -> None:
    print(title)
    print(
        f"{'Date':<12}{'Rate %':>8}{'Balance':>15}"
        f"{'Interest':>15}{'Tax':>12}{'Withdrawn':>15}"
    )
    for date, row in data.iterrows():
        print(
            f"{date:%d.%m.%Y}  "
            f"{row['rate']:>8.2f}"
            f"{row['balance']:>15,.2f}"
            f"{row['cumulative_interest']:>15,.2f}"
            f"{row['cumulative_tax']:>12,.2f}"
            f"{row['cumulative_withdrawals']:>15,.2f}"
        )


def print_period_summary(data: pd.DataFrame) -> None:
    """Print the start, end, and 1 January / 1 July state for the period."""
    if data.empty:
        print("No data in the period.")
        return

    index = pd.DatetimeIndex(data.index)
    mask = index.month.isin([1, 7]) & (index.day == 1)
    selected = [index[0], *index[mask], index[-1]]
    # Keep chronological order and avoid duplicates when the start or end date
    # itself falls on 1 January or 1 July.
    state = data.loc[list(dict.fromkeys(selected))]

    _print_table(state, "State at start/end and on 1 January / 1 July")


def print_month_starts(data: pd.DataFrame) -> None:
    """Print the state on the first day of every month in the period."""
    if data.empty:
        print("No data in the period.")
        return

    index = pd.DatetimeIndex(data.index)
    month_starts = data[index.day == 1]
    if month_starts.empty:
        print("No first days of a month in the period.")
        return

    _print_table(month_starts, "State on the first day of each month")
