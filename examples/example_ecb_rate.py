"""
Example script: ECB deposit facility interest calculation.

This example demonstrates how to use the ``market-analysis`` package
to load ECB deposit facility rate data, compute accrued interest over
a configured period, and print interest summaries.

The script performs the following steps:

1. Configures the calculation parameters.
2. Downloads and caches ECB deposit facility rate data.
3. Prints the latest available ECB deposit rate.
4. Prints month-start balances and a period summary.

Output is printed to stdout.
"""

import pandas as pd

from market_analysis import (
    DataFetcher,
    calculate_daily_interest,
    print_month_starts,
    print_period_summary,
)


def print_latest_rate(data: pd.DataFrame) -> None:
    """Print the most recent rate and its date."""
    latest_rate = data["OBS_VALUE"].iloc[-1]
    latest_date = data["TIME_PERIOD"].iloc[-1]
    print(f"Latest ECB deposit rate: {latest_rate} %")
    print(f"Latest rate date: {latest_date}")


def main() -> None:
    """
    Run an ECB deposit facility interest calculation.

    The function loads ECB deposit rate data, computes daily accrued
    interest for the configured principal and period, and prints summary
    tables including tax and withdrawals.
    """
    principal = 67_500.0
    start_date = "2022-08-06"
    end_date = "2027-04-19"
    withdrawal_amount = 1250.0

    fetcher = DataFetcher({})
    series = fetcher.load_deposit_rate_series()
    if series is None or series.df is None:
        print("No ECB deposit rate data available.")
        return

    print_latest_rate(series.df)
    print("------------------------------------------------")

    result = calculate_daily_interest(
        principal,
        series.df,
        start_date,
        end_date,
        withdrawal_amount=withdrawal_amount,
    )

    print_month_starts(result)
    print("------------------------------------------------")

    print_period_summary(result)
    print("------------------------------------------------")


if __name__ == "__main__":
    main()
