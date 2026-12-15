"""
Unit tests for the DataFetcher class in the datafetcher module.

These tests verify the behavior of DataFetcher, including:

- Successful concurrent loading of multiple Asset instances.
- Handling of partial failures where some assets return None.
- Proper passing of the max_workers parameter to ThreadPoolExecutor.
- Behavior when provided an empty ticker configuration.

The tests use pytest fixtures and unittest.mock to isolate DataFetcher
from external dependencies such as Asset, CacheManager, and threading.
"""

from unittest.mock import MagicMock, patch

import pytest

from market_analysis.datafetcher import DataFetcher
from market_analysis.deposit_rate import DepositRateSeries


@pytest.fixture
def ticker_config() -> dict[str, dict[str, str]]:
    return {
        "AAA": {"label": "Asset A"},
        "BBB": {"label": "Asset B"},
        "CCC": {"label": "Asset C"},
    }


def test_load_assets_successful_fetches(
    ticker_config: dict[str, dict[str, str]],
) -> None:
    """All assets return data and should be included in results."""

    with (
        patch("market_analysis.datafetcher.Asset") as MockAsset,
        patch("market_analysis.datafetcher.CacheManager"),
        patch("market_analysis.datafetcher.ThreadPoolExecutor") as MockExecutor,
    ):

        # mock Asset instances
        mock_assets = []
        for ticker in ticker_config:
            asset_instance = MagicMock()
            asset_instance.ticker = ticker
            asset_instance.fetch.return_value = "dataframe"
            mock_assets.append(asset_instance)

        # Asset() outputs the mocks one after the other
        MockAsset.side_effect = mock_assets

        # mock ThreadPoolExecutor
        mock_executor = MagicMock()
        MockExecutor.return_value.__enter__.return_value = mock_executor

        # futures for submit(): each future.result() yields "dataframe"
        def mock_result() -> str:
            return "dataframe"

        mock_futures = [MagicMock(result=mock_result) for _ in ticker_config]
        mock_executor.submit.side_effect = mock_futures

        # DataFetcher run
        fetcher = DataFetcher(ticker_config, max_workers=2)
        result = fetcher.load_assets()

        # assertions
        for key in result:
            assert result[key] is mock_assets[list(ticker_config).index(key)]
        assert len(result) == 3
        assert mock_executor.submit.call_count == 3


def test_load_assets_partial_failure(ticker_config: dict[str, dict[str, str]]) -> None:
    """Assets returning None should not appear in results."""

    with (
        patch("market_analysis.datafetcher.Asset") as MockAsset,
        patch("market_analysis.datafetcher.CacheManager"),
        patch("market_analysis.datafetcher.ThreadPoolExecutor") as MockExecutor,
    ):

        mock_assets = []
        for i, ticker in enumerate(ticker_config):
            asset_instance = MagicMock()
            asset_instance.ticker = ticker
            # First two succeed, last fails
            asset_instance.fetch.return_value = "dataframe" if i < 2 else None
            mock_assets.append(asset_instance)

        MockAsset.side_effect = mock_assets

        mock_executor = MagicMock()
        MockExecutor.return_value.__enter__.return_value = mock_executor

        def get_mock_future(i: int) -> MagicMock:
            def mock_result() -> str | None:
                return "dataframe" if i < 2 else None

            return MagicMock(result=mock_result)

        mock_futures = [get_mock_future(i) for i in range(len(ticker_config))]
        mock_executor.submit.side_effect = mock_futures

        fetcher = DataFetcher(ticker_config)
        result = fetcher.load_assets()

        assert list(result.keys()) == ["AAA", "BBB"]
        assert "CCC" not in result
        assert len(result) == 2


def test_max_workers_passed_to_executor(
    ticker_config: dict[str, dict[str, str]],
) -> None:
    """Ensure max_workers is passed to ThreadPoolExecutor."""

    with (
        patch("market_analysis.datafetcher.Asset"),
        patch("market_analysis.datafetcher.CacheManager"),
        patch("market_analysis.datafetcher.ThreadPoolExecutor") as MockExecutor,
    ):

        mock_executor = MagicMock()
        MockExecutor.return_value.__enter__.return_value = mock_executor

        mock_future = MagicMock()
        mock_future.result.return_value = None
        mock_executor.submit.return_value = mock_future

        fetcher = DataFetcher(ticker_config, max_workers=5)
        fetcher.load_assets()

        MockExecutor.assert_called_once_with(max_workers=5)


def test_empty_ticker_config() -> None:
    """Empty ticker config should return empty dict."""

    with (
        patch("market_analysis.datafetcher.Asset"),
        patch("market_analysis.datafetcher.CacheManager"),
        patch("market_analysis.datafetcher.ThreadPoolExecutor"),
    ):

        fetcher = DataFetcher({})
        result = fetcher.load_assets()

        assert result == {}


def test_deposit_rate_series_fetch_downloads_and_caches() -> None:
    """ECB rate data is downloaded and saved when cache is missing."""
    csv_data = "TIME_PERIOD,OBS_VALUE\n2024-01-01,4.0\n2024-01-02,3.75\n"
    response = MagicMock()
    response.text = csv_data
    response.raise_for_status = MagicMock()

    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch(
        "market_analysis.deposit_rate.requests.get", return_value=response
    ) as mock_get:
        result = series.fetch()

    assert result is not None
    mock_get.assert_called_once()
    cache_manager.load.assert_called_once()
    cache_manager.save.assert_called_once()
    args, _ = cache_manager.save.call_args
    saved_df, cache_key = args
    assert cache_key.startswith("ecb_deposit_facility_rate_")
    assert list(saved_df["OBS_VALUE"]) == [4.0, 3.75]
    assert str(saved_df["TIME_PERIOD"].dtype).startswith("datetime64")
    assert list(result["OBS_VALUE"]) == [4.0, 3.75]
    assert result["TIME_PERIOD"].is_monotonic_increasing
    assert series.df is result


def test_deposit_rate_series_fetch_uses_fresh_cache() -> None:
    """Fresh cached ECB data is returned without HTTP request."""
    cached_df = MagicMock()

    cache_manager = MagicMock()
    cache_manager.load.return_value = cached_df
    cache_manager.is_cache_file_fresh.return_value = True
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch("market_analysis.deposit_rate.requests.get") as mock_get:
        result = series.fetch()

    assert result is cached_df
    mock_get.assert_not_called()
    cache_manager.save.assert_not_called()
    cache_manager.is_cache_file_fresh.assert_called_once()
    _, kwargs = cache_manager.is_cache_file_fresh.call_args
    assert kwargs["max_age_days"] == 1


def test_deposit_rate_series_fetch_refetches_stale_cache() -> None:
    """Stale cached ECB data triggers a refetch."""
    csv_data = "TIME_PERIOD,OBS_VALUE\n2024-01-03,4.25\n"
    response = MagicMock()
    response.text = csv_data
    response.raise_for_status = MagicMock()

    stale_df = MagicMock()
    cache_manager = MagicMock()
    cache_manager.load.return_value = stale_df
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch(
        "market_analysis.deposit_rate.requests.get", return_value=response
    ) as mock_get:
        result = series.fetch()

    assert result is not None
    mock_get.assert_called_once()
    cache_manager.save.assert_called_once()
    assert list(result["OBS_VALUE"]) == [4.25]


def test_deposit_rate_series_uses_url_specific_cache_key() -> None:
    """Different ECB URLs should not share the same cache key."""
    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False

    response = MagicMock()
    response.text = "TIME_PERIOD,OBS_VALUE\n2024-01-01,4.0\n"
    response.raise_for_status = MagicMock()

    with patch("market_analysis.deposit_rate.requests.get", return_value=response):
        DepositRateSeries(
            url="https://example.test/a",
            label="ECB deposit facility rate",
            cache_manager=cache_manager,
        ).fetch()
        DepositRateSeries(
            url="https://example.test/b",
            label="ECB deposit facility rate",
            cache_manager=cache_manager,
        ).fetch()

    keys = [call.args[0] for call in cache_manager.load.call_args_list]
    assert len(keys) == 2
    assert keys[0] != keys[1]
    assert all(key.startswith("ecb_deposit_facility_rate_") for key in keys)


def test_deposit_rate_series_fetch_normalizes_rows_before_caching() -> None:
    """Fetched ECB rows are normalized before being cached/returned."""
    csv_data = (
        "TIME_PERIOD,OBS_VALUE\n"
        "2024-01-02,3.0\n"
        "2024-01-01,not-a-number\n"
        "2024-01-02,3.5\n"
        "bad-date,9.0\n"
        "2024-01-01,4.0\n"
    )
    response = MagicMock()
    response.text = csv_data
    response.raise_for_status = MagicMock()

    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch("market_analysis.deposit_rate.requests.get", return_value=response):
        result = series.fetch()

    assert result is not None
    saved_df = cache_manager.save.call_args.args[0]
    assert list(saved_df["TIME_PERIOD"].dt.strftime("%Y-%m-%d")) == [
        "2024-01-01",
        "2024-01-02",
    ]
    assert list(saved_df["OBS_VALUE"]) == [4.0, 3.5]
    import pandas as pd

    pd.testing.assert_frame_equal(result.reset_index(drop=True), saved_df)


def test_get_deposit_rate_series_uses_fetcher_cache_manager() -> None:
    """DataFetcher creates deposit rate series with its cache manager."""
    with (
        patch("market_analysis.datafetcher.Asset"),
        patch("market_analysis.datafetcher.CacheManager") as MockCacheManager,
    ):
        cache_manager = MockCacheManager.return_value
        fetcher = DataFetcher({"AAA": {"label": "Asset A"}})

        series = fetcher.get_deposit_rate_series(url="https://example.test/ecb")

    assert isinstance(series, DepositRateSeries)
    assert series.cache_manager is cache_manager
    assert series.url == "https://example.test/ecb"
    assert series.label == "ECB deposit facility rate"


def test_load_deposit_rate_series_uses_fetcher_cache() -> None:
    """DataFetcher convenience method returns fetched deposit rate series."""
    with (
        patch("market_analysis.datafetcher.Asset"),
        patch("market_analysis.datafetcher.CacheManager") as MockCacheManager,
        patch("market_analysis.datafetcher.DepositRateSeries") as MockSeries,
    ):
        cache_manager = MockCacheManager.return_value
        series = MockSeries.return_value
        series.fetch.return_value = "df"

        fetcher = DataFetcher({"AAA": {"label": "Asset A"}})
        result = fetcher.load_deposit_rate_series(url="https://example.test/ecb")

    assert result is series
    MockSeries.assert_called_once_with(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )
    series.fetch.assert_called_once_with()


def test_load_deposit_rate_series_returns_none_when_unavailable() -> None:
    """DataFetcher returns None when deposit rate series cannot be fetched."""
    with (
        patch("market_analysis.datafetcher.Asset"),
        patch("market_analysis.datafetcher.CacheManager"),
        patch("market_analysis.datafetcher.DepositRateSeries") as MockSeries,
    ):
        series = MockSeries.return_value
        series.fetch.return_value = None

        fetcher = DataFetcher({"AAA": {"label": "Asset A"}})
        result = fetcher.load_deposit_rate_series(url="https://example.test/ecb")

    assert result is None


def test_deposit_rate_series_fetch_returns_none_on_request_error() -> None:
    """Request failures are handled and return None when no cache exists."""
    import requests

    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch(
        "market_analysis.deposit_rate.requests.get",
        side_effect=requests.RequestException("network down"),
    ):
        result = series.fetch()

    assert result is None
    assert series.df is None
    cache_manager.save.assert_not_called()


def test_deposit_rate_series_fetch_returns_none_on_http_status_error() -> None:
    """HTTP status errors are handled and return None."""
    import requests

    response = MagicMock()
    response.raise_for_status.side_effect = requests.HTTPError("500")
    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch("market_analysis.deposit_rate.requests.get", return_value=response):
        result = series.fetch()

    assert result is None
    cache_manager.save.assert_not_called()


def test_deposit_rate_series_fetch_returns_none_on_csv_parse_error() -> None:
    """CSV parse failures are handled and return None."""
    response = MagicMock()
    response.text = "not,csv"
    response.raise_for_status = MagicMock()
    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with (
        patch("market_analysis.deposit_rate.requests.get", return_value=response),
        patch(
            "market_analysis.deposit_rate.pd.read_csv", side_effect=ValueError("bad")
        ),
    ):
        result = series.fetch()

    assert result is None
    cache_manager.save.assert_not_called()


@pytest.mark.parametrize(
    "csv_data",
    [
        "",
        "OBS_VALUE\n4.0\n",
        "TIME_PERIOD,OBS_VALUE\n",
    ],
)
def test_deposit_rate_series_fetch_returns_none_for_empty_or_missing_time_period(
    csv_data: str,
) -> None:
    """Empty payloads or missing TIME_PERIOD column return None."""
    response = MagicMock()
    response.text = csv_data
    response.raise_for_status = MagicMock()
    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch("market_analysis.deposit_rate.requests.get", return_value=response):
        result = series.fetch()

    assert result is None
    cache_manager.save.assert_not_called()


def test_deposit_rate_series_fetch_returns_none_when_all_time_periods_invalid() -> None:
    """Rows with invalid TIME_PERIOD values are discarded, returning None."""
    response = MagicMock()
    response.text = "TIME_PERIOD,OBS_VALUE\nnot-a-date,4.0\nalso-bad,3.0\n"
    response.raise_for_status = MagicMock()
    cache_manager = MagicMock()
    cache_manager.load.return_value = None
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch("market_analysis.deposit_rate.requests.get", return_value=response):
        result = series.fetch()

    assert result is None
    cache_manager.save.assert_not_called()


def test_deposit_rate_series_fetch_falls_back_to_stale_cache_on_request_error() -> None:
    """A stale cache is used when a refetch fails."""
    import requests

    stale_df = MagicMock()
    cache_manager = MagicMock()
    cache_manager.load.return_value = stale_df
    cache_manager.is_cache_file_fresh.return_value = False
    series = DepositRateSeries(
        url="https://example.test/ecb",
        label="ECB deposit facility rate",
        cache_manager=cache_manager,
    )

    with patch(
        "market_analysis.deposit_rate.requests.get",
        side_effect=requests.RequestException("timeout"),
    ):
        result = series.fetch()

    assert result is stale_df
    assert series.df is stale_df
    cache_manager.save.assert_not_called()
