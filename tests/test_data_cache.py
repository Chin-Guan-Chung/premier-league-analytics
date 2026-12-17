"""The download cache: finished seasons are read once, a live season can be refreshed, and a failed refresh
falls back to the last cached copy instead of stopping the run."""
import pytest
import requests

from pl_analytics import data


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(f"a,b\n{len(calls)},2\n".encode())

    monkeypatch.setattr(data.requests, "get", fake_get)
    return calls


def test_cached_file_is_downloaded_once(cache):
    first = data.read_csv_cached("https://example.test/x.csv", "x.csv")
    second = data.read_csv_cached("https://example.test/x.csv", "x.csv")
    assert len(cache) == 1 and first.equals(second)


def test_refresh_downloads_again(cache):
    data.read_csv_cached("https://example.test/x.csv", "x.csv")
    refreshed = data.read_csv_cached("https://example.test/x.csv", "x.csv", refresh=True)
    assert len(cache) == 2 and refreshed.loc[0, "a"] == 2


def test_failed_refresh_keeps_the_cached_copy(cache, monkeypatch):
    data.read_csv_cached("https://example.test/x.csv", "x.csv")

    def offline(url, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(data.requests, "get", offline)
    with pytest.warns(UserWarning, match="using the cached copy"):
        stale = data.read_csv_cached("https://example.test/x.csv", "x.csv", refresh=True)
    assert stale.loc[0, "a"] == 1


def test_failed_first_download_raises(cache, monkeypatch):
    def offline(url, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(data.requests, "get", offline)
    with pytest.raises(requests.ConnectionError):
        data.read_csv_cached("https://example.test/y.csv", "y.csv", refresh=True)
