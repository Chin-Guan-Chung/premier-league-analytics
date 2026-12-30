"""Gameweek picker: saved copies of the live page and the header drop-down."""
import json

import pytest

from pl_analytics import archive

PAGE = "<html><body><header><h1>Live</h1>\n  <nav><button>Table</button></nav></header><main></main></body></html>"


def test_picker_lists_latest_and_saved_weeks_newest_first():
    html = archive.picker_html("2026-27", [15, 17, 16])
    assert html.index("After gameweek 17") < html.index("After gameweek 16") < html.index("After gameweek 15")
    assert '<option value="live.html" selected>Latest</option>' in html
    assert 'value="archive/2026-27/gw-15.html"' in html and "older copy" not in html


def test_picker_on_a_saved_page_points_back_up():
    html = archive.picker_html("2026-27", [15, 16], current=15, prefix="../../")
    assert 'value="../../archive/2026-27/gw-15.html" selected' in html
    assert 'href="../../live.html"' in html and "older copy" in html


def test_add_picker_goes_above_the_tabs_and_replaces_itself():
    once = archive.add_picker(PAGE, archive.picker_html("2026-27", [15]))
    assert once.index("week-picker") < once.index("<nav>")
    twice = archive.add_picker(once, archive.picker_html("2026-27", [15, 16]))
    assert twice.count(archive.PICKER_START) == 1 and "After gameweek 16" in twice
    with pytest.raises(ValueError):
        archive.add_picker("<html></html>", archive.picker_html("2026-27", []))


def test_archive_saves_each_gameweek_once_and_updates_the_live_page(tmp_path):
    (tmp_path / "live.html").write_text(PAGE, encoding="utf-8")
    assert archive.archive_live_page(tmp_path, "2026-27", 15, updated="2026-12-20T15:43:00+00:00") == [15]
    (tmp_path / "live.html").write_text(PAGE.replace("Live", "Live 16"), encoding="utf-8")
    archive.archive_live_page(tmp_path, "2026-27", 16)
    (tmp_path / "live.html").write_text(PAGE.replace("Live", "Live 16b"), encoding="utf-8")
    weeks = archive.archive_live_page(tmp_path, "2026-27", 16)            # a second run for the same gameweek wins
    assert weeks == [15, 16]

    folder = tmp_path / "archive" / "2026-27"
    index = json.loads((folder / "weeks.json").read_text())
    assert [w["gameweek"] for w in index["weeks"]] == [15, 16] and index["weeks"][0]["updated"].startswith("2026-12-20")
    assert "Live 16b" in (folder / "gw-16.html").read_text()
    gw15 = (folder / "gw-15.html").read_text()
    assert "After gameweek 16" not in gw15                                 # saved pages are never rewritten
    live = (tmp_path / "live.html").read_text()
    assert "After gameweek 16" in live and "After gameweek 15" in live and live.count(archive.PICKER_START) == 1


def test_gameweek_zero_is_not_saved(tmp_path):
    (tmp_path / "live.html").write_text(PAGE, encoding="utf-8")
    assert archive.archive_live_page(tmp_path, "2026-27", 0) == []
    assert not (tmp_path / "archive").exists()
    assert "Latest" in (tmp_path / "live.html").read_text()
