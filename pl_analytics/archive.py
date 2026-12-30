"""Gameweek picker for the live tracker: keep a copy of the page after every gameweek and let readers switch.

Each refresh saves the live page as dashboard/archive/<season>/gw-<NN>.html (the latest run for a gameweek wins)
and lists the saved weeks in dashboard/archive/<season>/weeks.json. A drop-down in the page header switches
between "Latest" and any saved gameweek. Saved pages are written once and never rewritten, so the repository
does not grow with every refresh: when the site is served (GitHub Pages) the drop-down reads weeks.json, so an
old page still lists the newer weeks; opened as a local file it falls back to the weeks known when it was saved.
"""
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

PICKER_START, PICKER_END = "<!-- gameweek-picker -->", "<!-- /gameweek-picker -->"
LATEST_PAGE = "live.html"


def page_name(gameweek):
    return f"gw-{int(gameweek):02d}.html"


def picker_html(season, weeks, current=None, prefix=""):
    """The header drop-down. weeks: saved gameweeks; current: the gameweek this page shows (None = latest page);
    prefix: path from this page back to the dashboard folder ("" for live.html, "../../" for a saved page)."""
    folder = f"{prefix}archive/{season}/"
    options = [f'<option value="{prefix}{LATEST_PAGE}"{" selected" if current is None else ""}>Latest</option>']
    for gw in sorted(set(weeks), reverse=True):
        selected = " selected" if gw == current else ""
        options.append(f'<option value="{folder}{page_name(gw)}"{selected}>After gameweek {gw}</option>')
    note = "" if current is None else \
        f' <a class="latest-link" href="{prefix}{LATEST_PAGE}">This is an older copy: see the latest →</a>'
    return f"""{PICKER_START}
<p class="week-picker"><label>Show <select id="week-picker" data-folder="{html.escape(folder)}"
  data-latest="{prefix}{LATEST_PAGE}" data-current="{'' if current is None else int(current)}">{''.join(options)}</select></label>{note}</p>
<style>
  header .week-picker {{ margin: 10px 0 0; font-size: 14px; }}
  header .week-picker select {{ font: inherit; font-weight: 700; color: #37003C; padding: 5px 8px; border-radius: 6px;
                                border: 0; margin-left: 6px; cursor: pointer; }}
  header .week-picker .latest-link {{ color: #00FF85; font-weight: 700; margin-left: 10px; }}
</style>
<script>
  (function () {{
    const picker = document.getElementById('week-picker');
    picker.addEventListener('change', () => {{ window.location.href = picker.value; }});
    if (!/^https?:/.test(window.location.protocol)) return;            // local file: keep the saved list
    fetch(picker.dataset.folder + 'weeks.json', {{cache: 'no-store'}}).then(r => r.ok ? r.json() : null).then(index => {{
      if (!index || !index.weeks) return;
      const current = picker.dataset.current;
      const options = ['<option value="' + picker.dataset.latest + '"' + (current ? '' : ' selected') + '>Latest</option>'];
      index.weeks.map(w => w.gameweek).sort((a, b) => b - a).forEach(gw => {{
        const file = 'gw-' + String(gw).padStart(2, '0') + '.html';
        options.push('<option value="' + picker.dataset.folder + file + '"' + (String(gw) === current ? ' selected' : '')
                     + '>After gameweek ' + gw + '</option>');
      }});
      picker.innerHTML = options.join('');
    }}).catch(() => {{}});
  }})();
</script>
{PICKER_END}"""


def add_picker(page, picker):
    """Put the picker into the page header, just above the tabs; replaces an existing picker."""
    pattern = re.compile(re.escape(PICKER_START) + ".*?" + re.escape(PICKER_END), re.S)
    if pattern.search(page):
        return pattern.sub(lambda _: picker, page, count=1)
    if "<nav>" not in page:
        raise ValueError("no <nav> in the page header to put the gameweek picker above")
    return page.replace("<nav>", picker + "\n  <nav>", 1)


def saved_weeks(index_path):
    if not Path(index_path).exists():
        return []
    return json.loads(Path(index_path).read_text(encoding="utf-8")).get("weeks", [])


def archive_live_page(dashboard_dir, season, gameweek, page=None, updated=None):
    """Save the live page as gameweek `gameweek` of `season` and add the picker to it and to the live page.

    page: the HTML to save (default: dashboard_dir/live.html as it is now); updated: when it was made (ISO text,
    default now). Gameweek 0 (season not started) is not saved. Returns the list of saved gameweeks.
    """
    dashboard_dir = Path(dashboard_dir)
    live_path = dashboard_dir / LATEST_PAGE
    folder = dashboard_dir / "archive" / season
    index_path = folder / "weeks.json"
    weeks = saved_weeks(index_path)
    if page is None:
        page = live_path.read_text(encoding="utf-8")
    if gameweek and int(gameweek) > 0:
        gameweek = int(gameweek)
        updated = updated or datetime.now(timezone.utc).isoformat(timespec="seconds")
        weeks = [w for w in weeks if w["gameweek"] != gameweek] + [{"gameweek": gameweek, "page": page_name(gameweek),
                                                                    "updated": updated}]
        weeks.sort(key=lambda w: w["gameweek"])
        folder.mkdir(parents=True, exist_ok=True)
        numbers = [w["gameweek"] for w in weeks]
        saved = add_picker(page, picker_html(season, numbers, current=gameweek, prefix="../../"))
        (folder / page_name(gameweek)).write_text(saved, encoding="utf-8")
        index_path.write_text(json.dumps({"season": season, "weeks": weeks}, indent=2) + "\n", encoding="utf-8")
    numbers = [w["gameweek"] for w in weeks]
    if live_path.exists():
        live = live_path.read_text(encoding="utf-8")
        live_path.write_text(add_picker(live, picker_html(season, numbers)), encoding="utf-8")
    return numbers
