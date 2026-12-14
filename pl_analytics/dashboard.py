"""Static dashboard export: write the notebook's interactive Plotly charts into one self-contained HTML page.

The page needs no Python or Jupyter to view. Plotly.js is loaded from the jsDelivr CDN, so the file stays small.
"""
import html
from pathlib import Path

import plotly
import plotly.offline

from .theme import PL, PL_FONT

SEARCH_MIN_POINTS = 50          # charts with at least this many named players get a search box

PLOTLY_CDN =f"https://cdn.jsdelivr.net/npm/plotly.js-dist-min@{plotly.offline.get_plotlyjs_version()}/plotly.min.js"


DEFAULT_FOOTER = ("Data: football-data.co.uk · vaastav/Fantasy-Premier-League · Understat. "
                  "Educational analysis, not betting advice.")


def write_dashboard(sections, path, title, subtitle="", author="", links=(), note="", footer=DEFAULT_FOOTER):
    """Write `sections` = {tab name: [(caption, plotly figure), ...]} as a tabbed HTML page. Returns the path.

    links = [(label, href), ...] are shown under the title (e.g. to a sister page); note is a small line of
    text above the tabs, such as when the page was last updated; footer replaces the data-sources line.
    """
    link_html = " · ".join(f'<a href="{html.escape(href)}">{html.escape(label)}</a>' for label, href in links)
    tabs, panels = [], []
    for i, (name, figures) in enumerate(sections.items()):
        tab_id = f"tab{i}"
        tabs.append(f'<button class="tab{" active" if i == 0 else ""}" data-target="{tab_id}">{html.escape(name)}</button>')
        cards = "".join(
            f'<figure class="card"><figcaption>{html.escape(caption)}</figcaption>'
            f'{fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})}</figure>'
            for caption, fig in figures if fig is not None)
        panels.append(f'<section id="{tab_id}" class="panel{" active" if i == 0 else ""}">{cards}</section>')

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script src="{PLOTLY_CDN}"></script>
<style>
  :root {{ --purple: {PL['purple']}; --pink: {PL['pink']}; --cyan: {PL['cyan']}; --green: {PL['green']}; --light: {PL['light']}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: {PL_FONT}; background: var(--light); color: var(--purple); }}
  header {{ background: linear-gradient(100deg, var(--purple) 0%, #5A0F63 70%, var(--pink) 140%); color: white;
           padding: 28px 24px 0; border-bottom: 4px solid var(--green); }}
  header h1 {{ margin: 0 0 6px; font-size: clamp(22px, 4vw, 34px); }}
  header p {{ margin: 0 0 4px; opacity: .9; }}
  header .author {{ color: var(--cyan); font-weight: 700; letter-spacing: .04em; }}
  header .links a {{ color: var(--green); font-weight: 700; }}
  header .note {{ font-size: 13px; opacity: .8; }}
  nav {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 18px; }}
  .tab {{ border: 0; border-radius: 8px 8px 0 0; padding: 10px 16px; font: inherit; font-weight: 700; cursor: pointer;
          background: rgba(255,255,255,.12); color: white; }}
  .tab.active {{ background: var(--light); color: var(--purple); }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 20px 16px 40px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{ background: white; border-radius: 12px; margin: 0 0 20px; padding: 12px; overflow-x: auto;
           box-shadow: 0 2px 10px rgba(55,0,60,.08); }}
  figcaption {{ font-weight: 700; padding: 4px 8px 8px; border-left: 4px solid var(--pink); margin-bottom: 6px; }}
  footer {{ text-align: center; font-size: 13px; padding: 0 16px 30px; opacity: .75; }}
  .search {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 0 8px 8px; }}
  .search input {{ font: inherit; color: var(--purple); padding: 8px 12px; width: min(320px, 100%);
                   border: 2px solid var(--light); border-radius: 8px; background: white; }}
  .search input:focus {{ outline: none; border-color: var(--pink); }}
  .search .status {{ font-size: 13px; opacity: .8; }}
</style></head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(subtitle)}</p>
  {f'<p class="author">{html.escape(author)}</p>' if author else ''}
  {f'<p class="links">{link_html}</p>' if link_html else ''}
  {f'<p class="note">{html.escape(note)}</p>' if note else ''}
  <nav>{''.join(tabs)}</nav>
</header>
<main>{''.join(panels)}</main>
<footer>{html.escape(footer)}</footer>
<script>
  document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab, .panel').forEach(el => el.classList.remove('active'));
    btn.classList.add('active');
    const panel = document.getElementById(btn.dataset.target);
    panel.classList.add('active');
    // Charts drawn while hidden have no width; resize them now that the tab is visible.
    panel.querySelectorAll('.js-plotly-plot').forEach(plot => Plotly.Plots.resize(plot));
  }}));

  // Player search: charts with many named points (hover names) get a search box that highlights and labels
  // the matching players and dims the rest. Animated charts re-apply the search after each frame.
  const MIN_POINTS = {SEARCH_MIN_POINTS}, MAX_LABELS = 8;
  // Lower-case and strip accents so "odegaard" finds "Ødegaard" (ø, æ, ł, ß have no accent to strip)
  const SPECIAL = {{'ø': 'o', 'æ': 'ae', 'œ': 'oe', 'ł': 'l', 'đ': 'd', 'ð': 'd', 'þ': 'th', 'ß': 'ss', 'ı': 'i'}};
  const fold = s => String(s).toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g, '')
                             .replace(/[øæœłđðþßı]/g, c => SPECIAL[c]);
  // A query matches from the start of any part of the name: "son" finds Son Heung-min, not Robertson
  const matcher = q => {{
    const re = new RegExp('(^|[\\\\s\\\\-\\'.])' + q.replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&'));
    return name => re.test(fold(name));
  }};
  const namesOf = trace => Array.isArray(trace.hovertext) ? trace.hovertext : [];

  function addSearch(plot, index) {{
    const allNames = new Set();
    plot.data.forEach(t => namesOf(t).forEach(n => allNames.add(n)));
    (plot._transitionData?._frames || []).forEach(f => (f.data || []).forEach(t => namesOf(t).forEach(n => allNames.add(n))));
    if (allNames.size < MIN_POINTS) return;

    const baseAnnotations = JSON.parse(JSON.stringify(plot.layout.annotations || []));
    const box = document.createElement('div');
    box.className = 'search';
    box.innerHTML = `<input type="search" placeholder="Search a player, e.g. Salah" aria-label="Search a player"
                            list="players${{index}}"><datalist id="players${{index}}"></datalist><span class="status"></span>`;
    box.querySelector('datalist').append(...[...allNames].sort().map(n => new Option(n)));
    plot.before(box);
    const input = box.querySelector('input'), status = box.querySelector('.status');
    let lastKey = 'null';

    function apply() {{
      const q = fold(input.value.trim()), hit = matcher(q);
      const selected = [], hits = [];
      plot.data.forEach((_, i) => {{
        const t = plot._fullData[i], idx = [];  // _fullData holds decoded x/y (plot.data may keep base64 arrays)
        if (q) namesOf(t).forEach((n, j) => {{
          if (!hit(n)) return;
          idx.push(j);
          // Charts with one point per player-season carry the season first in customdata, e.g. "2023-24"
          const season = Array.isArray(t.customdata?.[j]) && /^\\d{{4}}[-/]\\d{{2}}$/.test(t.customdata[j][0]) ? t.customdata[j][0] : '';
          hits.push({{name: season ? `${{n}} · ${{season}}` : n, x: t.x[j], y: t.y[j], xaxis: t.xaxis, yaxis: t.yaxis}});
        }});
        selected.push(q ? idx : null);              // null = no selection, every point at full strength
      }});
      const labels = hits.slice(0, MAX_LABELS).map((h, k) => ({{
        x: h.x, y: h.y, xref: (h.xaxis || 'x'), yref: (h.yaxis || 'y'), text: `<b>${{h.name}}</b>`,
        showarrow: true, arrowhead: 0, arrowcolor: '{PL['pink']}', ax: 24, ay: -30 - 26 * (k % 4),   // stagger nearby labels
        bgcolor: '{PL['purple']}', font: {{color: 'white', size: 12}}, borderpad: 4,
      }}));
      // Redraw only when something changed: the restyle/relayout below fire plotly_afterplot again
      const key = JSON.stringify([selected, hits.map(h => [h.name, h.x, h.y])]);
      if (key !== lastKey) {{
        lastKey = key;
        // selectedpoints dims the other points but leaves the legend untouched
        Plotly.restyle(plot, {{selectedpoints: selected, 'unselected.marker.opacity': 0.12, 'unselected.textfont.color': 'rgba(0,0,0,0)'}});
        Plotly.relayout(plot, {{annotations: baseAnnotations.concat(labels)}});
      }}
      if (!q) status.textContent = '';
      else if (hits.length) status.textContent = hits.length > MAX_LABELS
        ? `${{hits.length}} matches · labelling the first ${{MAX_LABELS}}, type more of the name to narrow it down`
        : `${{hits.length}} match${{hits.length > 1 ? 'es' : ''}}`;
      else status.textContent = [...allNames].some(hit)
        ? 'Not in this season, try another one on the slider' : 'No player found';
    }}
    input.addEventListener('input', apply);
    // A season change on an animated chart swaps the points, so search again after every redraw
    plot.on('plotly_afterplot', () => input.value && apply());
  }}
  window.addEventListener('load', () => document.querySelectorAll('.js-plotly-plot').forEach(addSearch));
</script>
</body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
