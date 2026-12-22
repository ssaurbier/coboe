"""Headless check of the deployed page.

Streamlit's AppTest executes the real app/coboe_dashboard.py against the
committed caches and exposes what reaches the browser: every widget by its
key, the Plotly figures, and any exception. This walks the Volatility Indices
tab — the legend switches, the shared controls, the download that follows
them — and the Candidate Entropy tab — its four views, the 16-candidate cap,
the entropy identity its stack adds up to — and asserts on their figures. It
needs nothing beyond the app's own requirements.

Run (repo root):
    .venv/bin/python -m tests.test_dashboard      # plain script
    .venv/bin/pytest tests                        # if pytest is installed
"""
from __future__ import annotations

import base64
import html as html_lib
import itertools
import json
import os
import pathlib
import re
import sys
import time
import traceback
from unittest import mock

import numpy as np
import pandas as pd
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "coboe_dashboard.py"
INDICES = ("D28VIX", "R28VIX", "G28VIX")     # pipeline.config.MARKETS order
TABS = ("About", "Volatility Indices", "Cross-Market", "Candidate Entropy",
        "Mark's Vance & Rubio Standoff")
ALL_ON = (True, True, True)
CE_STATS = json.loads((ROOT / "candidate" / "data" / "db_candidate_stats.json").read_text())
BOARD = [b["candidate"] for b in CE_STATS["board"]]           # by presidency odds

_at: AppTest | None = None
_downloads: list[tuple[str, str]] = []       # (file name, text) the last run registered


def setup_module(module=None) -> None:
    global _at
    _at = AppTest.from_file(str(APP), default_timeout=300)
    _at.run()                                   # a first run gives the widgets something to stage
    rerun()


def teardown_module(module=None) -> None:
    global _at
    _at = None


# ── helpers ──────────────────────────────────────────────────────────────────
def rerun(**state) -> AppTest:
    """Stage any of `shown` (a tick per index), `zoom`, `scale`, `reading`;
    rerun once; fail on the first exception or st.error the app raised."""
    shown = state.get("shown")
    if shown is not None:
        for name, on in zip(INDICES, shown):
            box = _at.get_by_key(f"show_{name.lower()}")
            if box.value != on:
                box.set_value(on)
    for key, want in (("zoom_vix", state.get("zoom")), ("scale_vix", state.get("scale"))):
        if want is not None:
            widget = _at.get_by_key(key)
            if widget.value != want:
                widget.set_value(want)
    if state.get("reading") is not None:
        widget = _at.get_by_key("variant_vix")
        want = next(o for o in widget.options if o.split(" ·")[0] == state["reading"])
        if widget.value != want:
            widget.set_value(want)
    for key, want in (("variant_ce", state.get("ce_view")), ("reading_ce", state.get("ce_reading"))):
        if want is not None:
            widget = _at.get_by_key(key)
            opt = next(o for o in widget.options if o.split(" ·")[0] == want)
            if widget.value != opt:
                widget.set_value(opt)
    for label, nth, want in (("Zoom", CE_ZOOM_RADIO, state.get("ce_zoom")),
                             ("Scale", CE_SCALE_RADIO, state.get("ce_scale")),
                             ("Race", 0, state.get("ce_race")), ("Window", 0, state.get("ce_window")),
                             ("Group", 0, state.get("ce_group")), ("Link", 0, state.get("ce_est"))):
        if want is not None:
            radios = [w for w in _at.radio if w.proto.label == label]
            if radios[nth].value != want:
                radios[nth].set_value(want)

    # the harness drops its media store when a run ends, so note each download
    # as the app registers it
    _downloads.clear()
    add = MediaFileManager.add

    def recording_add(manager, data, *args, **kwargs):
        if kwargs.get("is_for_static_download"):
            _downloads.append((kwargs.get("file_name") or "", bytes(data).decode()))
        return add(manager, data, *args, **kwargs)

    with mock.patch.object(MediaFileManager, "add", recording_add):
        _at.run()
    problems = [e.stack_trace for e in _at.exception] + [e.value for e in _at.error]
    assert not problems, "the app reported an error:\n" + "\n".join(map(str, problems))
    return _at


def vix_download() -> tuple[str, str]:
    """(file name, text) of the Volatility Indices tab's CSV: the download
    whose value columns are named INDEX-READING. The first column is the date."""
    for name, text in _downloads:
        cols = text.splitlines()[0].split(",")[1:]
        if any(col.split("-")[0] in INDICES for col in cols):
            return name, text
    raise AssertionError(f"no Volatility Indices download among {[n for n, _ in _downloads]}")


def csv_columns(csv: str) -> list[str]:
    return csv.splitlines()[0].split(",")[1:]          # past the date column


def figure() -> dict | None:
    """The Volatility Indices tab's figure — the chart whose traces carry the
    index names — or None when the tab shows its all-switched-off notice."""
    for el in _at.get("plotly_chart"):
        f = json.loads(el.proto.spec)
        if any(t.get("name", "").startswith(INDICES) for t in f["data"]):
            return f
    return None


def lines(f: dict) -> list[str]:
    """Names of the index lines (the only scatter traces) in drawing order."""
    return [t["name"] for t in f["data"] if t["type"] == "scatter"]


def page_html() -> str:
    return "\n".join(m.value for m in _at.markdown)


# … the Candidate Entropy tab. Its radios carry no key, so they are found by
# label: the tab's Zoom and Scale are the third of each (after the Volatility
# Indices and Cross-Market tabs'); its other pills are the only ones labelled.
CE_ZOOM_RADIO, CE_SCALE_RADIO = 2, 2


def ce_rerun(view: str, **controls) -> AppTest:
    """Show the Candidate Entropy tab's `view`, then stage its own controls
    (`zoom`, `scale`, `reading`, `cands`, `window`, `est`; `race` and `group`
    take their keys D / R / G / X; `pair`/`cand` are (widget key, value)).
    Two runs: a view's widgets exist only once that view is showing."""
    rerun(ce_view=view)
    state = {f"ce_{k}": controls.pop(k) for k in ("zoom", "scale", "reading", "race", "window", "group", "est")
             if k in controls}
    if "cands" in controls:
        _at.get_by_key("ce_cands").set_value(controls.pop("cands"))
    for kind in ("pair", "cand"):
        if kind in controls:
            key, want = controls.pop(kind)
            _at.get_by_key(key).set_value(want)
    assert not controls, f"unknown controls: {sorted(controls)}"
    return rerun(**state)


def ce_download() -> tuple[str, str]:
    """(file name, text) of the Candidate Entropy tab's CSV."""
    for name, text in _downloads:
        if name.startswith("CE-"):
            return name, text
    raise AssertionError(f"no Candidate Entropy download among {[n for n, _ in _downloads]}")


def ce_figures() -> list[dict]:
    """The Candidate Entropy tab's figures: the ones whose traces are named
    after board candidates, a stacked share, a pair's expanding ρ̂, a heatmap
    or the one-vs-field bars."""
    names = set(BOARD) | {"Race suspense", "Expanding"}
    out = []
    for el in _at.get("plotly_chart"):
        f = json.loads(el.proto.spec)
        trace_names = {t.get("name") for t in f["data"]}
        if (trace_names & names or "heatmap" in {t["type"] for t in f["data"]}
                or any(t["type"] == "bar" and t.get("orientation") == "h" for t in f["data"])):
            out.append(f)
    assert out, "the Candidate Entropy tab drew no chart"
    return out


def ce_lines(f: dict) -> list[str]:
    """The candidate lines (scatter traces with a named series) in drawing order."""
    return [t["name"] for t in f["data"] if t["type"] == "scatter" and t.get("name") in BOARD]


def arr(v) -> np.ndarray:
    """A figure spec's data array, plain list or Plotly's base64 encoding."""
    if isinstance(v, dict) and "bdata" in v:
        raw = base64.b64decode(v["bdata"])
        return np.frombuffer(raw, dtype={"f8": "<f8", "f4": "<f4", "i2": "<i2", "i4": "<i4"}[v["dtype"]])
    return np.asarray(v, dtype=float)


def short(name: str) -> str:
    """The tab's axis label for a candidate: the surname, suffixes kept."""
    parts = name.split()
    return " ".join(parts[-2:]) if parts[-1] in {"Jr.", "Sr.", "II", "III", "IV"} else parts[-1]


def ce_cards() -> list[tuple[str, str, str]]:
    """(label, value, caption) of the tab's own last row of cards, as rendered
    (the other tabs' cards look alike, so they are read from the tab's own HTML)."""
    html = page_html()
    start = html.index('<div class="h2-name">CoBOE Candidate Entropy Indices')
    html = html[start:html.find('<div class="h2-name">', start + 1)]     # this tab only: the tabs after it have cards too
    found = re.findall(r'<div class="acard"[^>]*><div class="aq">([^<]*)</div><div class="av">([^<]*)</div>'
                       r'<div class="ar">([^<]*)</div>', html)[-4:]
    return [tuple(html_lib.unescape(part) for part in card) for card in found]     # as a visitor reads it


def effects_of(dep: pd.DataFrame, window: str, group: str, cand: str) -> dict:
    """(points, direct link): what `cand` alone accounts for of each other
    candidate's moves, read from the pair's own side of the table."""
    out = {}
    rows = dep[(dep["window"] == window) & (dep["group"] == group) & dep["rho"].notna()]
    for r in rows.itertuples():
        if r.a == cand:
            out[r.b] = (100 * r.a_on_b, r.rho_partial)
        elif r.b == cand:
            out[r.a] = (100 * r.b_on_a, r.rho_partial)
    return out


# ── tests ────────────────────────────────────────────────────────────────────
def test_page_renders() -> None:
    rerun(shown=ALL_ON, zoom="All", scale="Linear", reading="E")
    labels = [t.label for t in _at.tabs]
    assert len(labels) == len(TABS), labels
    assert all(label.startswith(prefix) for label, prefix in zip(labels, TABS)), labels

    html = page_html()
    assert len(re.findall(r'<div class="fcard[ "]', html)) == len(INDICES)   # family strip
    assert html.count("class='l ix'") == len(INDICES)                        # quote rows
    assert 'class="ix-tbl readout-tbl"' in html

    f = figure()
    assert lines(f) == [f"{ix}-E" for ix in INDICES]
    assert [t["name"] for t in f["data"] if t["type"] == "bar"] == ["Volume ($)"]
    assert len(f["layout"]["yaxis"]["range"]) == 2                # explicit: the tags are placed on it

    # one value tag per line, none overlapping another
    tags = sorted(a["y"] for a in f["layout"].get("annotations", [])
                  if a.get("bgcolor") in ("#1B5FD9", "#C62828", "#00871D"))
    assert len(tags) == len(INDICES), tags
    assert all(b - a >= 0.06 for a, b in zip(tags, tags[1:])), tags   # 21px tag + gap, on a 350px plot


def test_legend_switches() -> None:
    """Each switch removes its index — and only its index — from the chart
    and from the download; the quote table and readout keep all three."""
    rerun(zoom="All", scale="Linear", reading="E")      # independent of the tests before it
    for combo in itertools.product((True, False), repeat=3):
        rerun(shown=combo)
        on = [ix for ix, tick in zip(INDICES, combo) if tick]
        f = figure()
        if not on:
            assert f is None, "a chart is drawn with every index switched off"
            assert any("switched off" in i.value for i in _at.info)
            continue
        assert lines(f) == [f"{ix}-E" for ix in on], (combo, lines(f))
        fills = {t.get("fill") for t in f["data"] if t["type"] == "scatter"}
        assert fills == ({"tozeroy"} if len(on) == 1 else {None}), fills   # area fill: one index only
        file_name, csv = vix_download()
        assert csv_columns(csv) == [f"{ix}-E" for ix in on], file_name
        assert file_name == f"{'-'.join(ix.removesuffix('VIX') for ix in on)}_E_All.csv", file_name
        assert page_html().count("class='l ix'") == len(INDICES)
    rerun(shown=ALL_ON)
    assert lines(figure()) == [f"{ix}-E" for ix in INDICES]     # ticks come back


def test_shared_controls() -> None:
    """Zoom, scale and reading drive every plotted index at once."""
    rerun(shown=ALL_ON)
    for zoom, scale, reading, hourly in [
        ("1D", "Linear", "E", True),
        ("5D", "Log", "V", True),
        ("1D", "Linear", "RV7", False),      # RV and T are daily-only: 1D falls back to daily points
        ("1m", "Linear", "T30", False),
        ("3m", "Log", "RV30", False),
        ("All", "Linear", "E", False),
    ]:
        rerun(zoom=zoom, scale=scale, reading=reading)
        f = figure()
        assert lines(f) == [f"{ix}-{reading}" for ix in INDICES], (zoom, scale, reading)
        assert f["layout"]["xaxis"].get("rangeslider", {}).get("visible", False) is (not hourly)
        assert f["layout"]["yaxis"]["type"] == ("log" if scale == "Log" else "linear")
        n_pts = max(len(t["x"]) for t in f["data"] if t["type"] == "scatter")
        assert (n_pts <= 5 * 24) if hourly else (n_pts >= 2)
        if reading.startswith("T") and scale == "Linear":
            y_lo, y_hi = f["layout"]["yaxis"]["range"]
            assert y_lo <= 1.0 <= y_hi, (y_lo, y_hi)              # the 1.0× schedule line stays in view
        file_name, csv = vix_download()
        assert csv_columns(csv) == [f"{ix}-{reading}" for ix in INDICES], file_name
        assert file_name == f"D28-R28-G28_{reading}_{zoom}.csv", file_name


def test_candidate_path() -> None:
    """CE-PATH: one line per picked candidate, never more than 16, with a
    value tag each up to six; each reading re-plots them on its own scale."""
    at = ce_rerun("CE-PATH", zoom="6m", scale="Linear", reading="PRES", cands=BOARD[:6])
    assert [w.proto.max_selections for w in at.multiselect] == [16]
    f = ce_figures()[0]
    assert ce_lines(f) == BOARD[:6], ce_lines(f)
    assert [t["name"] for t in f["data"] if t["type"] == "bar"] == ["Volume ($)"]
    tags = sorted(a["y"] for a in f["layout"].get("annotations", []) if a.get("bgcolor"))
    assert len(tags) == 6, tags                             # one per line (the reference line's label has no colour)
    assert all(b - a >= 0.06 for a, b in zip(tags, tags[1:])), tags   # none overlapping another
    assert all(b - a >= 0.06 for a, b in zip(tags, tags[1:])), tags
    file_name, csv = ce_download()
    assert file_name == "CE-PATH_6m.csv", file_name
    assert csv_columns(csv) == [f"{c} · PRES (bits)" for c in BOARD[:6]], csv_columns(csv)

    # 16 draw, unlabelled (tags would crowd); a 17th is refused by the widget
    ce_rerun("CE-PATH", cands=BOARD[:16])
    f = ce_figures()[0]
    assert len(f["data"]) == 17, len(f["data"])              # 16 lines + the volume bars
    assert ce_lines(f) == BOARD[:16]
    assert not [a for a in f["layout"].get("annotations", []) if a.get("bgcolor")]

    for reading, unit, zero_based in (("NOM", "bits", False), ("GEN|NOM", "bits", False),
                                      ("CARRIED", "bits", True), ("CARRIED-NOM", "bits", True),
                                      ("P(pres)", "%", True), ("P(nom)", "%", True),
                                      ("P(pres | nom)", "%", True)):
        ce_rerun("CE-PATH", reading=reading, cands=BOARD[:6])
        f = ce_figures()[0]
        assert ce_lines(f) == BOARD[:6], (reading, ce_lines(f))
        lo, hi = f["layout"]["yaxis"]["range"]
        assert (lo == 0) is zero_based, (reading, lo, hi)     # odds and carried start at zero
        assert 0 < hi < 130, (reading, hi)
        if reading == "P(pres | nom)":
            assert all(t.get("connectgaps") is False for t in f["data"] if t.get("name") in BOARD)
        file_name, csv = ce_download()
        assert file_name == "CE-PATH_6m.csv", file_name
        assert csv_columns(csv) == [f"{c} · {reading} ({unit})" for c in BOARD[:6]], csv_columns(csv)

    # zoom and scale are the tab's own (not the Volatility Indices tab's)
    ce_rerun("CE-PATH", reading="PRES", cands=BOARD[:6], zoom="3m")
    n_3m = max(len(t["x"]) for t in ce_figures()[0]["data"] if t.get("name") in BOARD)
    ce_rerun("CE-PATH", zoom="All", scale="Log")
    f = ce_figures()[0]
    assert f["layout"]["yaxis"]["type"] == "log"
    assert max(len(t["x"]) for t in f["data"] if t.get("name") in BOARD) > n_3m
    assert ce_download()[0] == "CE-PATH_All.csv"
    ce_rerun("CE-PATH", zoom="6m", scale="Linear")
    assert _at.get_by_key("zoom_vix").value == "All"         # untouched: still where the last test left it


def test_candidate_share() -> None:
    """CE-SHARE: what each candidate carries, stacked; the stack's top edge is
    the race's own entropy (the shares add up to E in bits)."""
    for race in ("D", "R", "G"):                           # the pills hold the race keys
        ce_rerun("CE-SHARE", zoom="All", race=race)
        f = ce_figures()[0]
        stack = [t for t in f["data"] if t.get("stackgroup")]
        assert len(stack) == 10, len(stack)                  # 8 itemised + everyone else + unlisted
        assert stack[-1]["name"] == "Unlisted" and stack[-2]["name"] == "Everyone else on the board"
        carried = np.nansum([arr(t["y"]) for t in stack], axis=0)
        top = arr(next(t for t in f["data"] if t["name"] == "Race suspense")["y"])
        assert np.allclose(carried, top, atol=1e-4), race
        assert abs(top[-1] - CE_STATS["races"][race]["H"]) < 2e-3, (race, top[-1])
        assert f["layout"]["yaxis"]["range"][0] == 0
        assert [t["name"] for t in f["data"] if t["type"] == "bar"] == ["Volume ($)"]
        file_name, csv = ce_download()
        assert file_name == f"CE-SHARE_{race}_All.csv", file_name
        assert csv_columns(csv) == ["Race suspense"] + [t["name"] for t in stack], csv_columns(csv)

    # Linear/Log, as on the Volatility Indices tab: a log axis cannot stack, so the
    # same bands become lines, breaking wherever a band touches zero (no logarithm there)
    share = pd.read_parquet(ROOT / "candidate" / "data" / "db_candidate_share.parquet")
    ce_rerun("CE-SHARE", zoom="6m", race="G", scale="Log")
    f = ce_figures()[0]
    assert f["layout"]["yaxis"]["type"] == "log"
    assert not [t for t in f["data"] if t.get("stackgroup")]
    names = {t["name"] for t in f["data"]}
    assert {"Jon Ossoff", "Marco Rubio", "Everyone else on the board", "Unlisted", "Race suspense"} <= names
    assert all((lambda a: (a[~np.isnan(a)] > 0).all())(arr(t["y"])) for t in f["data"] if t["type"] == "scatter")
    ce_rerun("CE-SHARE", race="D")
    f = ce_figures()[0]
    unlisted = next(t for t in f["data"] if t["name"] == "Unlisted")         # above zero on some days only:
    total = next(t for t in f["data"] if t["name"] == "Race suspense")       # a line with gaps, not a dropped band
    col = share["D|__other__"].loc[pd.to_datetime(total["x"][0]):]        # the window the chart shows
    assert len(unlisted["x"]) == int((col > 0).sum()) < len(col) and len(total["x"]) == len(col)
    assert "Unlisted" in csv_columns(ce_download()[1])                        # and still in the CSV
    ce_rerun("CE-SHARE", scale="Linear")
    assert len([t for t in ce_figures()[0]["data"] if t.get("stackgroup")]) == 10


def test_candidate_dep() -> None:
    """CE-DEP: the group's pair grid — a lower triangle within a race, the full
    Dem × GOP grid across parties — one layer where a colour is the value and
    the figure says whether the data can tell the link from zero, opening on
    the strongest pair, with that pair's expanding ρ̂ beside it."""
    ce_rerun("CE-DEP", window="6m", group="D")
    heat, pair = ce_figures()
    grids = [t for t in heat["data"] if t["type"] == "heatmap"]
    assert len(grids) == 1                                   # one layer: a colour always means one value
    grid = grids[0]
    names = CE_STATS["groups"]["D"]["candidates"]
    assert [short(n) for n in names] == grid["x"] == grid["y"]
    scale = grid["colorscale"]
    assert len(scale) == 41 and scale[20] == [0.5, "#ffffff"]      # every stop mixed by the app, white at zero
    assert scale[0][1] == "#871400" and scale[-1][1] == "#00871d"  # the page's red and green: not the parties' blue
    assert {scale[0][1], scale[-1][1]}.isdisjoint({BLUE := "#1B5FD9", "#C62828"})
    z = arr(grid["z"]).reshape(len(grid["y"]), len(grid["x"]))
    assert np.isnan(z[np.triu_indices(len(names))]).all()     # nothing on or above the diagonal
    assert np.isfinite(z[np.tril_indices(len(names), -1)]).all()
    assert float(np.nanmax(np.abs(z))) <= 1.0
    dep = pd.read_parquet(ROOT / "candidate" / "data" / "db_candidate_dep.parquet")
    plain = {(r_.a, r_.b): r_.rho for r_ in dep[(dep["window"] == "6m") & (dep["group"] == "D")].itertuples()}
    for i, a in enumerate(names):                             # and every fill is that pair's own value
        for j, b in enumerate(names):
            want = plain.get((a, b), plain.get((b, a)))
            filled = i > j and want is not None                # the lower triangle, and only with an estimate
            assert np.isclose(z[i, j], want) if filled else np.isnan(z[i, j]), (a, b, z[i, j], want)
    # the figure says what the fill cannot: bold where the 90% interval leaves zero out, regular inside
    # it — and in one solid colour throughout (weight carries the confidence, never legibility)
    figures, inks = heat["data"][1]["text"], heat["data"][1]["textfont"]["color"]
    d_dep = dep[(dep["window"] == "6m") & (dep["group"] == "D")]
    sure = d_dep[(d_dep["lo"] > 0) | (d_dep["hi"] < 0)]
    assert sum(t.startswith("<b>") for t in figures) == len(sure)
    assert set(inks) == {"#172142"}                           # one solid colour in every cell
    assert sum(bool(t) and not t.startswith("<b>") for t in figures) == len(d_dep) - len(sure)
    assert "plain link ρ̂ %{customdata[2]" in grid["hovertemplate"]      # the displayed link leads the tooltip
    # the strongest pair of the window (rival or ally) is the one the tab opens on
    st = CE_STATS["strongest"]["D"]
    top = max((st["rival"], st["ally"]), key=lambda r_: abs(r_["rho"]))
    want = f"{short(top['a'])} × {short(top['b'])}"
    assert _at.get_by_key("pair_ce_D").value == want, (_at.get_by_key("pair_ce_D").value, want)
    names_p = [t.get("name") for t in pair["data"]]
    assert "Expanding" in names_p and "Trailing 180 days" in names_p
    exp = next(t for t in pair["data"] if t.get("name") == "Expanding")
    rho = arr(exp["y"])
    assert len(rho) >= CE_STATS["min_pair"] and float(np.nanmax(np.abs(rho))) <= 1.0
    file_name, csv = ce_download()
    assert file_name == "CE-DEP_D_6m.csv", file_name
    assert {"a", "b", "n", "rho", "lo", "hi", "rho_partial", "a_on_b", "b_on_a"} <= set(csv.splitlines()[0].split(","))

    ce_rerun("CE-DEP", group="X", est="Direct link")
    heat, pair = ce_figures()
    grid = next(t for t in heat["data"] if t["type"] == "heatmap")
    assert len(grid["x"]) == len(CE_STATS["groups"]["X"]["b"]) and len(grid["y"]) == len(CE_STATS["groups"]["X"]["a"])
    assert heat["layout"]["xaxis"]["title"]["text"] == "Republicans"     # and the axes say who is who
    assert heat["layout"]["yaxis"]["title"]["text"] == "Democrats"
    drawn = np.isfinite(arr(grid["z"]).reshape(len(grid["y"]), len(grid["x"])))
    assert drawn.sum() >= 30                                 # a full grid, not a triangle
    assert "direct link ρ̂ %{customdata[6]" in grid["hovertemplate"]
    # a direct link has no interval of its own: bold from two standard errors, grey inside them
    figures = heat["data"][1]["text"]
    d_x = dep[(dep["window"] == "6m") & (dep["group"] == "X") & dep["rho_partial"].notna()]
    assert len(figures) == len(d_x) == 36
    assert sum(t.startswith("<b>") for t in figures) == int((d_x["rho_partial"].abs() >= 2.0 / np.sqrt(d_x["n_partial"])).sum())
    assert _at.get_by_key("pair_ce_X").value                  # its own pair dropdown, opening on its own strongest
    ce_rerun("CE-DEP", window="1y")
    assert ce_download()[0] == "CE-DEP_X_1y.csv"
    windows = [w for w in _at.radio if w.proto.label == "Window"]
    assert windows[0].options == CE_STATS["windows"]          # only windows long enough to estimate from
    assert "3m" not in windows[0].options


def test_candidate_one() -> None:
    """CE-ONE · candidate effects on other candidates: for the chosen candidate,
    how much of each other candidate's moves it alone accounts for — a share
    with a direction — coloured by the same direct links the cards report."""
    assert "CE-ONE · candidate effects on other candidates" in _at.get_by_key("variant_ce").options
    ce_rerun("CE-ONE", window="6m", group="R")
    gop = CE_STATS["groups"]["R"]["candidates"]
    cand = gop[0]
    assert _at.get_by_key("cand_ce_R").value == cand
    dep = pd.read_parquet(ROOT / "candidate" / "data" / "db_candidate_dep.parquet")
    d_dep = dep[(dep["window"] == "6m") & (dep["group"] == "R") & dep["rho"].notna()]
    assert (d_dep["a_on_b"] - d_dep["b_on_a"]).abs().max() > 1e-6        # the share has a direction
    want = effects_of(dep, "6m", "R", cand)
    f = ce_figures()[0]
    bars = next(t for t in f["data"] if t["type"] == "bar" and t.get("orientation") == "h")
    assert not [t for t in f["data"] if t.get("marker", {}).get("symbol")]     # one encoding: no markers
    got = {o: (x, c) for o, x, c in zip(bars["y"], arr(bars["x"]), bars["marker"]["color"])}
    assert set(got) == set(want), (sorted(got), sorted(want))
    for other, (pts, direct) in want.items():
        assert np.isclose(got[other][0], pts, atol=1e-6), (other, got[other][0], pts)
        assert got[other][1] == ("#00871D" if direct >= 0.02 else "#871400" if direct <= -0.02 else "#8d93a3")
    assert list(arr(bars["x"])) == sorted(arr(bars["x"]).tolist(), reverse=True)   # the biggest on top
    lo, hi = f["layout"]["xaxis"]["range"]
    assert lo == 0 and hi >= max(p for p, _ in want.values())

    # the cards: the same direct links the bars are coloured by, the plain link alongside
    cards = {label: (value, note) for label, value, note in ce_cards()}
    rival = min(want.items(), key=lambda kv: kv[1][1])
    ally = max(want.items(), key=lambda kv: kv[1][1])
    assert cards["Strongest rival"][0] == f"{rival[1][1]:+.2f}", cards["Strongest rival"]      # −0.50: a rival
    assert short(rival[0]) in cards["Strongest rival"][1] and "plain link" in cards["Strongest rival"][1]
    assert cards["Strongest ally"][0] == f"{ally[1][1]:+.2f}", cards["Strongest ally"]
    top = max(want.items(), key=lambda kv: kv[1][0])
    assert cards["Accounts for most"] == (
        f"{top[1][0]:.1f} pts",
        f"of {short(top[0])}\u2019s moves, {short(cand)} alone \u00b7 " + ("ally" if top[1][1] >= 0.02 else "rival")), \
        cards["Accounts for most"]
    assert f"the other {len(gop) - 1} explain" in page_html()
    assert re.search(r"\.ce-strip \.acard \.ar \{ white-space: normal; \}", page_html())   # captions wrap, not spill
    file_name, csv = ce_download()
    assert file_name == "CE-ONE_R_6m.csv", file_name
    assert set(csv_columns(csv)) == {"other", "share", "direct", "plain", "lo", "hi", "n"}

    # the same pair read from the other side is the other candidate's effect on this one
    ce_rerun("CE-ONE", cand=("cand_ce_R", top[0]))
    bars = next(t for t in ce_figures()[0]["data"] if t["type"] == "bar" and t.get("orientation") == "h")
    assert cand in bars["y"] and top[0] not in bars["y"]
    back = effects_of(dep, "6m", "R", top[0])[cand]
    assert np.isclose(dict(zip(bars["y"], arr(bars["x"])))[cand], back[0], atol=1e-6)
    ce_rerun("CE-ONE", group="G", window="All")
    assert _at.get_by_key("cand_ce_G").value == CE_STATS["groups"]["G"]["candidates"][0]
    assert ce_download()[0] == "CE-ONE_G_All.csv"

    # a link inside ±0.02 has no direction: its bar is grey and it is nobody's strongest rival
    cross = effects_of(dep, "6m", "X", CE_STATS["groups"]["X"]["a"][0])
    weak = [o for o, (_, d) in cross.items() if abs(d) < 0.02]
    assert weak, "no link inside ±0.02 in the data today: pick another group for this check"
    ce_rerun("CE-ONE", group="X", window="6m")
    f = ce_figures()[0]
    bars = next(t for t in f["data"] if t["type"] == "bar" and t.get("orientation") == "h")
    got = dict(zip(bars["y"], bars["marker"]["color"]))
    assert all(got[o] == "#8d93a3" for o in weak)
    rivals = [d for _, d in cross.values() if d <= -0.02]
    cards = {label: (value, note) for label, value, note in ce_cards()}
    assert cards["Strongest rival"][0] == (f"{min(rivals):+.2f}" if rivals else "none"), cards["Strongest rival"]


def test_data_cache_follows_files() -> None:
    """The loaders are cached per version of their files. After a push,
    Streamlit Cloud re-runs the app in the same process, and the new code must
    not be handed the tables cached from the old one — CE-ONE crashed on a
    pair table cached without its new columns."""
    dep_path = ROOT / "candidate" / "data" / "db_candidate_dep.parquet"
    before = dep_path.stat()
    ce_rerun("CE-ONE", window="6m", group="R")
    n_bars = len(effects_of(pd.read_parquet(dep_path), "6m", "R", CE_STATS["groups"]["R"]["candidates"][0]))
    bars = lambda: ce_figures()[0]["data"][0]["y"]                 # noqa: E731
    read_paths = lambda read: [pathlib.Path(c.args[0]) for c in read.call_args_list]   # noqa: E731
    try:
        with mock.patch.object(pd, "read_parquet", wraps=pd.read_parquet) as read:
            rerun()                                           # an unchanged file is not read again
            assert dep_path not in read_paths(read)
            os.utime(dep_path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))   # the clock a pull moves
            rerun()                                           # a changed one is
            assert dep_path in read_paths(read)
        assert len(bars()) == n_bars                            # and CE-ONE draws from it

        # a pair table older than the view is a note, not a traceback
        real = pd.read_parquet

        def without_the_columns(path, *args, **kwargs):
            frame = real(path, *args, **kwargs)
            return frame.drop(columns=["a_on_b", "b_on_a"]) if pathlib.Path(path) == dep_path else frame

        os.utime(dep_path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        with mock.patch.object(pd, "read_parquet", side_effect=without_the_columns):
            rerun()
            assert any("needs the candidate tables rebuilt" in i.value for i in _at.info)
            assert not any(t["type"] == "bar" and t.get("orientation") == "h"    # and no CE-ONE chart
                           for el in _at.get("plotly_chart") for t in json.loads(el.proto.spec)["data"])
    finally:
        os.utime(dep_path, ns=(before.st_atime_ns, before.st_mtime_ns))
    rerun()
    assert len(bars()) == n_bars


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    setup_module()
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"  ok    {t.__name__} ({time.time() - t0:.0f}s)")
        except Exception:                                         # noqa: BLE001 — report, keep going
            failed += 1
            print(f"  FAIL  {t.__name__}")
            traceback.print_exc()
    teardown_module()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
