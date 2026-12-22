"""Headless check of the deployed page.

Streamlit's AppTest executes the real app/coboe_dashboard.py against the
committed caches and exposes what reaches the browser: every widget by its
key, the Plotly figures, and any exception. This walks the Volatility Indices
tab — the legend switches, the shared controls, the download that follows
them — and asserts on its figure. It needs nothing beyond the app's own
requirements.

Run (repo root):
    .venv/bin/python -m tests.test_dashboard      # plain script
    .venv/bin/pytest tests                        # if pytest is installed
"""
from __future__ import annotations

import itertools
import json
import pathlib
import re
import sys
import time
import traceback
from unittest import mock

from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

APP = pathlib.Path(__file__).resolve().parent.parent / "app" / "coboe_dashboard.py"
INDICES = ("D28VIX", "R28VIX", "G28VIX")     # pipeline.config.MARKETS order
TABS = ("About", "Volatility Indices", "Cross-Market", "Mark's Vance & Rubio Standoff")
ALL_ON = (True, True, True)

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
    assert not problems, "the app reported an error:\n" + "\n".join(problems)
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
