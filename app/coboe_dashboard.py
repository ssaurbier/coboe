"""CoBOE — Political Index Dashboard (the deployed page).

One page. The three CoBOE volatility indices — D28VIX (2028 Democratic
presidential primary), R28VIX (2028 Republican presidential primary), and
G28VIX (next presidential election) — share one tab and one chart: the same
reading for every race at once, under one set of controls, with the legend
switching each index on or off. Beside it: Cross-Market (X28), Candidate
Entropy (CE) and Vance–Rubio Standoff (VRS) tabs, and About. A family strip showing every index's last
value + daily change sits above them all. The chart tab is a full panel:
quote table, interactive chart with volume bars, readout table, and fine
print.

Data comes from the committed per-market caches (built by
`python -m pipeline.bootstrap`, refreshed daily by `python -m pipeline.update`
via GitHub Actions — see PRD.md). The market registry lives in
pipeline/config.py; this app adds nothing market-specific.

Run (repo root):  .venv/bin/streamlit run app/coboe_dashboard.py
Deploy: Streamlit Community Cloud, main file app/coboe_dashboard.py (see
specs/tech-spec-4-deployment.md).
"""
from __future__ import annotations

import colorsys
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:                 # so `pipeline` is importable
    sys.path.insert(0, str(REPO_ROOT))             # both locally and on Streamlit Cloud


def _reload_pipeline_if_changed() -> None:
    """Drop cached `pipeline` modules whenever their source on disk has changed.

    Streamlit re-runs this script when it changes but only re-imports modules
    that live in the script's own folder (app/). `pipeline/` sits beside it, so
    after a push Streamlit Cloud would run the new app against the modules it
    cached from the previous version: `cannot import name 'STANDOFF_PATHS'`.
    """
    import pipeline
    stamp = tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                         for p in (REPO_ROOT / "pipeline").glob("*.py")))
    if getattr(pipeline, "_source_stamp", None) != stamp:
        for name in [n for n in sys.modules if n == "pipeline" or n.startswith("pipeline.")]:
            del sys.modules[name]
        import pipeline
        pipeline._source_stamp = stamp


_reload_pipeline_if_changed()
from pipeline.config import (CANDIDATE_PATHS, CROSSMARKET_PATHS,  # noqa: E402
                             MARKETS, STANDOFF_PATHS, TZ)

# ── CoBOE brand palette (lifted from cboe.com, computed styles) ────────────
NAVY = "#172142"
INK = "#3D4251"
NAVY_TEXT = "#002051"
GREEN = "#00871D"
RED_TEXT = "#871400"
RED_BG = "#FFD3CE"
GRAY_CARD = "#D3D3D3"
BLUE = "#1B5FD9"
GRID = "#E6E6E6"
SLIDER_BG = "#E6EBF5"
SLIDER_BORDER = "#CCD6EB"
VOL_BAR = "#9FB1CC"
CRIMSON = "#C62828"
# each race's line colour, wherever the three are drawn together (chart tab,
# X28's Weighted Repricing Rate): Democrat blue, Republican red, general green
IX_COLORS = {"d28vix": BLUE, "r28vix": CRIMSON, "g28vix": GREEN}

st.set_page_config(
    page_title="CoBOE Global Indices: Political Index Dashboard",
    page_icon="data:image/svg+xml,"
              "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
              "%3Crect width='32' height='32' rx='6' fill='%23172142'/%3E"
              "%3Ctext x='16' y='22' font-family='Arial' font-size='14' "
              "font-weight='bold' fill='white' text-anchor='middle'%3ECo%3C/text%3E%3C/svg%3E",
    layout="wide",
)

ZOOMS = ["1D", "5D", "1m", "3m", "6m", "YTD", "1y", "All"]


# ── data ─────────────────────────────────────────────────────────────────────
def _file_stamp(*paths: pathlib.Path) -> tuple:
    """(path, size, modification time) of each data file: the part of a cached
    loader's key that follows the files themselves. After a push, Streamlit
    Cloud re-runs this script in the same process — a loader cached on its
    arguments alone went on serving the previous version's tables to the new
    code (`'Pandas' object has no attribute 'a_on_b'`)."""
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.exists()
                 else (str(p), None, None) for p in paths)


MARKET_FILES = ("db_daily", "db_hourly", "db_vol_daily", "db_vol_hourly", "stats")


@st.cache_data(ttl="1h")
def _read_market(key: str, stamp: tuple):
    """(daily, hourly, vol_daily, vol_hourly, stats) for one market — or None
    if that market hasn't been bootstrapped/committed yet."""
    m = MARKETS[key]
    p = m.paths
    if not p["db_daily"].exists():
        return None
    daily = pd.read_parquet(p["db_daily"])
    hourly = pd.read_parquet(p["db_hourly"])
    vol_daily = pd.read_parquet(p["db_vol_daily"])
    vol_hourly = pd.read_parquet(p["db_vol_hourly"])
    stats = json.loads(p["stats"].read_text())
    # Hourly caches are stored in UTC (DST-safe); convert to local NY wall time
    # for read-only Plotly display only.
    for df in (hourly, vol_hourly):
        if df.index.tz is not None:
            df.index = df.index.tz_convert(TZ).tz_localize(None)
    if vol_daily.index.tz is not None:
        vol_daily.index = vol_daily.index.tz_convert(TZ).normalize().tz_localize(None)
    return daily, hourly, vol_daily, vol_hourly, stats


def load_market(key: str):
    """One market's tables, read once per version of their files."""
    return _read_market(key, _file_stamp(*(MARKETS[key].paths[k] for k in MARKET_FILES)))


@st.cache_data(ttl="1h")
def _read_crossmarket(stamp: tuple):
    """(daily_df, stats_dict) for cross-market decomposition & electability,
    or None if not yet built."""
    if not CROSSMARKET_PATHS["daily"].exists() or not CROSSMARKET_PATHS["stats"].exists():
        return None
    df = pd.read_parquet(CROSSMARKET_PATHS["daily"])
    stats = json.loads(CROSSMARKET_PATHS["stats"].read_text())
    if df.index.tz is not None:
        df.index = df.index.tz_convert(TZ).normalize().tz_localize(None)
    return df, stats


def load_crossmarket():
    """The cross-market tables, read once per version of their files."""
    return _read_crossmarket(_file_stamp(CROSSMARKET_PATHS["daily"], CROSSMARKET_PATHS["stats"]))


@st.cache_data(ttl="1h")
def _read_standoff(stamp: tuple):
    """(daily_df, field_pairs, sensitivity_grid, stats_dict) for the Vance–Rubio
    Standoff, or None if not yet built."""
    if any(not STANDOFF_PATHS[k].exists() for k in ("daily", "stats", "field", "sens")):
        return None
    df = pd.read_parquet(STANDOFF_PATHS["daily"])
    pairs = pd.read_parquet(STANDOFF_PATHS["field"])
    sens = pd.read_parquet(STANDOFF_PATHS["sens"])
    stats = json.loads(STANDOFF_PATHS["stats"].read_text())
    if df.index.tz is not None:
        df.index = df.index.tz_convert(TZ).normalize().tz_localize(None)
    return df, pairs, sens, stats


def load_standoff():
    """The Standoff tables, read once per version of their files."""
    return _read_standoff(_file_stamp(*(STANDOFF_PATHS[k] for k in ("daily", "stats", "field", "sens"))))


@st.cache_data(ttl="1h")
def _read_candidate(stamp: tuple):
    """The Candidate Entropy tables — each reading as a wide daily frame (one
    column per candidate), the suspense every candidate carries per race, the
    pair ρ̂ over time, the window estimates (ρ̂, partial ρ̂, R²) and the stats
    — or None if not yet built."""
    if any(not path.exists() for path in CANDIDATE_PATHS.values()):
        return None
    daily = pd.read_parquet(CANDIDATE_PATHS["daily"])
    if daily.index.tz is not None:
        daily.index = daily.index.tz_convert(TZ).tz_localize(None)
    wide = {c: daily.pivot(columns="candidate", values=c) for c in
            ("p_nom", "p_pres", "q", "bits_nom", "bits_gn", "bits_pres",
             "carried_nom", "carried_pres")}
    share, rho = pd.read_parquet(CANDIDATE_PATHS["share"]), pd.read_parquet(CANDIDATE_PATHS["rho"])
    dep, one = pd.read_parquet(CANDIDATE_PATHS["dep"]), pd.read_parquet(CANDIDATE_PATHS["one"])
    stats = json.loads(CANDIDATE_PATHS["stats"].read_text())
    party = daily.drop_duplicates("candidate").set_index("candidate")["party"].to_dict()
    return {"wide": wide, "share": share, "rho": rho, "dep": dep, "one": one,
            "stats": stats, "party": party}


def load_candidate():
    """The Candidate Entropy tables, read once per version of their files."""
    return _read_candidate(_file_stamp(*CANDIDATE_PATHS.values()))


# ── chart readings, shared by every index ────────────────────────────────────
# label → (column suffix, has intraday hourly data?): an index's column is
# f"{index_name}_{suffix}", and only E and V are built hourly (D9)
VARIANTS: dict[str, tuple[str, bool]] = {
    "E · Shannon dispersion (Field Openness)": ("E", True),
    "V · Gini–Simpson variance (Frontrunner(s)-ness)": ("V", True),
    "RV30 · 30d Fisher-Rao velocity (repricing speed)": ("RV30", False),
    "RV7 · 7d Fisher-Rao velocity (repricing speed)": ("RV7", False),
    "T30 · 30d information tempo (weighted repricing speed)": ("T30", False),
    "T7 · 7d fast information tempo (weighted repricing speed)": ("T7", False),
}


# ── css skin ─────────────────────────────────────────────────────────────────
def css(**kw) -> str:
    txt = CSS
    for k, v in kw.items():
        txt = txt.replace(k.upper() + "_X", v)
    return txt


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Open+Sans:wght@400;600;700&family=Inter:wght@400;600&display=swap');

#MainMenu, header[data-testid="st-header"], header[data-testid="stHeader"],
div[data-testid="stDecoration"], footer, #stStatusWidget, .stDeployButton,
[data-testid="stToolbar"], [data-testid="stAppDeployButton"] {
    display: none !important;
}
.stApp { background: #fff; }
.block-container {
    max-width: 1152px !important;
    padding: 0 1.5rem 2rem !important;
}
div[data-testid="stVerticalBlock"] { gap: 0.35rem; }
/* the first markdown element is the <style> injection — zero height, but the
   flex gap above the brand bar would leave a 6px sliver. collapse it. */
div[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style) {
    display: none;
}

/* ── CoBOE brand bar ─────────────────────────────────────────────────── */
.coboe-header {
    background: NAVY_X;
    width: 100vw; margin-left: calc(50% - 50vw);
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 28px; box-sizing: border-box;
}
.coboe-logo { display: flex; align-items: center; gap: 10px; }
.coboe-logo svg { display: block; }
.coboe-word {
    color: #fff; font: 600 26px/1 'Source Sans 3', sans-serif;
    letter-spacing: .5px;
}
.coboe-right {
    color: rgba(255,255,255,.75); font: 400 12px/1 'Open Sans', sans-serif;
    letter-spacing: 1.5px;
}

/* ── page heading + panel ────────────────────────────────────────────── */
.h1-dash {
    font: 600 48px/1.15 'Source Sans 3', sans-serif; color: #333;
    margin: 40px 0 20px;
}
.h2-name {
    font: 400 24px/1.2 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 12px 0 10px;
}
.h2-name .tkr { color: #8d93a3; font-size: 18px; margin-left: 8px; }

/* ── family strip (all three indices at a glance) ────────────────────── */
/* three equal cards on one row at the page width. Each card is two lines —
   name · last · change, then the race — because on a single unwrappable line
   a card needs ~420px, so the third one dropped to a second row. Narrower
   viewports wrap whole cards instead of breaking a card open. */
.fam-strip {
    display: flex; flex-wrap: wrap; gap: 10px;
    margin: 0 0 22px;
}
.fcard {
    flex: 1 1 300px; min-width: 0;
    display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 10px;
    padding: 10px 14px; border-radius: 4px; box-sizing: border-box;
    background: #F5F6F8; border: 1px solid GRID_X;
}
.fcard .fn { font: 600 14px Inter, sans-serif; color: NAVYTEXT_X; white-space: nowrap; }
.fcard .fv { font: 600 24px/1 Inter, sans-serif; white-space: nowrap; }
.fcard .fc { font: 600 13px Inter, sans-serif; white-space: nowrap; }
.fcard .fd { font: 400 11px 'Open Sans', sans-serif; color: #8d93a3;
             flex: 0 0 100%; white-space: nowrap; }
.fcard-up   .fv, .fcard-up .fc   { color: GREEN_X; }
.fcard-down .fv, .fcard-down .fc { color: REDTEXT_X; }

/* ── quote strip ─────────────────────────────────────────────────────── */
.quote-strip {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: stretch;
    margin-bottom: 18px;
}
.qcard {
    border-radius: 4px; padding: 8px 14px; min-width: 120px; box-sizing: border-box;
}
.qcard .ql { font: 400 15px/1.4 Inter, sans-serif; }
.qcard .qv { font: 600 34px/1.35 Inter, sans-serif; white-space: nowrap; }
.qcard-last  { background: GRAYCARD_X; color: #4D4D4F; }
.qcard-down  { background: REDBG_X;    color: REDTEXT_X; }
.qcard-up    { background: #D9F2DD;    color: GREEN_X; }
.qstats {
    display: flex; flex-direction: column; justify-content: center;
    gap: 4px; flex: 1;
    color: INK_X; font: 400 14px/1.6 'Open Sans', sans-serif;
    padding-left: 8px;
}
.qstats b { font-weight: 700; }
.qrow {
    display: flex; flex-wrap: wrap; align-items: baseline;
    gap: 2px 20px;
}
.qrow > div { white-space: nowrap; }
.qlast { white-space: nowrap; }

/* ── chart controls row ─────────────────────────────────────────────── */
div[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.ctl-row { display: flex; align-items: center; gap: 10px; margin: 0; flex-wrap: wrap; }
.chip {
    display: inline-flex; align-items: center; gap: 8px;
    border: 1px solid #ccc; border-radius: 4px; padding: 5px 10px;
    font: 400 13px 'Open Sans', sans-serif; color: INK_X; background: #fff;
    height: 28px; box-sizing: border-box;
}
.chip b { font-weight: 600; }
.chip .x { color: #999; font-size: 13px; }
.btn-compare-off {
    background: BLUE_X; opacity: .55; color: #fff; border: none;
    border-radius: 4px; padding: 5px 16px; height: 28px;
    font: 600 13px 'Open Sans', sans-serif; cursor: not-allowed;
}

/* download — flat blue text link */
button[kind="secondary"] {
    background: none !important; border: none !important; color: BLUE_X !important;
    font: 600 13px 'Open Sans', sans-serif !important; padding: 6px 0 6px 4px !important;
    box-shadow: none !important; min-height: 30px; height: 30px;
    width: auto !important; min-width: 0 !important; border-radius: 4px !important;
    white-space: nowrap !important;
}
button[kind="secondary"]:hover { background: #f0f4ff !important; }
div[data-testid="stRadioGroup"][aria-label="Scale"] { flex-wrap: nowrap !important; }
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"])
    > div[data-testid="stColumn"]:last-child {
    display: flex; justify-content: flex-end;
}
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"])
    > div[data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] {
    align-items: flex-end;
}
div[data-testid="stCheckbox"] p {
    font: 400 13px 'Open Sans', sans-serif; color: INK_X;
}
div[data-testid="stCheckbox"] { margin: 0; }

/* ── tabs ────────────────────────────────────────────────────────────── */
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    font: 600 14px 'Open Sans', sans-serif; color: #666;
    padding: 8px 18px;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] p { margin: 0; }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: NAVYTEXT_X; }

/* ── zoom pills (radio restyled) ─────────────────────────────────────── */
.zoom-word { font: 400 12px 'Open Sans', sans-serif; color: #666;
              white-space: nowrap; }
div[data-testid="stRadio"] [data-testid="stWidgetLabel"] { display: none; }
div[data-testid="stRadioGroup"] { gap: 6px; }
div[data-testid="stRadioGroup"] > div { padding: 0 !important; margin: 0 !important; }
[data-testid="stRadioOption"] {
    background: #f2f2f2; border: 1px solid #e3e3e3; border-radius: 12px;
    padding: 2px 12px !important; margin: 0 !important; cursor: pointer;
    display: flex; align-items: center;
}
[data-testid="stRadioOption"] p {
    font: 400 12px/1 'Open Sans', sans-serif !important; color: INK_X;
    padding: 4px 0; margin: 0;
}
[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stRadioOption"]:hover { border-color: #c9c9c9; }
[data-testid="stRadioOption"]:has(input:checked) {
    background: #3D4251; border-color: #3D4251;
}
[data-testid="stRadioOption"]:has(input:checked) p { color: #fff; }

/* ── chart legend row ────────────────────────────────────────────────── */
.chart-legend {
    display: flex; flex-wrap: wrap; align-items: center; align-content: center;
    gap: 2px 18px;
    font: 400 11px 'Open Sans', sans-serif; color: #666; padding-top: 4px;
    /* a long legend wraps inside its own column rather than running under
       the controls beside it; two lines are reserved where that happens */
    min-height: 20px;
}
.chart-legend.cm { min-height: 34px; }
.lg { display: inline-flex; align-items: center; gap: 6px; }
.lg-line { width: 18px; height: 2px; background: GREEN_X; display: inline-block; }
.lg-bar { width: 10px; height: 8px; background: VOLBAR_X; opacity: .75;
          display: inline-block; }

/* ── legend switches (the chart tab's index toggles) ─────────────────── */
/* each index's checkbox IS its legend entry: the line swatch precedes the
   name, and an unticked index fades like a series that is off the chart */
[class*="st-key-show_"] { margin: 0; }
[class*="st-key-show_"] label p {
    display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
}
[class*="st-key-show_"] label p::before {
    content: ""; width: 18px; height: 2px; flex: none; background: var(--c);
}
.st-key-show_d28vix label p { --c: BLUE_X; }
.st-key-show_r28vix label p { --c: CRIMSON_X; }
.st-key-show_g28vix label p { --c: GREEN_X; }
[class*="st-key-show_"]:has(input:not(:checked)) label p { color: #b4b8c3; }
[class*="st-key-show_"]:has(input:not(:checked)) label p::before { opacity: .35; }

/* ── variant dropdown ────────────────────────────────────────────────── */
div[data-testid="stSelectbox"] { max-width: 390px; }
div[data-testid="stSelectbox"] [role="group"][data-rac] {
    background: #fafbfc !important;
    border: 1px solid #e3e3e3 !important;
    border-left: 3px solid GREEN_X !important;
    border-radius: 4px !important;
}
div[data-testid="stSelectbox"] [role="group"][data-rac]:hover {
    border-color: #c9c9c9 !important;
    border-left-color: GREEN_X !important;
    background: #f2f7f3 !important;
}
div[data-testid="stSelectbox"] input[type="text"] {
    font: 600 13px 'Open Sans', sans-serif !important;
    color: INK_X !important;
}

/* ── readout + electability table + fine print + footer ──────────────── */
.readout-title {
    font: 600 16px 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 10px 0 6px;
}
.readout-grid {
    display: grid; grid-template-columns: repeat(6, 1fr); gap: 14px 22px;
    white-space: nowrap;
}
.readout-grid > div { display: flex; flex-direction: column; gap: 2px; }
.readout-grid > div:nth-child(6n) { align-items: flex-end; text-align: right; }
.readout-grid .rl { font: 400 11px/1.3 'Open Sans', sans-serif; color: #8d93a3; }
.readout-grid b { font: 600 20px/1.2 Inter, sans-serif; color: INK_X; }
.readout-note {
    font: 400 12px/1.7 'Open Sans', sans-serif; color: #8d93a3; margin-top: 8px;
}
.readout-cols { display: flex; gap: 28px; margin-top: 10px; }
.readout-cols > div { flex: 1 1 0; min-width: 0; }

/* ── chart tab: quote + readout tables ───────────────────────────────── */
/* one row (quotes) or column (readout) per index, so the races read across
   or down instead of three panels deep */
.ix-tbl {
    width: 100%; border-collapse: collapse;
    font: 400 13px/1.5 'Open Sans', sans-serif; color: INK_X;
}
.ix-tbl th {
    text-align: right; font-weight: 600; color: NAVYTEXT_X; font-size: 12px;
    border-bottom: 2px solid GRID_X; padding: 6px 14px 6px 0; white-space: nowrap;
}
.ix-tbl th.l { text-align: left; }
.ix-tbl th .lg-line { width: 18px; height: 2px; margin-right: 7px;
                      vertical-align: middle; }
.ix-tbl td {
    text-align: right; padding: 6px 14px 6px 0; white-space: nowrap;
    border-bottom: 1px solid #f0f0f0;
}
.ix-tbl th:last-child, .ix-tbl td:last-child { padding-right: 0; }
.ix-tbl td.l {
    text-align: left; font: 400 12.5px/1.5 'Open Sans', sans-serif; color: #6b7280;
}
.ix-tbl td.l.ix {
    font: 600 14px Inter, sans-serif; color: NAVYTEXT_X;
    white-space: nowrap;
}
.ix-tbl td.l.ix .lg-line { width: 18px; height: 2px; margin-right: 8px;
                           vertical-align: middle; }
.ix-tbl td.up { color: GREEN_X; }
.ix-tbl td.down { color: REDTEXT_X; }
.quote-tbl { margin-bottom: 18px; }
.quote-tbl td { font: 400 13.5px/1.5 'Open Sans', sans-serif; }
.quote-tbl td.big { font: 600 20px/1.3 Inter, sans-serif; }
.quote-tbl td.chg { font: 600 13.5px/1.5 'Open Sans', sans-serif; }
.quote-tbl td:last-child { font-size: 12px; color: #8d93a3; }
.readout-tbl td { font: 600 15px/1.4 Inter, sans-serif; }
.readout-tbl tr:last-child td { border-bottom: none; }
.elect-wrap {
    display: grid; grid-template-columns: 1fr 1fr; gap: 24px;
    margin-top: 16px;
}
.elect-tbl {
    width: 100%; border-collapse: collapse;
    font: 400 12.5px/1.5 'Open Sans', sans-serif; color: INK_X;
}
.elect-tbl th {
    text-align: left; font-weight: 600; color: NAVYTEXT_X;
    border-bottom: 2px solid GRID_X; padding: 6px 6px 5px;
    font-size: 11.5px;
}
.elect-tbl th.num, .elect-tbl td.num { text-align: right; }
.elect-tbl td {
    border-bottom: 1px solid #f0f0f0; padding: 5px 6px;
}
.elect-tbl td.hi { font-weight: 600; color: NAVYTEXT_X; }
.fine {
    font: 400 11.5px/1.65 'Open Sans', sans-serif; color: #666;
    border-top: 1px solid GRID_X; margin-top: 26px; padding-top: 14px;
    text-align: justify;
}
.coboe-footer {
    background: NAVY_X; width: 100vw; margin-left: calc(50% - 50vw);
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 28px; box-sizing: border-box; margin-top: 40px;
    color: #cfd6e4; font: 400 12px 'Open Sans', sans-serif;
}
.coboe-footer .links { color: #9db3e8; }
.coboe-footer .links span { margin-left: 18px; }

/* ── about tab ───────────────────────────────────────────────────────── */
.st-key-about_panel { max-width: 880px; }
.about-h2 {
    font: 600 24px/1.25 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 12px 0 6px;
}
.about-h3 {
    font: 600 18px/1.3 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 20px 0 6px; padding-top: 14px; border-top: 1px solid GRID_X;
}
.about-h4 {
    font: 600 15.5px/1.35 'Source Sans 3', sans-serif; color: INK_X;
    margin: 16px 0 4px;
}
.st-key-about_panel p, .st-key-about_panel li {
    font: 400 14.5px/1.7 'Open Sans', sans-serif; color: INK_X;
}
.st-key-about_panel p { margin: 0 0 10px; }
.st-key-about_panel ul, .st-key-about_panel ol { margin: 4px 0 12px; }
.st-key-about_panel li { margin-bottom: 5px; }
.st-key-about_panel strong { color: #262A36; font-weight: 600; }
.st-key-about_panel a { color: BLUE_X; text-decoration: none; }
.st-key-about_panel a:hover { text-decoration: underline; }
.st-key-about_panel .katex-display { margin: 10px 0; overflow-x: auto; }

/* ── standoff tab: answer strip + small-chart titles ──────────────────── */
.ans-strip { display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 10px; }
.acard {
    flex: 1 1 215px; min-width: 0; box-sizing: border-box; padding: 9px 14px 8px;
    border-radius: 4px; background: #F5F6F8; border: 1px solid GRID_X;
    border-top: 3px solid var(--c, NAVY_X);
}
.acard .aq {
    font: 600 12px/1.3 'Open Sans', sans-serif; color: INK_X;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.acard .av { font: 600 34px/1.2 Inter, sans-serif; color: var(--c, NAVY_X); white-space: nowrap; }
.acard .ar { font: 400 11.5px/1.4 'Open Sans', sans-serif; color: #8d93a3; white-space: nowrap; }
.acard .ac { font: 600 12px/1.7 Inter, sans-serif; white-space: nowrap; }
.acard .ac.up { color: GREEN_X; }
.acard .ac.down { color: REDTEXT_X; }
.ans-meta { font: 400 12.5px/1.8 'Open Sans', sans-serif; color: INK_X; margin: 0 0 14px; }
.ans-meta b { font-weight: 700; }
.ans-meta .muted { color: #8d93a3; }
.vrs-title {
    font: 600 14px/1.3 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 4px 0 2px;
}
.vrs-sub { font: 400 11.5px/1.4 'Open Sans', sans-serif; color: #8d93a3; margin: 0 0 2px; }
.robust-tbl td.lbl { white-space: normal; }
/* tab labels at 13px (sized for a six-tab bar; kept so the bar stays compact) */
div[data-testid="stTabs"] [role="tab"] p { font-size: 13px; }
/* every tab: the variant selectbox fills its column, and the scale and download
   controls hug the right edge of their rows */
[class*="st-key-variant_"] div[data-testid="stSelectbox"] { max-width: 100%; }
div[data-testid="stHorizontalBlock"]:has([class*="st-key-dl_"]) > div[data-testid="stColumn"]:last-child,
div[data-testid="stHorizontalBlock"]:has([class*="st-key-scale_"]) > div[data-testid="stColumn"]:last-child {
    display: flex; justify-content: flex-end;
}
div[data-testid="stHorizontalBlock"]:has([class*="st-key-dl_"]) > div[data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"],
div[data-testid="stHorizontalBlock"]:has([class*="st-key-scale_"]) > div[data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] {
    align-items: flex-end;
}
.chart-legend .lg { white-space: nowrap; }
/* ── candidate tab: bit bars, board and readout tables ────────────────── */
.lg-sq { width: 10px; height: 10px; display: inline-block; flex: none; }
.ce-tbl { font-size: 12px; }
.ce-tbl th { font-size: 11px; padding: 5px 5px 4px; }
.ce-tbl td { padding: 4px 5px; }
.bitbar {
    display: inline-block; width: 62px; height: 10px; margin-right: 6px;
    vertical-align: middle; border-radius: 2px; overflow: hidden;
    background: #e9ebf0; line-height: 0; white-space: nowrap;
}
.bitbar i { display: inline-block; height: 10px; vertical-align: top; }
.bitbar i.nom { background: BLUE_X; }
.bitbar i.gen { background: #9DBCF5; }
.bitbar i.thin { background: #c9cdd6; }
.ce-tbl td.bar { text-align: left; }
.ce-tbl td.bar b { font-weight: 600; color: NAVYTEXT_X; }
.ce-tbl td.l { white-space: normal; min-width: 104px; }
.ce-tbl td.bar, .ce-tbl td.num { white-space: nowrap; }
.ce-tbl td.l .sw {
    display: inline-block; width: 10px; height: 10px; border-radius: 2px;
    margin-right: 8px;
}
.ce-tbl .thin-t { color: #8d93a3; font-size: 11px; font-style: italic; }
.ce-tbl td.chg.up, .ce-readout .up { color: GREEN_X; }
.ce-tbl td.chg.down, .ce-readout .down { color: REDTEXT_X; }
/* a selected candidate's chip, in the same ink as a selected pill */
[data-testid="stMultiSelectTagsContainer"] > span > span { background: INK_X !important; }
[data-testid="stMultiSelectTagsContainer"] > span > span span { background: transparent !important; }
[data-testid="stMultiSelectTagsContainer"] > span > span svg { fill: #fff !important; }
.ce-readout { max-width: 900px; }
.ce-readout th { font-size: 12.5px; }
.ce-readout td:first-child { color: #6b7280; }
/* a CE card's caption wraps rather than running over the card's edge */
.ce-strip .acard .ar { white-space: normal; }
"""

st.markdown(
    "<style>"
    + css(NAVY=NAVY, NAVYTEXT=NAVY_TEXT, GRAYCARD=GRAY_CARD, REDBG=RED_BG,
          REDTEXT=RED_TEXT, GREEN=GREEN, BLUE=BLUE, CRIMSON=CRIMSON, INK=INK,
          GRID=GRID, VOLBAR=VOL_BAR)
    + "</style>",
    unsafe_allow_html=True,
)


# ── brand bar + page heading (page level) ────────────────────────────────────
st.markdown(
    """
<div class="coboe-header">
  <div class="coboe-logo">
    <svg width="30" height="30" viewBox="0 0 30 30" aria-label="CoBOE mark">
      <rect x="0"  y="0"  width="13" height="13" rx="2" fill="#D71920"/>
      <rect x="17" y="0"  width="13" height="13" rx="2" fill="#22AA58"/>
      <rect x="0"  y="17" width="13" height="13" rx="2" fill="#1B5FD9"/>
      <rect x="17" y="17" width="13" height="13" rx="2" fill="#FFFFFF"/>
    </svg>
    <span class="coboe-word">CoBOE</span>
  </div>
  <div class="coboe-right">GLOBAL&nbsp;INDICES</div>
</div>
<div class="h1-dash">Political Index Dashboard</div>
""",
    unsafe_allow_html=True,
)


# ── family strip: every index at a glance, on every tab ────────────────────
RACE_BLURB = {
    "d28vix": "2028 Democratic primary",
    "r28vix": "2028 Republican primary",
    "g28vix": "Next presidential election",
}


def fam_strip() -> None:
    cards = []
    for key in MARKETS:
        m = MARKETS[key]
        data = load_market(key)
        if data is None:
            cards.append(
                f'<div class="fcard"><span class="fn">{m.index_name}</span>'
                f'<span class="fc" style="color:#8d93a3">bootstrap pending</span>'
                f'<span class="fd">{RACE_BLURB[key]}</span></div>')
            continue
        _, _, _, _, S = data
        up = "fcard-up" if S["change"] >= 0 else "fcard-down"
        cards.append(
            f'<div class="fcard {up}">'
            f'<span class="fn">{m.index_name}</span>'
            f'<span class="fv">{S["last_value"]:.2f}</span>'
            f'<span class="fc">{S["change"]:+.2f} ({S["change_pct"]:+.2f}%)</span>'
            f'<span class="fd">{RACE_BLURB[key]}</span>'
            f'</div>')
    st.markdown(f'<div class="fam-strip">{"".join(cards)}</div>',
                unsafe_allow_html=True)


fam_strip()


# ── one index's slice of a zoom + reading (the chart tab plots one per index) ─
def window(frames, ix_name: str, zoom: str, col: str, hourly_ok: bool):
    """(index series, volume series, x0, x1, freq) for a zoom + variant."""
    daily, hourly, vol_daily, vol_hourly = frames
    last_date = daily[f"{ix_name}_E"].index[-1]
    if zoom in ("1D", "5D") and hourly_ok and not hourly.empty:
        days = 1 if zoom == "1D" else 5
        live_day = max(last_date, hourly.index[-1].normalize())
        start = live_day - pd.Timedelta(days=days - 1)
        idx = hourly.loc[hourly.index.normalize() >= start, col].dropna()
        vol = vol_hourly.loc[vol_hourly.index.normalize() >= start, "dollars"]
        return idx, vol, start, live_day + pd.Timedelta(days=1), "h"
    spans = {"1D": 1, "5D": 5, "1m": 30, "3m": 91, "6m": 183, "1y": 365}
    if zoom == "YTD":
        start = pd.Timestamp(year=last_date.year, month=1, day=1)
    elif zoom == "All":
        start = daily.index[0]
    else:
        start = last_date - pd.Timedelta(days=spans[zoom])
    idx = daily.loc[daily.index >= start, col].dropna()
    vol = vol_daily.loc[vol_daily.index >= start, "dollars"]
    return idx, vol, start, last_date + pd.Timedelta(days=1), "D"


# ── log-scale axes (shared by every chart) ──────────────────────────────────
def _log_ticks(l_lo: float, l_hi: float) -> list[float]:
    """Tick values (real units) for a log axis spanning l_lo..l_hi (log10 units)."""
    span = l_hi - l_lo
    if span < 0.3:                                  # too narrow for a lattice: nice linear steps
        lo, hi, raw = 10 ** l_lo, 10 ** l_hi, (10 ** l_hi - 10 ** l_lo) / 5.0
        mag = 10.0 ** math.floor(math.log10(raw))
        step = next(m for m in (1, 2, 2.5, 5, 10) if raw <= m * mag) * mag
        k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
        return [k * step for k in range(k0, k1 + 1)]
    mant = ((1,) if span >= 2.6 else (1, 2, 5) if span >= 1.3 else (1, 1.5, 2, 3, 5, 7) if span >= 0.6
            else (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8))
    return [v for d in range(math.floor(l_lo) - 1, math.ceil(l_hi) + 1)
            for v in (m * 10.0 ** d for m in mant) if 10 ** l_lo <= v <= 10 ** l_hi]


def _log_axis(series_vals: list, vol_s: pd.Series | None = None) -> tuple[dict, dict, float, float]:
    """(yaxis extras, yaxis2 extras, log10 lo, log10 hi) for a log chart.

    The data range drops the bottom 0.5% of the plotted values, so a few startup
    days cannot flatten the whole chart, and spans at most 3.5 decades. Ticks
    are plain numbers on a 1-2-5 lattice: Plotly's own log labels are multi-part
    strings that overflow the inside-label margin. Volume bars stay near the
    bottom of the plot, where the linear scale puts them (its range is 4.5× the
    98th-percentile day, so that day reaches 22% of the height).
    """
    parts = [s for s in series_vals if len(s)]
    if not parts:
        return {}, {}, -1.0, 1.0
    pos = pd.concat(parts).dropna()
    pos = pos[pos > 0]
    if pos.empty:
        return {}, {}, -1.0, 1.0
    hi = float(pos.max())
    lo = max(float(pos.quantile(0.005)), hi / 10 ** 3.5)
    l_lo, l_hi = np.log10(lo), np.log10(hi)
    span = max(l_hi - l_lo, 0.05)                   # a nearly flat series still gets a visible band
    l_lo, l_hi = l_lo - 0.05 * span, l_hi + 0.12 * span   # headroom for the value tag
    ticks = _log_ticks(l_lo, l_hi)
    y1 = {"range": [l_lo, l_hi], "tickvals": ticks, "ticktext": [f"{v:g}" for v in ticks]}
    y2 = {}
    if vol_s is not None:
        pv = vol_s[vol_s > 0]
        if len(pv):
            vb = np.log10(max(float(pv.quantile(0.10)) * 0.5, 1e-2))
            vt = np.log10(max(float(pv.quantile(0.98)), 1.0))
            y2 = {"range": [vb, vb + max(vt - vb, 0.5) / 0.22]}
    return y1, y2, l_lo, l_hi


def _end_tag(fig: go.Figure, x, val: float, text: str, color: str, log_bounds=None,
             yshift: int = 14) -> None:
    """Value tag sitting just above a line's last point."""
    kw = dict(text=text, showarrow=False, bgcolor=color, font=dict(color="#fff", size=11),
              borderpad=3, xanchor="right", yanchor="bottom", yshift=yshift)
    if log_bounds is None:
        fig.add_annotation(x=x, y=val, **kw)
    elif val > 0:                           # a log axis cannot show 0
        # Plotly reads annotation coordinates on a log axis as logarithms: a raw
        # value would send the tag off the chart
        l_lo, l_hi = log_bounds
        fig.add_annotation(x=x, yref="paper", y=(math.log10(val) - l_lo) / (l_hi - l_lo), **kw)


def _ref_line(fig: go.Figure, y: float, text: str, log_bounds=None) -> None:
    """Dotted reference line with its label at the top left."""
    if log_bounds is None:
        fig.add_hline(y=y, line_dash="dot", line_color="#8d93a3", line_width=1.2,
                      annotation_text=text, annotation_position="top left",
                      annotation_font=dict(size=10, color="#666"))
        return
    # the line itself takes real values on a log axis; its label does not (see
    # _end_tag), so it is placed by hand in paper units
    fig.add_hline(y=y, line_dash="dot", line_color="#8d93a3", line_width=1.2)
    l_lo, l_hi = log_bounds
    frac = (math.log10(y) - l_lo) / (l_hi - l_lo)
    if -0.02 <= frac <= 1.02:
        below = frac > 0.88                   # too close to the top: label underneath
        fig.add_annotation(xref="paper", x=0.004, yref="paper", y=frac, text=text, showarrow=False,
                           xanchor="left", yanchor="top" if below else "bottom",
                           yshift=-3 if below else 3, font=dict(size=10, color="#666"))


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


def _spread_tags(ys_px: list[float], plot_px: float = 350.0, tag_px: float = 21.0,
                 off: float = 8.0, gap: float = 2.0) -> list[float]:
    """Paper-fraction heights for a column of end-tags (value labels at the end
    of a line) whose lines end at the given plot-pixel heights.

    Each tag sits just above its own line; wherever two would overlap they are
    relaxed apart (half each), and all stay inside the plot. A tag is ≈21px
    tall and the main plot area ≈371px (the 470px figure less margins, the
    range slider and the date axis); 350px is assumed so the pitch errs on the
    wide side. Paper coordinates dodge the log-axis annotation quirk.
    """
    pitch, lo_lim, hi_lim = tag_px + gap, tag_px / 2 + 1.0, plot_px - tag_px / 2 - 1.0
    order = sorted(range(len(ys_px)), key=lambda i: ys_px[i])
    pos = [min(max(ys_px[i] + off + tag_px / 2, lo_lim), hi_lim) for i in order]
    for _ in range(10):                          # relax overlapping neighbours apart, half each
        for j in range(1, len(pos)):
            over = pos[j - 1] + pitch - pos[j]
            if over > 0:
                pos[j - 1] -= over / 2
                pos[j] += over / 2
        pos = [min(max(p, lo_lim), hi_lim) for p in pos]
    out = [0.0] * len(ys_px)
    for i, p in zip(order, pos):
        out[i] = p / plot_px
    return out


# ── the Volatility Indices tab: every index on one chart ─────────────────────
# The same reading (E, V, RV, T) for every race is drawn on one scale, so one
# set of controls — zoom, reading, scale — serves all three, and the legend is
# the set of switches: an unticked index leaves the chart and the download. The
# quote table and the readout keep every index, so the races stay comparable
# whatever is plotted.
def render_indices_panel() -> None:
    data = {key: load_market(key) for key in MARKETS}
    ready = [k for k in MARKETS if data[k] is not None]
    if not ready:
        st.info("The CoBOE indices are bootstrapping — this tab appears once "
                "their data lands in the repo.")
        return
    tick_fmt = "%Y-%m-%d T: %H:%M:%S"

    # ── quote table: one row per index ────────────────────────────────────────
    live = [bool(data[k][4].get("has_live_intraday")) for k in ready]
    chg_label = "Intraday Change" if all(live) else "1D Change" if not any(live) else "Change"
    rows = []
    for k in ready:
        ix, S = MARKETS[k].index_name, data[k][4]
        cls = "up" if S["change"] >= 0 else "down"
        rows.append(
            "<tr>"
            f"<td class='l ix'><span class='lg-line' style='background:{IX_COLORS[k]}'></span>{ix}</td>"
            f"<td class='big {cls}' title='Latest {ix}-E level (0–100 N-invariant Shannon dispersion scale) as of Last Updated'>{S['last_value']:.2f}</td>"
            f"<td class='chg {cls}' title='Change vs. prior completed NY day close ({S['prev_date']})'>{S['change']:+.2f} ({S['change_pct']:+.2f}%)</td>"
            f"<td>{S['open']:.2f}</td><td>{S['high']:.2f}</td><td>{S['low']:.2f}</td><td>{S['prev_value']:.2f}</td>"
            f"<td>{pd.Timestamp(S['last_tick']).strftime(tick_fmt)}</td>"
            "</tr>")
    pending = [MARKETS[k].index_name for k in MARKETS if data[k] is None]
    pending_note = (f'<div class="readout-note">{", ".join(pending)} is bootstrapping — '
                    f'it joins this tab once its data lands in the repo.</div>' if pending else "")
    tickers = " · ".join(MARKETS[k].index_name for k in ready)
    st.markdown(
        f"""
<div class="h2-name">CoBOE Volatility Indices<span class="tkr">{tickers}</span></div>
<table class="ix-tbl quote-tbl">
<thead><tr>
  <th class="l">Index</th>
  <th title="Latest E level of each index, as of Last Updated">Last Price</th>
  <th title="Change vs. prior completed NY day close; intraday once today's hours are in">{chg_label}</th>
  <th>Open</th><th>High</th><th>Low</th><th>Prev Close</th><th>Last Updated</th>
</tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
{pending_note}
""",
        unsafe_allow_html=True,
    )

    # controls: zoom … scale on one row, then reading · legend · download (as on
    # the Standoff tab — a legend sharing a row with the scale pills runs under them)
    zw1, zw2, zw3 = st.columns([0.55, 6.5, 1.4], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
    with zw2:
        zoom_choice = st.radio("Zoom", ZOOMS, index=7, horizontal=True,
                               key="zoom_vix", label_visibility="collapsed")
    with zw3:
        scale_choice = st.radio("Scale", ["Linear", "Log"], index=0,
                                horizontal=True, key="scale_vix",
                                label_visibility="collapsed")

    # chart header row: reading | volume key | one legend switch per index | download
    c_read, c_vol, *c_ix, c_dl = st.columns([3.1, 0.95] + [1.0] * len(MARKETS) + [1.0],
                                            gap="small", vertical_alignment="center")
    with c_read:
        variant_label = st.selectbox("Reading", list(VARIANTS), index=0, key="variant_vix",
                                     label_visibility="collapsed")
        suffix, hourly_ok = VARIANTS[variant_label]
        variant_name = variant_label.split(" ·")[0]
    with c_vol:
        st.markdown(
            '<div class="chart-legend"><span class="lg"><span class="lg-bar"></span>Volume ($)</span></div>',
            unsafe_allow_html=True,
        )
    for col, key in zip(c_ix, MARKETS):
        with col:
            st.checkbox(MARKETS[key].index_name, value=True, key=f"show_{key}")
    shown = [k for k in MARKETS if st.session_state[f"show_{k}"] and data[k] is not None]
    if not shown:
        st.info("Every index is switched off — tick one in the legend to draw it.")
        return

    # one window for the whole chart. Intraday bars need an hourly series from
    # every plotted index (only E and V have one), so that lines and volume share
    # one frequency; otherwise each index's daily series stands in, as before.
    intraday = (zoom_choice in ("1D", "5D") and hourly_ok
                and all(not data[k][1].empty for k in shown))
    cut = {k: window(data[k][:4], MARKETS[k].index_name, zoom_choice,
                     f"{MARKETS[k].index_name}_{suffix}", intraday)
           for k in shown}
    series = {k: v[0] for k, v in cut.items()}
    vol_parts = pd.concat({MARKETS[k].index_name: v[1] for k, v in cut.items()}, axis=1)
    vol = vol_parts.sum(axis=1)                 # pooled risk dollars of the plotted races
    x0 = min(v[2] for v in cut.values())
    x1 = max(v[3] for v in cut.values())
    freq = "h" if intraday else "D"

    with c_dl:
        stems = "-".join(MARKETS[k].index_name.removesuffix("VIX") for k in shown)
        export = pd.concat({f"{MARKETS[k].index_name}-{suffix}": s for k, s in series.items()},
                           axis=1)
        st.download_button(
            "Download ↓", key="dl_vix", data=export.to_csv(),
            file_name=f"{stems}_{variant_name}_{zoom_choice}.csv", mime="text/csv",
        )

    # chart
    vals = pd.concat(series.values()).dropna()
    if vals.empty:
        st.info(f"No {variant_name} observations in the selected {zoom_choice} window.")
        return
    is_tempo = suffix.startswith("T")
    val_sfx = "×" if is_tempo else ""
    log_scale = scale_choice == "Log"
    bar_ms = (3600 * 1000 if freq == "h" else 86400 * 1000) * 0.62
    vol_cap = max(float(vol.quantile(0.98)) if len(vol) else 1.0, 1.0)

    # the y range is explicit in both modes, so the value tags can be placed on
    # it. Log: an explicit range and ticks (plotly's log autorange misbehaves
    # with overlaid axes, and one startup value would flatten the chart).
    # Linear: fitted to the plotted lines with headroom for the tags — a
    # 0-based axis would squash readings a few points apart into one band.
    log_bounds = None
    if log_scale:
        y1_extra, y2_extra, l_lo, l_hi = _log_axis(list(series.values()), vol)
        log_bounds = (l_lo, l_hi)
    else:
        # a tempo reading always keeps the 1.0× schedule line in view, with
        # room beneath it for the line's own label
        y_lo, y_hi = (min(float(vals.min()), 1.0) if is_tempo else float(vals.min())), float(vals.max())
        span = max(y_hi - y_lo, 0.02 * max(abs(y_hi), 1.0))
        y_lo, y_hi = y_lo - (0.12 if is_tempo else 0.05) * span, y_hi + 0.16 * span
        y1_extra, y2_extra = {"range": [y_lo, y_hi]}, {}   # volume range: see yaxis2

    # one pooled bar per period; its hover shows each plotted race's share
    vol_hover = "$%{y:,.0f} traded<extra></extra>" if len(shown) == 1 else (
        "$%{y:,.0f} pooled"
        + "".join(f"<br>{ix} $%{{customdata[{i}]:,.0f}}"
                  for i, ix in enumerate(vol_parts.columns))
        + "<extra></extra>")
    fig = go.Figure()
    fig.add_bar(
        x=vol.index, y=vol.values, name="Volume ($)",
        marker_color=VOL_BAR, marker_opacity=0.5,
        width=bar_ms, yaxis="y2",
        customdata=vol_parts.fillna(0.0).to_numpy(),
        hovertemplate=vol_hover,
    )
    for k, s in series.items():
        ix, color = MARKETS[k].index_name, IX_COLORS[k]
        fig.add_scatter(
            x=s.index, y=s.values, name=f"{ix}-{suffix}",
            mode="lines+markers" if len(s) < 3 else "lines",
            marker=dict(size=5, color=color),
            line=dict(color=color, width=2), connectgaps=True,
            fill="tozeroy" if (len(shown) == 1 and not log_scale) else None,
            fillcolor=_rgba(color, 0.05),
            hovertemplate=f"{ix}-{suffix} %{{y:.2f}}{val_sfx}<extra></extra>",
        )
    if is_tempo:
        _ref_line(fig, 1.0, "1.0× steady-state pace", log_bounds)

    # value tags at the end of every line, spread so no two overlap
    PLOT_PX = 350.0

    def up_px(v: float) -> float:                # height up the axis, in plot pixels
        if log_scale:
            return (math.log10(v) - log_bounds[0]) / (log_bounds[1] - log_bounds[0]) * PLOT_PX
        return (v - y_lo) / (y_hi - y_lo) * PLOT_PX

    tags = [(s.index[-1], float(s.iloc[-1]), IX_COLORS[k], f"{float(s.iloc[-1]):.2f}{val_sfx}")
            for k, s in series.items() if len(s)]
    tag_y = _spread_tags([up_px(t[1]) for t in tags])
    for (tx, _, color, txt), y in zip(tags, tag_y):
        # a daily line ends a day short of the axis, so its tag tucks in to the
        # left of the last point; an intraday line usually has room to its right
        room_right = (x1 - tx) > 0.2 * (x1 - x0)
        fig.add_annotation(x=tx, y=y, xref="x", yref="paper", text=txt, showarrow=False,
                           bgcolor=color, font=dict(color="#fff", size=11), borderpad=3,
                           xanchor="left" if room_right else "right",
                           xshift=14 if room_right else -14)
    # the wordmark sits top-right, unless the tag stack is there too (lines that
    # end near the top of the range): then it drops just below the tags
    wm_y = 0.93 if not tag_y or min(tag_y) <= 0.78 else min(tag_y) - 0.13
    fig.add_annotation(
        x=0.985, xref="paper", y=wm_y, yref="paper", text="CoBOE",
        showarrow=False,
        font=dict(size=34, color="#DEDEDE", family="Source Sans 3, sans-serif"),
        xanchor="right",
    )
    fig.update_xaxes(
        range=[x0, x1],
        showgrid=False, linecolor="#ccc", tickfont=dict(size=11, color="#666"),
        tickformatstops=[
            dict(dtickrange=[None, 172800000], value="%H:%M"),
            dict(dtickrange=[172800000, 7776000000], value="%b %d"),
            dict(dtickrange=[7776000000, 31536000000000], value="%b %Y"),
            dict(dtickrange=[31536000000000, None], value="%Y"),
        ],
        rangeslider=dict(
            visible=(freq == "D"), bgcolor=SLIDER_BG, bordercolor=SLIDER_BORDER,
            thickness=0.085,
        ),
    )
    fig.update_layout(
        yaxis=dict(
            side="right", gridcolor=GRID, zeroline=False,
            tickfont=dict(size=11, color="#666"),
            ticklabelposition="inside",
            type="log" if log_scale else "linear", **y1_extra,
        ),
        yaxis2=dict(overlaying="y", side="left", showgrid=False, showline=False,
                    showticklabels=False,
                    type="log" if log_scale else "linear",
                    **({"range": [0, vol_cap * 4.5]} if not log_scale else {}),
                    **y2_extra),
    )
    fig.update_layout(
        height=470, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        hovermode="x unified", bargap=0, showlegend=False,
        dragmode="zoom",
    )
    st.plotly_chart(fig, config={"displayModeBar": False, "responsive": True},
                    width="stretch")

    # ── readout: one column per index ─────────────────────────────────────────
    def eff(k: str) -> tuple[float, float]:
        """(¹D effective field, ²D effective contenders), as the stats file
        reports them or from the raw readings."""
        S, ix = data[k][4], MARKETS[k].index_name
        return (S.get("eff_field", float(np.exp(S["entropy_bits"] * np.log(2.0)))),
                S.get("eff_contenders", 1.0 / max(1.0 - S[f"{ix}_V"] / 100.0, 1e-9)))

    def tempo(k: str, span: str) -> str:
        v = data[k][4].get(f"{MARKETS[k].index_name}_{span}")
        return "—" if v is None else f"{v:.2f}×"

    def stat(k: str, name: str) -> str:
        return f"{data[k][4][name]:.2f}"

    reading_rows = [
        ("E · Shannon dispersion", lambda k: stat(k, "last_value")),
        ("V · Gini–Simpson (L2)", lambda k: stat(k, f"{MARKETS[k].index_name}_V")),
        ("RV30 · 30d Fisher–Rao", lambda k: stat(k, f"{MARKETS[k].index_name}_RV30")),
        ("RV7 · 7d Fisher–Rao", lambda k: stat(k, f"{MARKETS[k].index_name}_RV7")),
        ("T30 · 30d info tempo", lambda k: tempo(k, "T30")),
        ("T7 · 7d info tempo", lambda k: tempo(k, "T7")),
        ("Entropy (bits)", lambda k: stat(k, "entropy_bits")),
        ("Effective field ¹D · contenders ²D", lambda k: "{:.1f} · {:.1f}".format(*eff(k))),
        ("52 Week High", lambda k: stat(k, "w52_high")),
        ("52 Week Low", lambda k: stat(k, "w52_low")),
        ("All-Time High", lambda k: stat(k, "all_high")),
        ("All-Time Low", lambda k: stat(k, "all_low")),
        ("Candidates priced", lambda k: f"{data[k][4]['n_priced']:g}"),
    ]
    body = "".join(
        f"<tr><td class='l'>{label}</td>" + "".join(f"<td>{cell(k)}</td>" for k in ready) + "</tr>"
        for label, cell in reading_rows)
    head = "".join(
        f"<th title='{MARKETS[k].event_title}'>"
        f"<span class='lg-line' style='background:{IX_COLORS[k]}'></span>{MARKETS[k].index_name}</th>"
        for k in ready)

    notes = []
    for k in ready:
        ix, m, S = MARKETS[k].index_name, MARKETS[k], data[k][4]
        daily_note = (f"completed daily series through {S['last_date']} · live quote {S['live_date']}"
                      if S.get("has_live_intraday")
                      else f"completed daily series through {S['last_date']}")
        pace = (S.get("implied_bits_day"), S.get("realized_bits_day_30"),
                S.get("days_to_resolution"))
        pace_line = ("<div>information pace: implied {0:.4f} vs. 30d realized {1:.4f} "
                     "bits/day · {2:,} days to resolution</div>".format(*pace)
                     if None not in pace else "")
        notes.append(
            f"<div><div><b>{ix}</b> · {daily_note} · last tick "
            f"{pd.Timestamp(S['last_tick']).strftime(tick_fmt)} ET</div>{pace_line}"
            f"<div>{S['n_trades_total']:,} trades across {S['n_candidates']} candidate "
            f"contracts</div><div>{m.resolution_note}</div></div>")
    st.markdown(
        f"""
<div class="readout-title">Volatility Index Readout</div>
<table class="ix-tbl readout-tbl">
<thead><tr><th class="l">Reading</th>{head}</tr></thead>
<tbody>{body}</tbody>
</table>
<div class="readout-cols">{"".join(notes)}</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="fine">
The CoBOE Volatility Indices ({RACE_FAMILY}) measure the uncertainty priced
into those races. Where the CBOE VIX aggregates a strip of SPX options into
30-day implied volatility, each index aggregates the full field of its race's
candidate contracts into model-free information-theoretic readings on a
denoised, closed probability simplex (closing-window bid-ask midpoints/VWAP,
Power devigging for overround, and explicit unlisted residual mass for
underround), each prefixed with its index's name ({E_NAMES}, &hellip;):
-E, 100&thinsp;&middot;&thinsp;(1&minus;e<sup>&minus;H(p&#770;)</sup>), an
N-invariant Shannon dispersion scale (0&ndash;100, paired with raw entropy
H in bits and effective field size <sup>1</sup>D&nbsp;=&nbsp;e<sup>H</sup>);
-V, 100&thinsp;&middot;&thinsp;(1&minus;&Sigma;&nbsp;p&#770;<sub>i</sub><sup>2</sup>)
= 100&thinsp;&middot;&thinsp;&Sigma;&nbsp;p&#770;<sub>i</sub>(1&minus;p&#770;<sub>i</sub>),
the Gini&ndash;Simpson / L2 martingale variance budget still on the table;
-RV30/-RV7, annualized EWMA Fisher&ndash;Rao geodesic simplex velocities in
radians/&radic;year over 30- and 7-day spans; and -T30/-T7, Information Tempo
(realized EWMA bits/day divided by steady-state implied bits/day H/(T&minus;t),
where 1.0&times; is exact martingale schedule pace). Every index is computed
the same way, so the three readings of a kind are directly comparable across
the races. Daily bars reflect completed 24-hour America/New_York calendar
days; 1D/5D charts and the quote table extend live through the latest tick.
Volume bars pool the races on the chart: symmetric minority-side risk dollars
traded, min(p,&thinsp;1&minus;p)&thinsp;&middot;&thinsp;count, which preserves
YES/NO symmetry while filtering sub-penny longshot contract churn (hover a
bar for each race's share). {ORDINAL_LINE} &mdash; more races to come. CoBOE
is an affectionate tribute to Cboe Global Markets and to Conrad; it is not
affiliated with, endorsed by, or in any way aware of Cboe Global Markets, any
prediction market, or any candidate. Nothing here is investment advice.
</div>
""",
        unsafe_allow_html=True,
    )


RACE_TEXT = {
    "d28vix": "the race for the 2028 Democratic nomination",
    "r28vix": "the race for the 2028 Republican nomination",
    "g28vix": "who wins the presidency itself — across every party's field "
              "of candidate contracts, Democrats, Republicans and independents "
              "alike",
}


def _family_sentences() -> tuple[str, str]:
    """(each index and the race it prices, birth order) for the fine print:
    built from the registry, so a fourth race needs no copy edit here."""
    def clause(key: str) -> str:
        m = MARKETS[key]
        return f"{m.index_name}, the VIX of {m.event_title.lower()} &mdash; {RACE_TEXT[key]}"

    clauses = [clause(k) for k in MARKETS]
    family = "; and ".join(["; ".join(clauses[:-1]), clauses[-1]]) if len(clauses) > 1 else clauses[0]
    names = [MARKETS[k].index_name for k in MARKETS]
    return family, "In birth order " + ", ".join(names[:-1]) + " and " + names[-1]


RACE_FAMILY, ORDINAL_LINE = _family_sentences()
E_NAMES = ", ".join(f"{MARKETS[k].index_name}-E" for k in MARKETS)


# ── cross-market panel (Party vs. Primary decomposition & Electability) ──────
CM_ZOOMS = ["1m", "3m", "6m", "YTD", "1y", "All"]


def _elect_table_html(rows: list[dict], party: str, heading: str) -> str:
    sub = [r for r in rows if r["party"] == party]
    body = []
    for r in sub:
        cond = f"{r['p_win_given_nom']:.1f}%" if r["p_win_given_nom"] is not None else "—"
        body.append(
            f"<tr>"
            f"<td>{r['candidate']}</td>"
            f"<td class='num'>{r['p_primary']:.1f}%</td>"
            f"<td class='num'>{r['p_general']:.1f}%</td>"
            f"<td class='num hi'>{cond}</td>"
            f"</tr>"
        )
    return (
        f"<div>"
        f"<div class='readout-title' style='font-size:14px;margin-top:0'>{heading}</div>"
        f"<table class='elect-tbl'>"
        f"<thead><tr><th>Candidate</th><th class='num'>Primary odds</th>"
        f"<th class='num'>General-election odds</th><th class='num'>Wins if nominated</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody>"
        f"</table></div>"
    )


def render_crossmarket_panel() -> None:
    data = load_crossmarket()
    if data is None:
        st.info("Cross-market indices are pending — run `python -m pipeline.crossmarket` "
                "once all three markets are bootstrapped.")
        return
    df, S = data
    last_date = df.index[-1]

    chg_cls = "qcard-down" if S["H_2party_change"] < 0 else "qcard-up"
    st.markdown(
        f"""
<div class="h2-name">CoBOE Cross-Market Indices<span class="tkr">X28</span></div>
<div class="quote-strip">
  <div class="qcard qcard-last" title="How close the general election is to a dead-even two-party toss-up: 0 when one party is a lock, 1 at exactly 50/50. It is not the total uncertainty about the presidency — that also includes which nominee wins.">
    <div class="ql">Toss-up-ness (H₂):</div>
    <div class="qv">{S['H_2party']:.3f} b</div>
  </div>
  <div class="qcard {chg_cls}" title="1-day change vs. prior completed NY day ({S['prev_date']})">
    <div class="ql">1D Change:</div>
    <div class="qv">{S['H_2party_change']:+.3f} ({S['H_2party_change_pct']:+.2f}%)</div>
  </div>
  <div class="qstats">
    <div class="qrow">
      <div>Party Share of Total: <b>{S['party_share_pct']:.1f}%</b></div>
      <div>Dem Two-Party Share: <b>{S['dem_share_2p']:.1f}%</b></div>
      <div>GOP Electability Divergence: <b>{S['elect_kl_rep']:.4f} b</b></div>
      <div>Dem Electability Divergence: <b>{S['elect_kl_dem']:.4f} b</b></div>
    </div>
    <div class="qlast">Completed Daily Series Through: <b>{S['last_date']}</b> &middot; {S['n_days']} common days &middot; {S['n_dem_overlap']} Dem / {S['n_rep_overlap']} Rep overlap</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # controls: zoom … scale on one row, then variant · legend · download (as on
    # the Standoff tab — a legend sharing a row with the scale pills runs under them)
    zw1, zw2, zw3 = st.columns([0.55, 6.5, 1.4], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
    with zw2:
        zoom_choice = st.radio("Zoom", CM_ZOOMS, index=5, horizontal=True,
                               key="zoom_crossmarket", label_visibility="collapsed")
    with zw3:
        scale_choice = st.radio("Scale", ["Linear", "Log"], index=0, horizontal=True,
                                key="scale_crossmarket", label_visibility="collapsed")

    cm_variants = {
        "G28-SPLIT · Party vs. Primary entropy decomposition (bits)": "split",
        "G28-PARTY · Two-party toss-up-ness entropy (0–1)": "party",
        "ELECT-KL · Primary/General Electability divergence (GOP vs. Dem, bits)": "elect",
        "TEMPO-ALL · Weighted Repricing Rate": "tempo",
    }

    lw1, lw2, lw3, lw4 = st.columns([4.3, 3.1, 0.3, 1.0], gap="small", vertical_alignment="center")
    with lw1:
        vlabel = st.selectbox("Cross-market index", list(cm_variants), index=0,
                              key="variant_crossmarket", label_visibility="collapsed")
        vmode = cm_variants[vlabel]
        vname = vlabel.split(" ·")[0]

    spans = {"1m": 30, "3m": 91, "6m": 183, "1y": 365}
    if zoom_choice == "YTD":
        start = pd.Timestamp(year=last_date.year, month=1, day=1)
    elif zoom_choice == "All":
        start = df.index[0]
    else:
        start = last_date - pd.Timedelta(days=spans[zoom_choice])
    sub = df.loc[df.index >= start]
    x0, x1 = start, last_date + pd.Timedelta(days=1)

    if vmode == "split":
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{NAVY}"></span>Total Uncertainty</span>'
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>General Election Uncertainty</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Primary Uncertainty</span>'
        )
        export_cols = ["H_total", "H_within", "H_bloc", "H_2party", "party_share_pct"]
    elif vmode == "party":
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Two-Party Toss-up-ness</span>'
            f'<span class="lg"><span class="lg-bar"></span>Volume ($)</span>'
        )
        export_cols = ["H_2party", "dem_share_2p", "p_dem", "p_rep", "p_other"]
    elif vmode == "elect":
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{CRIMSON}"></span>GOP</span>'
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>Dem</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Combined</span>'
        )
        export_cols = ["elect_kl_rep", "elect_kl_dem", "elect_kl_comb"]
    else:
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>Democratic (D28)</span>'
            f'<span class="lg"><span class="lg-line" style="background:{CRIMSON}"></span>Republican (R28)</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>General election (G28)</span>'
        )
        export_cols = [c for c in ("D28VIX_T30", "R28VIX_T30", "G28VIX_T30") if c in sub.columns]

    with lw2:
        st.markdown(f'<div class="chart-legend cm">{legend_html}</div>', unsafe_allow_html=True)
    with lw3:
        pass  # flexible spacer — keeps controls left, download right
    with lw4:
        st.download_button(
            "Download ↓", key="dl_crossmarket",
            data=sub[export_cols].to_csv(),
            file_name=f"{vname}_{zoom_choice}.csv", mime="text/csv",
        )

    if sub.empty:
        st.info(f"No cross-market observations in the selected {zoom_choice} window.")
        return

    log_scale = scale_choice == "Log"
    vol_s = sub["vol_dollars"]
    vol_cap = max(float(vol_s.quantile(0.98)) if len(vol_s) else 1.0, 1.0)
    bar_ms = 86400 * 1000 * 0.62

    # what each line variant plots: column → (hover name, colour, line width)
    spec = {
        "split": (("H_total", "Total Uncertainty", NAVY, 2.2),
                  ("H_within", "Primary Uncertainty (which nominee)", GREEN, 2.0),
                  ("H_bloc", "General Election Uncertainty (which party)", BLUE, 2.0)),
        "elect": (("elect_kl_rep", "GOP", CRIMSON, 2.2),
                  ("elect_kl_dem", "Dem", BLUE, 2.0),
                  ("elect_kl_comb", "Combined (party-weighted)", GREEN, 1.8)),
        "tempo": (("D28VIX_T30", "Democratic primary", BLUE, 2.0),
                  ("R28VIX_T30", "Republican primary", CRIMSON, 2.0),
                  ("G28VIX_T30", "General election", GREEN, 2.0)),
    }[vmode] if vmode != "party" else ()
    series = {col: sub[col].dropna() for col, *_ in spec if col in sub.columns}

    # log mode: an explicit range and ticks (plotly's log autorange misbehaves
    # with overlaid axes, and one startup value would flatten the chart)
    log_bounds = None
    y1_extra, y2_extra = {}, {}
    if log_scale:
        plotted = list(series.values()) if vmode != "party" else [sub["H_2party"].dropna()]
        y1_extra, y2_extra, l_lo, l_hi = _log_axis(plotted, vol_s)
        log_bounds = (l_lo, l_hi)

    fig = go.Figure()
    fig.add_bar(
        x=vol_s.index, y=vol_s.values, name="Volume ($)",
        marker_color=VOL_BAR, marker_opacity=0.4,
        width=bar_ms, yaxis="y2",
        hovertemplate="$%{y:,.0f} traded<extra></extra>",
    )

    if vmode == "party":
        s = sub["H_2party"].dropna()
        dem_pct = sub.loc[s.index, "dem_share_2p"]
        fig.add_scatter(
            x=s.index, y=s.values, name="Two-Party Toss-up-ness", mode="lines",
            line=dict(color=GREEN, width=2.2), connectgaps=True,
            fill="tozeroy" if not log_scale else None,
            fillcolor="rgba(0,135,29,0.05)",
            customdata=np.stack([dem_pct, 100.0 - dem_pct], axis=-1),
            hovertemplate=("Toss-up-ness %{y:.3f} · Dem %{customdata[0]:.1f}% / "
                           "Rep %{customdata[1]:.1f}%<extra></extra>"),
        )
        _ref_line(fig, 1.0, "1.00 · dead-even 50/50", log_bounds)
        _end_tag(fig, s.index[-1], float(s.iloc[-1]), f"{float(s.iloc[-1]):.3f} b", GREEN,
                 log_bounds, yshift=10)
    else:
        unit, fmt = {"split": (" bits", ".3f"), "elect": (" bits", ".4f"),
                     "tempo": ("×", ".2f")}[vmode]
        for col, name, color, w in spec:
            s = series[col]
            fig.add_scatter(
                x=s.index, y=s.values, name=name, mode="lines",
                line=dict(color=color, width=w), connectgaps=True,
                hovertemplate=f"{name}: %{{y:{fmt}}}{unit}<extra></extra>",
            )
        if vmode == "split":
            end_val = float(sub["H_total"].iloc[-1])
            _end_tag(fig, sub.index[-1], end_val, f"{end_val:.2f} b", NAVY, log_bounds, yshift=10)
        if vmode == "tempo":
            _ref_line(fig, 1.0, "1.0× · exactly on schedule", log_bounds)

    fig.add_annotation(
        x=0.985, xref="paper", y=0.93, yref="paper", text="CoBOE",
        showarrow=False,
        font=dict(size=34, color="#DEDEDE", family="Source Sans 3, sans-serif"),
        xanchor="right",
    )
    fig.update_xaxes(
        range=[x0, x1],
        showgrid=False, linecolor="#ccc", tickfont=dict(size=11, color="#666"),
        tickformatstops=[
            dict(dtickrange=[None, 172800000], value="%H:%M"),
            dict(dtickrange=[172800000, 7776000000], value="%b %d"),
            dict(dtickrange=[7776000000, 31536000000000], value="%b %Y"),
            dict(dtickrange=[31536000000000, None], value="%Y"),
        ],
        rangeslider=dict(
            visible=True, bgcolor=SLIDER_BG, bordercolor=SLIDER_BORDER,
            thickness=0.085,
        ),
    )

    fig.update_layout(
        yaxis=dict(
            side="right", gridcolor=GRID, zeroline=False,
            tickfont=dict(size=11, color="#666"),
            ticklabelposition="inside",
            type="log" if log_scale else "linear", **y1_extra,
        ),
        yaxis2=dict(overlaying="y", side="left", showgrid=False, showline=False,
                    showticklabels=False,
                    type="log" if log_scale else "linear",
                    **({"range": [0, vol_cap * 4.5]} if not log_scale else {}),
                    **y2_extra),
        height=470, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        hovermode="x unified", bargap=0, showlegend=False,
        dragmode="zoom",
    )
    st.plotly_chart(fig, config={"displayModeBar": False, "responsive": True},
                    width="stretch")

    d_t30 = f"{S['D28VIX_T30']:.2f}×" if S.get("D28VIX_T30") is not None else "—"
    r_t30 = f"{S['R28VIX_T30']:.2f}×" if S.get("R28VIX_T30") is not None else "—"
    g_t30 = f"{S['G28VIX_T30']:.2f}×" if S.get("G28VIX_T30") is not None else "—"

    st.markdown(
        f"""
<div class="readout-title">Cross-Market Index Readout</div>
<div class="readout-grid">
  <div><span class="rl">Total Uncertainty (G28)</span><b>{S['H_total']:.2f} b</b></div>
  <div><span class="rl">General Election Uncertainty</span><b>{S['H_bloc']:.2f} b</b></div>
  <div><span class="rl">Primary Uncertainty</span><b>{S['H_within']:.2f} b</b></div>
  <div><span class="rl">Two-Party Toss-up-ness (0–1)</span><b>{S['H_2party']:.3f}</b></div>
  <div><span class="rl">GOP Electability Divergence</span><b>{S['elect_kl_rep']:.4f}</b></div>
  <div><span class="rl">Dem Electability Divergence</span><b>{S['elect_kl_dem']:.4f}</b></div>
  <div><span class="rl">Party Share of Total</span><b>{S['party_share_pct']:.1f}%</b></div>
  <div><span class="rl">Dem / Rep Two-Party Share</span><b>{S['dem_share_2p']:.0f}/{S['rep_share_2p']:.0f}</b></div>
  <div><span class="rl">Combined Electability Divergence</span><b>{S['elect_kl_comb']:.4f}</b></div>
  <div><span class="rl">D28 Repricing Rate (30d)</span><b>{d_t30}</b></div>
  <div><span class="rl">R28 Repricing Rate (30d)</span><b>{r_t30}</b></div>
  <div><span class="rl">G28 Repricing Rate (30d)</span><b>{g_t30}</b></div>
</div>
<div class="readout-note">
  <div>Total Uncertainty {S['H_total']:.3f} b = General Election Uncertainty {S['H_bloc']:.3f} b + Primary Uncertainty {S['H_within']:.3f} b, exactly &middot; unlisted G28 residual {S['p_other_pct']:.1f}%</div>
  <div>Primary Uncertainty by party: Dem {S['H_c_dem']:.2f} b &middot; Rep {S['H_c_rep']:.2f} b &middot; completed daily series through {S['last_date']}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    elect_rows = S.get("top_electability") or []
    if elect_rows:
        st.markdown(
            f'<div class="elect-wrap">'
            f'{_elect_table_html(elect_rows, "Dem", "Top 5 Democrats · Implied General-Election Electability")}'
            f'{_elect_table_html(elect_rows, "Rep", "Top 5 Republicans · Implied General-Election Electability")}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="fine">
CoBOE Cross-Market Indices (X28) jointly analyze D28VIX, R28VIX, and G28VIX
over their synchronized completed-day history without adding external data.
Because every named G28VIX candidate maps cleanly to a party primary (plus
the explicit unlisted residual), the exact Chain Rule of Entropy decomposes
total general-election uncertainty into inter-party/bloc uncertainty plus
within-party candidate selection uncertainty: H(Winner) = H(Bloc) +
H(Candidate&thinsp;|&thinsp;Bloc). Electability Divergence computes
D<sub>KL</sub>(p&#770;<sub>G|Party</sub>&thinsp;||&thinsp;p&#770;<sub>Primary</sub>)
in bits — zero if every contender in a party carries identical general-election
win odds, and rising whenever markets price a meaningful electability gap
between primary frontrunners and challengers (the <i>Wins if nominated</i> column
above: implied P(Pres&thinsp;|&thinsp;Nom) = p&#770;<sub>G</sub>/p&#770;<sub>Primary</sub>). Nothing here is investment advice.
</div>
""",
        unsafe_allow_html=True,
    )


# ── Vance–Rubio Standoff panel (the joint of two "will run" decisions) ───────
VRS_ZOOMS = ["1m", "3m", "6m", "YTD", "1y", "All"]
VRS_ORDER = ["a_only", "b_only", "both", "neither"]      # the four questions, in order
VRS_COLORS = {"both": NAVY, "a_only": GREEN, "b_only": BLUE, "neither": "#8D93A3"}
VRS_SHORT = {"both": "Both run", "a_only": "Vance only", "b_only": "Rubio only",
             "neither": "Neither"}


def _pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:.{nd}f}%"


def _pts(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:+.{nd}f} pts"


def _rho(x, nd: int = 3) -> str:
    return "—" if x is None else f"{x:+.{nd}f}"


def _vrs_mosaic(S: dict) -> go.Figure:
    """The 2×2 as a unit square: column widths are Vance's marginal, each
    column is split by Rubio's decision conditional on it — so every cell's
    AREA is its joint probability and the whole square is 100%."""
    M = min(max(S["a"]["p"], 0.005), 0.995)
    o = S["outcomes"]
    split_l = o["both"]["p"] / max(S["a"]["p"], 1e-9)           # P(Rubio runs | Vance runs)
    split_r = o["b_only"]["p"] / max(1.0 - S["a"]["p"], 1e-9)   # P(Rubio runs | Vance doesn't)
    cells = [(0.0, M, 0.0, split_l, "both"), (0.0, M, split_l, 1.0, "a_only"),
             (M, 1.0, 0.0, split_r, "b_only"), (M, 1.0, split_r, 1.0, "neither")]
    fig = go.Figure()
    for x0, x1, y0, y1, k in cells:
        p, lo, hi = o[k]["p"], o[k]["lo"], o[k]["hi"]
        label = VRS_SHORT[k]
        fig.add_scatter(
            x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines",
            line=dict(color="#fff", width=3), fill="toself", fillcolor=VRS_COLORS[k],
            hovertemplate=(f"<b>{label}</b><br>{_pct(p)} · 90% interval "
                           f"{_pct(lo)} – {_pct(hi)}<extra></extra>"),
        )
        big = (x1 - x0) * (y1 - y0) >= 0.15
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2, showarrow=False, align="center",
            text=(f"<b>{label}</b><br>"
                  f"<span style='font-size:{'22px' if big else '15px'};font-weight:600'>{_pct(p)}</span>"
                  + (f"<br><span style='font-size:10px;opacity:.85'>90%: {_pct(lo)} – {_pct(hi)}</span>"
                     if big else "")),
            font=dict(color="#fff", size=12),
        )
    fig.update_xaxes(
        range=[0, 1], tickvals=[M / 2, M + (1 - M) / 2],
        ticktext=[f"Vance runs · {_pct(S['a']['p'], 0)} of the square",
                  f"Vance doesn't · {_pct(1 - S['a']['p'], 0)}"],
        tickfont=dict(size=11.5, color=INK), showgrid=False, zeroline=False,
        showline=False, ticks="",
    )
    fig.update_yaxes(
        range=[0, 1], tickvals=[0.92, 0.08], ticktext=["Rubio doesn't", "Rubio runs"],
        tickfont=dict(size=11.5, color=INK), showgrid=False, zeroline=False,
        showline=False, ticks="",
    )
    fig.update_layout(
        height=310, margin=dict(l=96, r=12, t=10, b=48),
        paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="closest", showlegend=False,
    )
    return fig


def _vrs_sensitivity(sens: pd.DataFrame, S: dict) -> go.Figure:
    """The four outcomes as functions of the dependence ρ at today's
    marginals: the whole Fréchet envelope on one axis, with the estimate, its
    90% interval, independence and every alternative estimator marked. Curves
    are labelled directly (no legend) to keep the small panel uncluttered."""
    fig = go.Figure()
    r, lo, hi = S["rho"], S["rho_lo"], S["rho_hi"]
    fig.add_vrect(x0=lo, x1=hi, fillcolor="rgba(23,33,66,0.10)", line_width=0, layer="below")
    label_side = {"a_only": -1, "b_only": -1, "both": 1, "neither": 1}    # above (+1) / below (−1)
    for k in ("a_only", "b_only", "both", "neither"):
        fig.add_scatter(
            x=sens["rho"], y=100.0 * sens[k], mode="lines", showlegend=False,
            line=dict(color=VRS_COLORS[k], width=2.4 if k == "both" else 1.8),
            hovertemplate=f"{VRS_SHORT[k]}: %{{y:.1f}}% at ρ = %{{x:+.2f}}<extra></extra>",
        )
        y0 = 100.0 * float(sens[k].iloc[0])
        side = label_side[k]
        fig.add_annotation(x=-0.97, y=y0 + side * 2.6, xanchor="left",
                           yanchor="bottom" if side > 0 else "top", showarrow=False,
                           text=f"<b>{VRS_SHORT[k]}</b>", font=dict(size=11, color=VRS_COLORS[k]))
    fig.add_scatter(
        x=[r] * 4, y=[100.0 * S["outcomes"][k]["p"] for k in VRS_ORDER], mode="markers",
        showlegend=False, marker=dict(color=[VRS_COLORS[k] for k in VRS_ORDER], size=9,
                                      line=dict(color="#fff", width=1.5)),
        hovertemplate=f"estimate ρ = {r:+.3f}<br>%{{y:.1f}}%<extra></extra>",
    )
    alts = [a["rho"] for a in S["robustness"][1:] if a["rho"] is not None]
    fig.add_scatter(                                  # rug: alternative estimators
        x=alts, y=[-5.0] * len(alts), mode="markers", hoverinfo="skip", showlegend=False,
        marker=dict(symbol="line-ns", size=11, line=dict(width=1.6), color="#666"),
    )
    fig.add_vline(x=0.0, line_dash="dot", line_color="#8d93a3", line_width=1.2)
    fig.add_vline(x=r, line_color=NAVY, line_width=1.6)
    fig.add_annotation(x=-0.04, y=77, xanchor="right", text="independence", showarrow=False,
                       font=dict(size=10.5, color="#666"))
    fig.add_annotation(x=max(r, hi) + 0.05, y=77, xanchor="left", text=f"estimate {_rho(r)}",
                       showarrow=False, font=dict(size=10.5, color=NAVY_TEXT))
    fig.add_annotation(x=-1.0, y=-11, xanchor="left",
                       text=f"ticks: the {len(alts)} alternative estimators", showarrow=False,
                       font=dict(size=10, color="#999"))
    fig.update_xaxes(range=[-1.03, 1.03], tickvals=[-1, -0.5, 0, 0.5, 1], showgrid=False,
                     zeroline=False, tickfont=dict(size=11, color="#666"),
                     title=dict(text="dependence ρ  (−1: maximally opposed · +1: maximally aligned)",
                                font=dict(size=11, color="#666"), standoff=8))
    fig.update_yaxes(range=[-14, 81], tickvals=[0, 20, 40, 60], ticktext=["0%", "20%", "40%", "60%"],
                     gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#666"))
    fig.update_layout(height=310, margin=dict(l=10, r=14, t=10, b=10),
                      paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="closest", showlegend=False)
    return fig


def _vrs_field(pairs: pd.DataFrame, S: dict) -> go.Figure:
    """Distribution of pairwise dependence across every liquid contract in
    the run event, with the Vance–Rubio pair and the field mean marked."""
    f = S["field"]
    r = S["rho"]
    fig = go.Figure()
    fig.add_vrect(x0=f["lo"], x1=f["hi"], fillcolor=_rgba(GREEN, 0.14), line_width=0, layer="below")
    fig.add_histogram(x=pairs["rho"], xbins=dict(start=-0.6, end=0.6, size=0.04),
                      marker_color=VOL_BAR, marker_line_color="#fff", marker_line_width=0.5,
                      hovertemplate="%{x:+.2f} to %{x2:+.2f}<br>%{y} pairs<extra></extra>")
    fig.add_vline(x=0.0, line_dash="dot", line_color="#8d93a3", line_width=1.2)
    fig.add_vline(x=f["mean"], line_color=GREEN, line_width=2.0)
    fig.add_vline(x=r, line_color=NAVY, line_width=2.6)
    top = float(np.histogram(pairs["rho"], bins=np.arange(-0.6, 0.6001, 0.04))[0].max()) * 1.18
    fig.add_annotation(x=f["mean"], y=top, text=f"field mean {_rho(f['mean'])}", showarrow=True,
                       arrowhead=0, arrowcolor=GREEN, arrowwidth=1.2, ay=-2, ax=-48,
                       font=dict(size=10.5, color=GREEN))
    fig.add_annotation(x=r, y=top, text=f"Vance–Rubio {_rho(r)}", showarrow=True,
                       arrowhead=0, arrowcolor=NAVY, arrowwidth=1.2, ay=-2, ax=52,
                       font=dict(size=10.5, color=NAVY_TEXT, weight=600))
    fig.update_xaxes(range=[-0.6, 0.6], tickvals=[-0.6, -0.3, 0, 0.3, 0.6], showgrid=False,
                     zeroline=False, tickfont=dict(size=11, color="#666"),
                     title=dict(text="pairwise dependence ρ (daily innovations)",
                                font=dict(size=11, color="#666"), standoff=8))
    fig.update_yaxes(range=[0, top * 1.22], gridcolor=GRID, zeroline=False,
                     tickfont=dict(size=11, color="#666"),
                     title=dict(text="pairs of contracts", font=dict(size=11, color="#666")))
    fig.update_layout(height=310, margin=dict(l=10, r=14, t=10, b=10), bargap=0.04,
                      paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="closest")
    return fig


def render_standoff_panel() -> None:
    data = load_standoff()
    if data is None:
        st.info("The Vance–Rubio Standoff is pending — run `python -m pipeline.standoff`.")
        return
    df, pairs, sens, S = data
    A, B = S["a"], S["b"]
    a_s, b_s = A["name"].split()[-1], B["name"].split()[-1]          # "Vance", "Rubio"
    long = {"both": "both run", "a_only": f"{a_s} runs, {b_s} doesn't",
            "b_only": f"{b_s} runs, {a_s} doesn't", "neither": "neither runs"}
    live = bool(S.get("has_live_intraday"))
    chg_label = "Intraday" if live else "1D"
    last_tick = pd.Timestamp(S["last_tick"]).strftime("%b %d, %H:%M ET")
    conf = int(round(100 * S["conf"]))

    # ── the four answers ──────────────────────────────────────────────────────
    cards = []
    for i, k in enumerate(VRS_ORDER, 1):
        o = S["outcomes"][k]
        up = o["change"] >= 0
        cards.append(
            f'<div class="acard" style="--c:{VRS_COLORS[k]}" '
            f'title="P({long[k]}) · 90% interval {_pct(o["lo"])} – {_pct(o["hi"])} · '
            f'independence would give {_pct(o["indep"])}">'
            f'<div class="aq">{i} · {long[k][0].upper() + long[k][1:]}</div>'
            f'<div class="av">{_pct(o["p"])}</div>'
            f'<div class="ar">{conf}% interval {_pct(o["lo"])} – {_pct(o["hi"])}</div>'
            f'<div class="ac {"up" if up else "down"}">{chg_label} {_pts(o["change"])}</div>'
            f'</div>')
    series_note = (f"live through {pd.Timestamp(S['live_date']).strftime('%b %d')}, last tick {last_tick}"
                   f" · completed daily series through {S['last_date']}"
                   if live else f"completed daily series through {S['last_date']}")
    st.markdown(
        f"""
<div class="h2-name">CoBOE Standoff Indices<span class="tkr">VRS</span></div>
<div class="ans-strip">{"".join(cards)}</div>
<div class="ans-meta">
  odds that {a_s} runs: <b>{_pct(A["p"])}</b> <span class="muted">(quote {_pct(A["bid"])} – {_pct(A["ask"])})</span>
  &nbsp;·&nbsp; odds that {b_s} runs: <b>{_pct(B["p"])}</b> <span class="muted">(quote {_pct(B["bid"])} – {_pct(B["ask"])})</span>
  &nbsp;·&nbsp; dependence ρ̂ <b>{_rho(S["rho"])}</b> <span class="muted">({conf}%: {_rho(S["rho_lo"])} to {_rho(S["rho_hi"])})</span>
  &nbsp;·&nbsp; {S["days_to_deadline"]:,} days to the Jan 1, 2028 announcement deadline
  <br><span class="muted">{series_note} · independence alone would put both running at {_pct(S["outcomes"]["both"]["indep"])}; the marginals alone only bound it at {_pct(S["frechet"]["both_lo"])} – {_pct(S["frechet"]["both_hi"])}</span>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── controls: zoom … scale / variant · legend … download ──────────────────
    # (two rows: six tabs' worth of labels leave no room for a single control row)
    last_date = df.index[-1]
    zw1, zw2, zw3 = st.columns([0.55, 6.5, 1.4], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
    with zw2:
        zoom_choice = st.radio("Zoom", VRS_ZOOMS, index=5, horizontal=True,
                               key="zoom_standoff", label_visibility="collapsed")
    with zw3:
        scale_choice = st.radio("Scale", ["Linear", "Log"], index=0, horizontal=True,
                                key="scale_standoff", label_visibility="collapsed")

    vrs_variants = {
        "VRS-OUTCOMES · the four standoff probabilities": "outcomes",
        "VRS-BOTH · Odds both run, with and without the link": "both",
        "VRS-FIELD · Pair dependence ρ, vs. GOP Field mean": "field",
        "VRS-RUN · P(Vance runs) & P(Rubio runs)": "run",
    }
    lw1, lw2, lw3, lw4 = st.columns([2.9, 3.3, 0.5, 1.0], gap="small", vertical_alignment="center")
    with lw1:
        vlabel = st.selectbox("Standoff index", list(vrs_variants), index=0,
                              key="variant_standoff", label_visibility="collapsed")
        vmode = vrs_variants[vlabel]
        vname = vlabel.split(" ·")[0]

    spans = {"1m": 30, "3m": 91, "6m": 183, "1y": 365}
    if zoom_choice == "YTD":
        start = pd.Timestamp(year=last_date.year, month=1, day=1)
    elif zoom_choice == "All":
        # "All" starts where the plotted series begins (ρ̂ needs 180 joint days)
        lead = {"outcomes": "both", "both": "both", "field": "rho", "run": "p_a"}[vmode]
        start = df[lead].first_valid_index()
    else:
        start = last_date - pd.Timedelta(days=spans[zoom_choice])
    sub = df.loc[df.index >= start]
    live_date = pd.Timestamp(S["live_date"]) if live else None
    x_end = live_date if live else last_date
    x0, x1 = start, x_end + pd.Timedelta(days=1)

    def lg(color: str, text: str, dash: bool = False) -> str:
        style = (f"background:repeating-linear-gradient(90deg,{color} 0 4px,transparent 4px 7px)"
                 if dash else f"background:{color}")
        return f'<span class="lg"><span class="lg-line" style="{style}"></span>{text}</span>'

    if vmode == "outcomes":
        legend = "".join(lg(VRS_COLORS[k], VRS_SHORT[k]) for k in VRS_ORDER)
        export_cols = VRS_ORDER + [f"{k}_lo" for k in VRS_ORDER] + [f"{k}_hi" for k in VRS_ORDER] + ["rho"]
    elif vmode == "both":
        legend = (lg(NAVY, "Both run (estimate)") + lg(CRIMSON, "If unlinked")
                  + '<span class="lg"><span class="lg-bar" style="background:#C9CDD6;opacity:1"></span>Range from prices alone</span>')
        export_cols = ["both", "both_lo", "both_hi", "both_indep", "both_frechet_lo", "both_frechet_hi"]
    elif vmode == "field":
        legend = (lg(NAVY, "Vance–Rubio link") + lg("#8d93a3", "No link (0)", dash=True)
                  + lg(GREEN, "GOP field mean", dash=True))
        export_cols = ["rho", "field_rho"]
    else:
        legend = lg(GREEN, f"{a_s} runs") + lg(BLUE, f"{b_s} runs")
        export_cols = ["p_a", "p_b", "a_bid", "a_ask", "b_bid", "b_ask"]

    with lw2:
        st.markdown(f'<div class="chart-legend">{legend}</div>', unsafe_allow_html=True)
    with lw3:
        pass
    with lw4:
        st.download_button("Download ↓", key="dl_standoff",
                           data=sub[export_cols].to_csv(),
                           file_name=f"{vname}_{zoom_choice}.csv", mime="text/csv")

    if sub.empty:
        st.info(f"No standoff observations in the selected {zoom_choice} window.")
        return

    # ── the chart ─────────────────────────────────────────────────────────────
    log_scale = scale_choice == "Log"
    vol_s = sub["vol_dollars"]
    vol_cap = max(float(vol_s.quantile(0.98)) if len(vol_s) else 1.0, 1.0)
    fig = go.Figure()
    fig.add_bar(
        x=vol_s.index, y=vol_s.values, name="Volume ($)",
        marker_color=VOL_BAR, marker_opacity=0.4, width=86400 * 1000 * 0.62, yaxis="y2",
        hovertemplate="Pooled $%{y:,.0f} risk dollars traded<extra></extra>",
    )

    series_vals: list[pd.Series] = []
    o_live = S["outcomes"]                     # the live readings the dashed extensions end at
    line_sfx = "%" if vmode in ("outcomes", "both", "run") else ""
    dec = 1 if line_sfx else 3

    def band(lo: pd.Series, hi: pd.Series, color: str, name: str, alpha: float = 0.16) -> None:
        fig.add_scatter(x=hi.index, y=hi.values, mode="lines", line=dict(width=0),
                        hoverinfo="skip", showlegend=False, name=name)
        fig.add_scatter(x=lo.index, y=lo.values, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor=_rgba(color, alpha), hoverinfo="skip",
                        showlegend=False, name=name)

    tags: list[tuple] = []                   # end-labels, placed after all series exist

    def line(s: pd.Series, name: str, color: str, width: float = 2.2, dash=None,
             tag: bool = False, scale: float = 100.0, live: float = None) -> None:
        fig.add_scatter(
            x=s.index, y=scale * s.values, name=name, mode="lines", connectgaps=True,
            line=dict(color=color, width=width, dash=dash),
            hovertemplate=(f"{name}: %{{y:.{dec}f}}{line_sfx}<extra></extra>" if line_sfx
                           else f"{name}: %{{y:+.3f}}<extra></extra>"),
        )
        series_vals.append(scale * s)
        if s.empty or not np.isfinite(s.iloc[-1]):
            return
        end_x, end_y = s.index[-1], scale * float(s.iloc[-1])
        if live is not None and live_date is not None and np.isfinite(live):
            # dashed extension from the last completed close to the live reading
            fig.add_scatter(x=[end_x, live_date], y=[end_y, scale * live], mode="lines",
                            line=dict(color=color, width=width, dash="dash"),
                            hoverinfo="skip", showlegend=False, name=name)
            series_vals.append(pd.Series([scale * live], index=[live_date]))
            end_x, end_y = live_date, scale * live
        if tag:
            tags.append((end_x, end_y, color,
                         f"{end_y:.{dec}f}{line_sfx}" if line_sfx else f"{end_y:+.3f}"))

    if vmode == "outcomes":
        for k in VRS_ORDER:
            s = sub[k].dropna()
            band(100.0 * sub[f"{k}_lo"], 100.0 * sub[f"{k}_hi"], VRS_COLORS[k], k)
            line(s, VRS_SHORT[k], VRS_COLORS[k], tag=True, live=o_live[k]["p"])
    elif vmode == "both":
        fl = sub["both_frechet_lo"].dropna()
        fh = sub["both_frechet_hi"].dropna()
        fig.add_scatter(x=fh.index, y=100.0 * fh.values, mode="lines", line=dict(width=0),
                        hoverinfo="skip", showlegend=False, name="Frechet")
        fig.add_scatter(x=fl.index, y=100.0 * fl.values, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor="rgba(61,66,81,0.12)", hoverinfo="skip",
                        showlegend=False, name="Frechet")
        series_vals += [100.0 * fl, 100.0 * fh]
        # independence is a red halo UNDER the estimate: where the two coincide
        # it shows as a red edge on both sides of the navy line, where they part
        # it stands alone
        line(sub["both_indep"].dropna(), "If unlinked (independence)", CRIMSON,
             width=5.2, live=o_live["both"]["indep"])
        band(100.0 * sub["both_lo"], 100.0 * sub["both_hi"], NAVY, "band")
        line(sub["both"].dropna(), "Both run (estimate)", NAVY, width=1.9, tag=True, live=o_live["both"]["p"])
    elif vmode == "field":
        band(sub["rho_lo"], sub["rho_hi"], NAVY, "band", alpha=0.09)
        line(sub["field_rho"].dropna(), "GOP field mean ρ̂", GREEN, width=1.8, dash="dash", scale=1.0)
        line(sub["rho"].dropna(), "Vance–Rubio link ρ̂", NAVY, width=2.4, tag=True, scale=1.0)
        fig.add_hline(y=0.0, line_dash="dot", line_color="#8d93a3", line_width=1.2)
    else:
        for col, nm, color in (("a", f"{a_s} runs", GREEN), ("b", f"{b_s} runs", BLUE)):
            # a closing bid–ask exists on only ≈20 of 556 days (thin books), so each one is
            # a vertical range marker: a band would bridge the unquoted weeks in between
            q = sub[[f"p_{col}", f"{col}_bid", f"{col}_ask"]].dropna()
            if len(q):
                qx, qy, qc = [], [], []
                for d, r in q.iterrows():
                    bid, ask = 100.0 * r[f"{col}_bid"], 100.0 * r[f"{col}_ask"]
                    qx += [d, d, None]
                    qy += [bid, ask, None]
                    qc += [[bid, ask]] * 3
                fig.add_scatter(
                    x=qx, y=qy, mode="lines", connectgaps=False, name=f"{nm} closing quote",
                    showlegend=False, line=dict(color=_rgba(color, 0.5), width=5.0), customdata=qc,
                    hovertemplate=(f"{nm} closing quote<br>bid %{{customdata[0]:.1f}}% · "
                                   f"ask %{{customdata[1]:.1f}}%<extra></extra>"),
                )
            line(sub[f"p_{col}"].dropna(), nm, color, tag=True, live=S["a" if col == "a" else "b"]["p"])

    # ── axis ranges: probabilities sit on a 0-based scale sized to the data ───
    all_vals = pd.concat(series_vals) if series_vals else pd.Series(dtype=float)
    if vmode in ("outcomes", "both", "run"):
        y_lo, y_hi = 0.0, max(50.0, float(np.ceil(all_vals.max() * 1.14 / 10.0) * 10.0))
    else:
        pad = max(0.2 * float(all_vals.max() - all_vals.min()), 0.05)
        y_lo, y_hi = min(float(all_vals.min()) - pad, -0.05), max(float(all_vals.max()) + pad, 0.05)

    # a log axis cannot show ρ ≤ 0: fall back to linear before anything is placed
    pos_ok = all((s.dropna() > 0).all() for s in series_vals) if series_vals else False
    log_scale = log_scale and pos_ok
    log_lo = log_hi = None
    y1_extra, y2_extra = {}, {}
    if log_scale:
        y1_extra, y2_extra, log_lo, log_hi = _log_axis(series_vals, vol_s)

    # ── end-labels: a 1-D layout in plot pixels so no two tags ever overlap ───
    # (_spread_tags); tags sit just left of the inside tick-label column rather
    # than covering it
    PLOT_PX = 350.0
    tag_shift = -30.0 if vmode == "field" else -14.0

    def up_px(v: float) -> float:                # height up the axis, in plot pixels
        if log_scale:
            return (np.log10(v) - log_lo) / (log_hi - log_lo) * PLOT_PX
        return (v - y_lo) / (y_hi - y_lo) * PLOT_PX

    for (tx, _, color, txt), c in zip(tags, _spread_tags([up_px(t[1]) for t in tags])):
        fig.add_annotation(x=tx, y=c, xref="x", yref="paper", text=txt, showarrow=False,
                           bgcolor=color, font=dict(color="#fff", size=10.5), borderpad=3,
                           xanchor="right", yanchor="middle", xshift=tag_shift)
    if vmode == "field":
        fig.add_annotation(x=0.004, xref="paper", y=0.0, xanchor="left", yanchor="bottom", yshift=2,
                           text="0 = no link", showarrow=False, bgcolor="rgba(255,255,255,0.85)",
                           font=dict(size=10, color="#666"))

    fig.add_annotation(
        x=0.985, xref="paper", y=0.93, yref="paper", text="CoBOE", showarrow=False,
        font=dict(size=34, color="#DEDEDE", family="Source Sans 3, sans-serif"), xanchor="right",
    )
    fig.update_xaxes(
        range=[x0, x1], showgrid=False, linecolor="#ccc", tickfont=dict(size=11, color="#666"),
        tickformatstops=[
            dict(dtickrange=[None, 172800000], value="%H:%M"),
            dict(dtickrange=[172800000, 7776000000], value="%b %d"),
            dict(dtickrange=[7776000000, 31536000000000], value="%b %Y"),
            dict(dtickrange=[31536000000000, None], value="%Y"),
        ],
        rangeslider=dict(visible=True, bgcolor=SLIDER_BG, bordercolor=SLIDER_BORDER, thickness=0.085),
    )
    if not log_scale:
        y1_extra = {"range": [y_lo, y_hi]}
    fig.update_layout(
        yaxis=dict(side="right", gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#666"),
                   ticklabelposition="inside", type="log" if log_scale else "linear", **y1_extra),
        yaxis2=dict(overlaying="y", side="left", showgrid=False, showline=False, showticklabels=False,
                    type="log" if log_scale else "linear",
                    **({"range": [0, vol_cap * 4.5]} if not log_scale else {}), **y2_extra),
        height=470, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="x unified", bargap=0, showlegend=False,
        dragmode="zoom",
    )
    st.plotly_chart(fig, config={"displayModeBar": False, "responsive": True}, width="stretch")

    # ── readout ───────────────────────────────────────────────────────────────
    o = S["outcomes"]
    f, c = (S.get("field") or {}), S["cond"]
    indep_gap = max(abs(o[k]["p"] - o[k]["indep"]) for k in VRS_ORDER)
    rank = f.get("pair_pct_rank")
    field_line = (f"field check: {f.get('n_members', 0)} live run-contracts, {f.get('n_pairs', 0)} pairs, "
                  f"mean ρ {_rho(f.get('mean'))} ({conf}% {_rho(f.get('lo'))} to {_rho(f.get('hi'))}) · "
                  f"the {a_s}–{b_s} pair ranks at the {rank:.0f}th percentile of the field"
                  if f else "field check: pending")
    st.markdown(
        f"""
<div class="readout-title">Standoff Index Readout</div>
<div class="readout-grid">
  <div><span class="rl">P({a_s} runs) · marginal</span><b>{_pct(A["p"])}</b></div>
  <div><span class="rl">P({b_s} runs) · marginal</span><b>{_pct(B["p"])}</b></div>
  <div><span class="rl">Link between the two (ρ̂)</span><b>{_rho(S["rho"])}</b></div>
  <div><span class="rl">ρ̂ {conf}% interval</span><b>{_rho(S["rho_lo"])} to {_rho(S["rho_hi"])}</b></div>
  <div><span class="rl">Mutual information I({a_s[:1]};{b_s[:1]})</span><b>{S["mi_bits"]:.4f} b</b></div>
  <div><span class="rl">Days to Jan 1, 2028</span><b>{S["days_to_deadline"]:,}</b></div>
  <div><span class="rl">P({b_s} runs | {a_s} runs)</span><b>{_pct(c["b_given_a"])}</b></div>
  <div><span class="rl">P({b_s} runs | {a_s} doesn't)</span><b>{_pct(c["b_given_not_a"])}</b></div>
  <div><span class="rl">P(both) 52 Week High</span><b>{_pct(S["w52"]["both_high"])}</b></div>
  <div><span class="rl">P(both) 52 Week Low</span><b>{_pct(S["w52"]["both_low"])}</b></div>
  <div><span class="rl">Fréchet bounds on P(both)</span><b>{_pct(S["frechet"]["both_lo"])}–{_pct(S["frechet"]["both_hi"])}</b></div>
  <div><span class="rl">Joint history</span><b>{S["n_joint_days"]:,} d</b></div>
</div>
<div class="readout-note">
  <div>independence benchmark: both {_pct(o["both"]["indep"])} · {a_s} only {_pct(o["a_only"]["indep"])} · {b_s} only {_pct(o["b_only"]["indep"])} · neither {_pct(o["neither"]["indep"])} — every answer sits within {_pct(indep_gap)} of it</div>
  <div>{series_note} · ρ̂ from {S["n_joint_days"]:,} daily innovations ({S["n_both_traded"]:,} days with both contracts traded) · joint history since {S["first_date"]}</div>
  <div>{field_line}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── three explanatory charts ──────────────────────────────────────────────
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.markdown(
            f'<div class="vrs-title">The 2×2 today</div>'
            f'<div class="vrs-sub">area = probability · columns: {a_s} · rows: {b_s}</div>',
            unsafe_allow_html=True)
        st.plotly_chart(_vrs_mosaic(S), config={"displayModeBar": False, "responsive": True},
                        width="stretch")
    with c2:
        st.markdown(
            '<div class="vrs-title">What dependence could do</div>'
            f'<div class="vrs-sub">the four answers as functions of ρ at today’s marginals · '
            f'shaded band = {conf}% interval for ρ̂</div>', unsafe_allow_html=True)
        st.plotly_chart(_vrs_sensitivity(sens, S), config={"displayModeBar": False, "responsive": True},
                        width="stretch")
    with c3:
        st.markdown(
            '<div class="vrs-title">Is this pair special?</div>'
            f'<div class="vrs-sub">dependence across all {f.get("n_members", 0)} live contracts in the run event '
            f'({f.get("n_pairs", 0)} pairs) · green band = {conf}% interval for the field mean</div>',
            unsafe_allow_html=True)
        st.plotly_chart(_vrs_field(pairs, S), config={"displayModeBar": False, "responsive": True},
                        width="stretch")

    # ── robustness table ──────────────────────────────────────────────────────
    rows = "".join(
        f"<tr><td class='lbl'>{r['label']}</td>"
        f"<td class='num{' hi' if i == 0 else ''}'>{_rho(r['rho'])}</td>"
        f"<td class='num{' hi' if i == 0 else ''}'>{_pct(r['p_both'])}</td></tr>"
        for i, r in enumerate(S["robustness"]))
    alt_both = [r["p_both"] for r in S["robustness"] if r["p_both"] is not None]
    st.markdown(
        f"""
<div class="readout-title">Robustness · the same joint under every other dependence estimate</div>
<table class="elect-tbl robust-tbl">
<thead><tr><th>Dependence estimator</th><th class="num">ρ̂</th><th class="num">P(both run)</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<div class="readout-note">
  <div>across all {len(alt_both)} estimators P(both run) stays within {_pct(min(alt_both))} – {_pct(max(alt_both))}; dependence moves P(both) by {100 * S["dp_both_per_rho"]:.1f} points per unit of ρ, so the {conf}% interval moves it by about {(S["rho_hi"] - S["rho_lo"]) * 100 * S["dp_both_per_rho"]:.1f} points</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="fine">
CoBOE Standoff Indices (VRS) publish the joint odds of two 2028 run decisions
&mdash; {A["name"]}'s and {B["name"]}'s &mdash; read directly from the Kalshi
contracts &ldquo;{S.get("event_title") or S["event_ticker"]}&rdquo;, which
settle Yes when the candidate announces a Republican presidential campaign
before Jan 1, 2028 (&ldquo;{(S.get("rule") or "").replace("{candidate}", "the candidate")}&rdquo;)
and are independent binaries: more than one can resolve Yes, so each
contract's YES price is that candidate's marginal odds with nothing to devig
(denoised closing-window bid&ndash;ask midpoints, live through the latest
tick). The two marginals alone only bound the joint &mdash; by the
Fr&eacute;chet&ndash;Hoeffding envelope P(both) may lie anywhere from
max(0, P<sub>V</sub> + P<sub>R</sub> &minus; 1) to min(P<sub>V</sub>,
P<sub>R</sub>), here {_pct(S["frechet"]["both_lo"])} to {_pct(S["frechet"]["both_hi"])}
&mdash; so the missing ingredient is dependence, and VRS reads it off the
contracts' own history with no external data. By the martingale product rule P(A&cap;B) = P(A)P(B) +
E[&Sigma; &Delta;M&thinsp;&Delta;N], the joint equals the product of the
marginals plus the expected future co&ndash;movement of the two price paths;
the correlation ρ̂ of the daily innovations on the probit scale (the
tetrachoric correlation of the 2×2 table, estimated over the full joint
history with a seeded circular block bootstrap) is that dependence, and a
Gaussian copula P(A&cap;B) = Φ₂(Φ⁻¹(P<sub>V</sub>), Φ⁻¹(P<sub>R</sub>); ρ̂)
turns the marginals and ρ̂ into the four answers, matching the marginals
exactly and nesting independence (ρ = 0) and both Fr&eacute;chet bounds
(ρ = ±1). Intervals on the four answers combine ρ̂'s interval with each
marginal's quote; ρ̂ = 0 means the market prices the two decisions as
independent, ρ̂ &lt; 0 a standoff (one entry crowds out the other) and
ρ̂ &gt; 0 lockstep. These are thin markets (about three prints a day between
them; closes are carried forward on untraded days), the dependence estimate
measures how the market has priced the pair rather than the candidates'
intentions, and a dependence far from the estimates above would move the
answers as the sensitivity chart shows. CoBOE is an affectionate tribute to
Cboe Global Markets and to Conrad; it is not affiliated with, endorsed by, or
in any way aware of Cboe Global Markets, any prediction market, or any
candidate. Nothing here is investment advice.
</div>
""",
        unsafe_allow_html=True,
    )


# ── Candidate Entropy panel (each candidate's bits, and who moves with whom) ──
CE_ZOOMS = ["3m", "6m", "1y", "All"]
CE_VIEWS = {
    "CE-PATH · a candidate's bits over time": "path",
    "CE-SHARE · the race's suspense, split by candidate": "share",
    "CE-DEP · who moves with whom": "dep",
    "CE-ONE · candidate effects on other candidates": "one",
}
# reading → (daily column, plot scale, suffix, decimals, dotted reference line)
CE_READINGS = {
    "PRES · bits to the presidency": ("bits_pres", 1.0, " b", 2, (1.0, "1 b · an even two-way race")),
    "NOM · bits to the nomination": ("bits_nom", 1.0, " b", 2, (1.0, "1 b · an even two-way race")),
    "GEN|NOM · bits to the general, if nominated": ("bits_gn", 1.0, " b", 2, (1.0, "1 b · an even two-way race")),
    "CARRIED · suspense carried (presidency)": ("carried_pres", 1.0, " b", 3, None),
    "CARRIED-NOM · suspense carried (nomination)": ("carried_nom", 1.0, " b", 3, None),
    "P(pres) · odds of the presidency": ("p_pres", 100.0, "%", 1, (50.0, "50% · a coin flip")),
    "P(nom) · odds of the nomination": ("p_nom", 100.0, "%", 1, (50.0, "50% · a coin flip")),
    "P(pres | nom) · odds of the general, if nominated": ("q", 100.0, "%", 1, (50.0, "50% · a coin flip")),
}
CE_GROUPS = {"D": "Democratic primary", "R": "Republican primary", "G": "General election",
             "X": "Across parties"}
CE_GROUP_SHORT = {"D": "Dem primary", "R": "GOP primary", "G": "General election", "X": "Across parties"}
CE_RACE_KEY = {"D": "d28vix", "R": "r28vix", "G": "g28vix"}
CE_MAX_CANDS = 16                    # CE-PATH's candidate list is capped here
CE_TAG_MAX = 6                       # … and value tags are shown up to here
CE_REST, CE_OTHER = "__rest__", "__other__"
CE_REST_LABEL, CE_OTHER_LABEL = "Everyone else on the board", "Unlisted"
CE_REST_COLOR, CE_OTHER_COLOR = "#9aa3b2", "#d5d9e0"
# the sign colours of a link, the page's own: red negative (a rival), green
# positive (an ally) — not the parties' blue and crimson, which in the
# Across-parties grid would read as Democrat and Republican
CE_NO_LINK = "#8d93a3"                     # a link with no direction worth naming
CE_LINK_MIN = 0.02                     # a direct link inside ±this is neither an ally nor a rival
CE_RIVAL, CE_ALLY = RED_TEXT, GREEN


def _shades(hex_color: str, n: int) -> list[str]:
    """n line colours in one hue family (a party's), the given colour first.

    Lightness walks a low-discrepancy sequence over two bands that stay legible
    on white (skipping the brand colour's own), with a three-way hue and
    saturation cycle on top, so the first few sit far apart and later ones
    fill in between.
    """
    h0 = colorsys.rgb_to_hls(*(int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)))[0]
    out = [hex_color]
    for i in range(1, n):
        f = (i * 0.6180339887498949) % 1.0
        l = 0.26 + 0.16 * f / 0.5 if f < 0.5 else 0.53 + 0.13 * (f - 0.5) / 0.5
        h = (h0 + (-0.06, 0.06, -0.12)[i % 3]) % 1.0
        s = (0.78, 0.62, 0.70)[i % 3]
        out.append("#%02x%02x%02x" % tuple(int(round(255.0 * v))
                                           for v in colorsys.hls_to_rgb(h, l, s)))
    return out


def _ink_for(hex_color: str) -> str:
    """Text colour for a tag on this background: white on dark, navy on light."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    return "#fff" if 0.299 * r + 0.587 * g + 0.114 * b < 0.6 else NAVY


def _ce_short(name: str) -> str:
    """'Gavin Newsom' → 'Newsom'; 'Donald J. Trump Jr.' → 'Trump Jr.'."""
    parts = name.split()
    return (" ".join(parts[-2:]) if len(parts) > 1 and parts[-1] in {"Jr.", "Sr.", "II", "III", "IV"}
            else parts[-1])


def _ce_pair_label(a: str, b: str) -> str:
    return f"{_ce_short(a)} × {_ce_short(b)}"


def _ce_time_axes(fig: go.Figure, x0, x1, height: int = 470, wm_y: float = 0.93,
                  wm_color: str = "#DEDEDE") -> None:
    """The chart tab's date axis, range slider and canvas, for a CE time chart."""
    fig.update_xaxes(
        range=[x0, x1],
        showgrid=False, linecolor="#ccc", tickfont=dict(size=11, color="#666"),
        tickformatstops=[
            dict(dtickrange=[None, 172800000], value="%H:%M"),
            dict(dtickrange=[172800000, 7776000000], value="%b %d"),
            dict(dtickrange=[7776000000, 31536000000000], value="%b %Y"),
            dict(dtickrange=[31536000000000, None], value="%Y"),
        ],
        rangeslider=dict(visible=True, bgcolor=SLIDER_BG, bordercolor=SLIDER_BORDER, thickness=0.085),
    )
    fig.add_annotation(
        x=0.985, xref="paper", y=wm_y, yref="paper", text="CoBOE", showarrow=False,
        font=dict(size=34, color=wm_color, family="Source Sans 3, sans-serif"), xanchor="right",
    )
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="x unified", bargap=0, showlegend=False,
        dragmode="zoom",
    )


def _ce_vol_bars(fig: go.Figure, vol_s: pd.Series, hover: str, opacity: float = 0.4) -> None:
    fig.add_bar(
        x=vol_s.index, y=vol_s.values, name="Volume ($)",
        marker_color=VOL_BAR, marker_opacity=opacity, width=86400 * 1000 * 0.62, yaxis="y2",
        hovertemplate=hover,
    )


def _ce_path_chart(W: dict, cands: list[str], colors: dict, col: str, scale: float, suffix: str,
                   dec: int, ref, start, x1, vol_s: pd.Series, log_scale: bool
                   ) -> tuple[go.Figure, list[tuple[str, pd.Series]]]:
    """CE-PATH: one line per candidate. Returns (figure, plotted series)."""
    fig = go.Figure()
    _ce_vol_bars(fig, vol_s.loc[vol_s.index >= start], "Pooled $%{y:,.0f} traded<extra></extra>")
    series: list[tuple[str, pd.Series]] = []
    for c in cands:
        if c not in W[col].columns:
            continue
        s = W[col][c].dropna()
        s = s.loc[s.index >= start]
        if s.empty:
            continue
        fig.add_scatter(
            x=s.index, y=scale * s.values, name=c, mode="lines",
            connectgaps=col != "q",               # an unpublished odds is a gap, not a bridge
            line=dict(color=colors[c], width=2.0),
            hovertemplate=f"{c}: %{{y:.{dec}f}}{suffix}<extra></extra>",
        )
        series.append((c, s))

    vals = pd.concat([scale * s for _, s in series]) if series else pd.Series(dtype=float)
    zero_based = not col.startswith("bits")       # odds and carried suspense start at zero
    vol_cap = max(float(vol_s.quantile(0.98)) if len(vol_s) else 1.0, 1.0)
    log_bounds = None
    y1_extra, y2_extra = {}, {"range": [0, vol_cap * 4.5]}
    pos_ok = bool(len(vals)) and bool((vals > 0).all())
    if log_scale and pos_ok:
        y1_extra, y2_extra, l_lo, l_hi = _log_axis([scale * s for _, s in series], vol_s)
        log_bounds = (l_lo, l_hi)
    else:
        vmin, vmax = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 1.0)
        span = max(vmax - vmin, 10.0 if suffix == "%" else 0.5)
        if zero_based:
            y_lo, y_hi = 0.0, max(vmax * 1.18, 50.0 if suffix == "%" else 0.1)
        else:                                      # bits: fitted, with headroom for the tags
            y_lo, y_hi = vmin - 0.05 * span, vmax + 0.16 * span
        y1_extra = {"range": [y_lo, y_hi]}
    if ref is not None:
        _ref_line(fig, ref[0], ref[1], log_bounds)

    # value tags: a 1-D layout in plot pixels so no two tags overlap
    PLOT_PX = 350.0

    def up_px(v: float) -> float:
        if log_bounds:
            return (np.log10(v) - log_bounds[0]) / (log_bounds[1] - log_bounds[0]) * PLOT_PX
        return (v - y1_extra["range"][0]) / (y1_extra["range"][1] - y1_extra["range"][0]) * PLOT_PX

    if 0 < len(series) <= CE_TAG_MAX:
        tags = [(s.index[-1], scale * float(s.iloc[-1]), colors[c],
                 f"{scale * float(s.iloc[-1]):.{dec}f}{suffix}")
                for c, s in series if np.isfinite(s.iloc[-1])]
        for (tx, _, color, txt), yp in zip(tags, _spread_tags([up_px(t[1]) for t in tags])):
            fig.add_annotation(x=tx, y=yp, xref="x", yref="paper", text=txt, showarrow=False,
                               bgcolor=color, font=dict(color=_ink_for(color), size=10.5), borderpad=3,
                               xanchor="right", yanchor="middle", xshift=-14)
    _ce_time_axes(fig, start, x1)
    fig.update_layout(
        yaxis=dict(side="right", gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#666"),
                   ticklabelposition="inside", type="log" if log_bounds else "linear", **y1_extra),
        yaxis2=dict(overlaying="y", side="left", showgrid=False, showline=False, showticklabels=False,
                    type="log" if log_bounds else "linear", **y2_extra),
    )
    return fig, series


def _ce_share_series(sub: pd.DataFrame, log_scale: bool) -> list[str]:
    """The bands CE-SHARE draws: on a log axis a band that is never above zero
    has no logarithm and is left out (the others break wherever they touch it)."""
    if not log_scale:
        return list(sub.columns)
    return [c for c in sub.columns if bool((sub[c] > 0).any())]


def _ce_share_chart(C: dict, race: str, race_name: str, colors: dict, start, x1,
                    vol_s: pd.Series, log_scale: bool = False) -> tuple[go.Figure, pd.DataFrame]:
    """CE-SHARE: the race's suspense as stacked areas of what each candidate
    carries, the top edge being the race's entropy — or, on a log scale (where
    areas cannot stack), one line per candidate. Returns (figure, the slice)."""
    sh = C["share"]
    cols = [c for c in sh.columns if c.startswith(race + "|")]
    sub = sh.loc[sh.index >= start, cols]
    vol_win = vol_s.loc[vol_s.index >= start]
    fig = go.Figure()
    _ce_vol_bars(fig, vol_win, f"{race_name} $%{{y:,.0f}} traded<extra></extra>", 0.3)

    def band(c: str) -> tuple[str, str]:
        name = c.split("|", 1)[1]
        return ({CE_REST: CE_REST_LABEL, CE_OTHER: CE_OTHER_LABEL}.get(name, name),
                {CE_REST: CE_REST_COLOR, CE_OTHER: CE_OTHER_COLOR}.get(name, colors.get(name, "#666")))

    total = sub.sum(axis=1)
    last = float(total.iloc[-1]) if len(total) else float("nan")
    log_bounds = None
    if log_scale:
        # stacking is addition, which a log axis cannot show: the same bands as lines
        drawn = []
        for c in _ce_share_series(sub, True):
            s_ = sub[c].where(sub[c] > 0).dropna()        # a zero is a gap, not a point
            label, color = band(c)
            fig.add_scatter(x=s_.index, y=s_.values, name=label, mode="lines",
                            line=dict(color=color, width=2.0),
                            hovertemplate=f"{label}: %{{y:.3f}} b<extra></extra>")
            drawn.append(s_)
        fig.add_scatter(x=total.index, y=total.values, name="Race suspense", mode="lines",
                        line=dict(color=NAVY, width=2.4), hovertemplate="Race suspense %{y:.3f} b<extra></extra>")
        y1_extra, y2_extra, l_lo, l_hi = _log_axis(drawn + [total], vol_win)
        log_bounds = (l_lo, l_hi)
        if np.isfinite(last):
            fig.add_annotation(x=total.index[-1], yref="paper",
                               y=(math.log10(last) - l_lo) / (l_hi - l_lo), text=f"{last:.2f} b",
                               showarrow=False, bgcolor=NAVY, font=dict(color="#fff", size=10.5),
                               borderpad=3, xanchor="right", yanchor="bottom", yshift=8, xshift=-14)
        wm_y, wm_color = 0.93, "#DEDEDE"
    else:
        for c in cols:                                  # the leader at the bottom, the long tail on top
            label, color = band(c)
            fig.add_scatter(
                x=sub.index, y=sub[c].values, name=label, mode="lines", stackgroup="carried",
                line=dict(width=0.6, color="#fff"), fillcolor=color,
                hovertemplate=f"{label}: %{{y:.3f}} b<extra></extra>",
            )
        fig.add_scatter(
            x=total.index, y=total.values, name="Race suspense", mode="lines",
            line=dict(color=NAVY, width=2.0), hovertemplate="Race suspense %{y:.3f} b<extra></extra>",
        )
        if np.isfinite(last):
            fig.add_annotation(x=total.index[-1], y=0.985, xref="x", yref="paper", text=f"{last:.2f} b",
                               showarrow=False, bgcolor=NAVY, font=dict(color="#fff", size=10.5),
                               borderpad=3, xanchor="right", yanchor="top", xshift=-14)
        y1_extra = {"range": [0, (float(total.max()) if len(total) else 1.0) * 1.1]}
        y2_extra = {"range": [0, max(float(vol_win.quantile(0.98)) if len(vol_win) else 1.0, 1.0) * 4.5]}
        # the wordmark sits inside the grey cap (it would meet the tag at the top right)
        wm_y, wm_color = 0.80, "rgba(255,255,255,0.42)"
    _ce_time_axes(fig, start, x1, wm_y=wm_y, wm_color=wm_color)
    fig.update_layout(
        yaxis=dict(side="right", gridcolor=GRID, zeroline=False, tickfont=dict(size=11, color="#666"),
                   ticklabelposition="inside", type="log" if log_bounds else "linear", **y1_extra,
                   title=dict(text="suspense carried, bits", font=dict(size=11, color="#666"))),
        yaxis2=dict(overlaying="y", side="left", showgrid=False, showline=False, showticklabels=False,
                    type="log" if log_bounds else "linear", **y2_extra),
    )
    return fig, sub


def _ce_mix(v: float, end: str) -> str:
    """The diverging scale's fill at ρ = v: white at 0, the end colour at ±1."""
    t = abs(v)
    return "#%02x%02x%02x" % tuple(int(round(int(end[i:i + 2], 16) * t + 255.0 * (1.0 - t)))
                                   for i in (1, 3, 5))


def _ce_scale(n: int = 41) -> list[list]:
    """That scale as 41 stops, each mixed here. Left to Plotly, a three-stop
    scale is blended its own way and a cell's fill came out a different colour
    from the one its figure was set against."""
    return [[i / (n - 1), _ce_mix(-1.0 + 2.0 * i / (n - 1), CE_ALLY if 2 * i > n - 1 else CE_RIVAL)]
            for i in range(n)]


def _ce_link_read(direct: float) -> tuple[str, str]:
    """(colour, word) of a link, by its direct link's sign: green an ally, red a
    rival, grey when the link is too small to have a direction or there is no
    estimate of it."""
    if not np.isfinite(direct):
        return CE_NO_LINK, "no direct estimate"
    if abs(direct) < CE_LINK_MIN:
        return CE_NO_LINK, "no link either way"
    return (CE_ALLY, "ally") if direct > 0 else (CE_RIVAL, "rival")


def _ce_dep_heat(rows_c: list[str], cols_c: list[str], lookup: dict, square: bool,
                 direct: bool, conf: int) -> go.Figure:
    """CE-DEP's grid: one cell per pair in the group (a lower triangle within a
    race, the full Dem × GOP grid across parties), filled with the link's value
    from one colorbar. What the data cannot pin down is said by the figure
    instead of the fill: bold when the link can be told from zero, regular
    when it cannot — so a colour always means the same value, wherever it is.
    The figures are one solid colour (the deepest cells the data reaches stay
    light enough for it); weight, not legibility, carries the confidence."""
    n_r, n_c = len(rows_c), len(cols_c)
    xs, ys = [_ce_short(c) for c in cols_c], [_ce_short(c) for c in rows_c]
    z = np.full((n_r, n_c), np.nan)
    text = [[""] * n_c for _ in range(n_r)]
    ink = [[NAVY] * n_c for _ in range(n_r)]      # one solid colour, in every cell
    custom = [[None] * n_c for _ in range(n_r)]
    for i, a in enumerate(rows_c):
        for j, b in enumerate(cols_c):
            if (square and i <= j) or a == b:
                continue
            r = lookup.get((a, b)) or lookup.get((b, a))
            if r is None:
                continue
            v = r["rho_partial"] if direct else r["rho"]
            if not np.isfinite(v):
                continue
            # told from zero? the plain link's interval excludes it; a direct link has
            # no interval of its own, so two standard errors stand in for one
            sure = ((abs(v) >= 2.0 / math.sqrt(max(r["n_partial"], 1))) if direct
                    else not (r["lo"] <= 0.0 <= r["hi"]))
            z[i, j] = v
            text[i][j] = (f"<b>{v:+.2f}</b>" if sure else f"{v:+.2f}").replace("-", "−")
            custom[i][j] = [a, b, r["rho"], r["lo"], r["hi"], r["n"], r["rho_partial"],
                            "can" if sure else "cannot"]
    shown, other, k_shown, k_other = ("direct", "plain", 6, 2) if direct else ("plain", "direct", 2, 6)
    hover = (f"%{{customdata[0]}} × %{{customdata[1]}}<br>{shown} link ρ̂ %{{customdata[{k_shown}]:+.3f}}"
             f" · {other} link %{{customdata[{k_other}]:+.3f}}<br>90% interval of the plain link "
             f"[%{{customdata[3]:+.3f}}, %{{customdata[4]:+.3f}}] · n = %{{customdata[5]}}"
             "<br>%{customdata[7]} be told from zero<extra></extra>")
    fig = go.Figure()
    fig.add_heatmap(
        z=z, colorscale=_ce_scale(), zmin=-1.0, zmax=1.0, x=xs, y=ys, xgap=2, ygap=2,
        customdata=custom, hovertemplate=hover,
        colorbar=dict(len=0.55, thickness=10, ticklen=4, tickvals=[-1, -0.5, 0, 0.5, 1],
                      ticktext=["−1", "−0.5", "0", "+0.5", "+1"], tickfont=dict(size=10, color="#666"),
                      title=dict(text="rivals ← ρ̂ → allies", side="top",
                                 font=dict(size=11, color="#666"))),
    )
    # the cell figures: a text layer, because a heatmap's own text takes one colour
    fig.add_scatter(x=[b for _ in ys for b in xs], y=[a for a in ys for _ in xs],
                    mode="text", text=[t for row in text for t in row],
                    textfont=dict(size=11, color=[c for row in ink for c in row]),
                    hoverinfo="skip", showlegend=False)
    fig.update_xaxes(side="top", tickfont=dict(size=11, color=INK), showgrid=False, zeroline=False,
                     ticks="", ticklen=6, title=None if square else dict(text="Republicans", standoff=6))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11, color=INK), showgrid=False,
                     zeroline=False, ticks="", ticklen=6,
                     title=None if square else dict(text="Democrats", standoff=6))
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="#fff",
                      plot_bgcolor="#fff", hovermode="closest")
    return fig


def _ce_pair_fig(R: pd.DataFrame, g: str, a: str, b: str) -> go.Figure | None:
    """One pair's dependence through time: the expanding ρ̂ with its Fisher-z
    band (90%, from the paired days so far), the trailing-180-day estimate
    dashed, and the line at zero."""
    stem = next((f"{g}|{x}|{y}" for x, y in ((a, b), (b, a)) if f"{g}|{x}|{y}|exp" in R.columns), None)
    if stem is None:
        return None
    exp = R[stem + "|exp"].dropna()
    if exp.empty:
        return None
    n = R[stem + "|n"].reindex(exp.index).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ze = np.arctanh(exp.to_numpy())
        se = 1.0 / np.sqrt(np.maximum(n.to_numpy() - 3.0, 1.0))
        lo, hi = np.tanh(ze - 1.6449 * se), np.tanh(ze + 1.6449 * se)     # 90%
    tr = R[stem + "|r180"].dropna()
    fig = go.Figure()
    fig.add_scatter(x=exp.index, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=exp.index, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=_rgba(NAVY, 0.10), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=tr.index, y=tr.values, name="Trailing 180 days", mode="lines",
                    line=dict(color=GREEN, width=1.6, dash="dash"),
                    hovertemplate="trailing 180d %{y:+.3f}<extra></extra>")
    fig.add_scatter(x=exp.index, y=exp.values, name="Expanding", mode="lines",
                    line=dict(color=NAVY, width=2.2), customdata=n.to_numpy(),
                    hovertemplate="expanding ρ̂ %{y:+.3f} · n = %{customdata:.0f}<extra></extra>")
    fig.add_hline(y=0.0, line_dash="dot", line_color="#8d93a3", line_width=1.2)
    fig.add_annotation(x=exp.index[-1], y=float(exp.iloc[-1]), text=f"{float(exp.iloc[-1]):+.2f}",
                       showarrow=False, bgcolor=NAVY, font=dict(color="#fff", size=10.5), borderpad=3,
                       xanchor="right", yanchor="bottom", yshift=8, xshift=-14)
    both = pd.concat([pd.Series(lo), pd.Series(hi), tr, exp])
    lo_y = min(-0.08, float(both.min()) - 0.08)
    hi_y = max(0.08, float(both.max()) + 0.14)
    fig.update_xaxes(
        range=[exp.index[0], exp.index[-1] + pd.Timedelta(days=1)],
        showgrid=False, linecolor="#ccc", tickfont=dict(size=11, color="#666"),
        tickformatstops=[
            dict(dtickrange=[None, 172800000], value="%H:%M"),
            dict(dtickrange=[172800000, 7776000000], value="%b %d"),
            dict(dtickrange=[7776000000, 31536000000000], value="%b %Y"),
            dict(dtickrange=[31536000000000, None], value="%Y"),
        ],
        rangeslider=dict(visible=True, bgcolor=SLIDER_BG, bordercolor=SLIDER_BORDER, thickness=0.085),
    )
    fig.update_layout(
        yaxis=dict(side="right", gridcolor=GRID, zeroline=False, range=[lo_y, hi_y],
                   tickfont=dict(size=11, color="#666"), ticklabelposition="inside"),
        height=450, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="#fff", plot_bgcolor="#fff",
        hovermode="x unified", showlegend=False, dragmode="zoom",
    )
    return fig


def _ce_one_fig(cand: str, links: list[dict]) -> go.Figure:
    """CE-ONE's bars: for every other candidate in the group, the share of
    their daily moves that `cand` alone accounts for (holding the rest of the
    group fixed). Unlike a correlation it has a direction — it is not the same
    question as what accounts for `cand`'s own moves — and the colour says
    which way the link runs: green, they rise and fall together; red, one
    gains as the other loses; grey, too small to say."""
    sh = _ce_short(cand)
    links = sorted(links, key=lambda r: r["share"], reverse=True)      # the biggest effect on top

    read = [_ce_link_read(r["direct"]) for r in links]        # (colour, word) per bar

    fig = go.Figure()
    if links:
        ys = [r["other"] for r in links]
        pts = [100.0 * r["share"] for r in links]
        custom = [[100.0 * r["share"], r["direct"], r["plain"], r["lo"], r["hi"], r["n"], word]
                  for r, (_, word) in zip(links, read)]
        hover = (f"%{{y}} · %{{customdata[6]}}<br>{sh} alone accounts for %{{customdata[0]:.1f}} points "
                 "of their daily moves<br>direct link ρ̂ %{customdata[1]:+.3f} · plain link "
                 "%{customdata[2]:+.3f}<br>90% interval of the plain link [%{customdata[3]:+.3f}, "
                 "%{customdata[4]:+.3f}] · n = %{customdata[5]}<extra></extra>")
        fig.add_bar(y=ys, x=pts, orientation="h", width=0.6,
                    marker_color=[color for color, _ in read],
                    customdata=custom, hovertemplate=hover)
        fig.add_scatter(y=ys, x=pts, mode="text", text=[f"{p:.1f}" for p in pts], textposition="middle right",
                        textfont=dict(size=11, color=INK), hoverinfo="skip", showlegend=False,
                        cliponaxis=False)
    lim = 1.15 * max([100.0 * r["share"] for r in links], default=0.0) + 0.6
    step = next(st for st in (1, 2, 5, 10, 20, 25, 50) if lim / st <= 6)
    fig.update_xaxes(range=[0, lim], dtick=step, tickformat=".0f", showgrid=True, gridcolor=GRID,
                     zeroline=False, tickfont=dict(size=11, color="#666"),
                     title=dict(text=f"points of the other candidate’s daily moves that {sh} accounts for",
                                font=dict(size=11, color="#666"), standoff=8))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11.5, color=INK), showgrid=False, zeroline=False)
    fig.update_layout(height=110 + 36 * len(links), margin=dict(l=10, r=10, t=10, b=10), bargap=0.35,
                      paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="closest", showlegend=False)
    return fig


def _pc(x, nd: int = 1) -> str:
    """A probability as a percentage, or a dash when it is not published."""
    return "—" if x is None else f"{100.0 * x:.{nd}f}%"


def _ce_board_html(board: list[dict], races: dict, q_min_p: float) -> str:
    """The candidate board: every candidate's odds, its bits to the presidency
    (split into nomination and general-if-nominated) and the suspense it
    carries, one table per party."""

    def table(rows: list[dict], heading: str, swatch: str) -> str:
        body = []
        for b in rows:
            tot = b["bits_pres"]
            if b["thin"] or b["bits_nom"] is None or b["bits_gn"] is None:
                bar = ("<span class='bitbar' title='presidency "
                       f"{tot:.2f} b &middot; nomination odds too thin to split'><i class='thin'></i></span>")
            else:
                wn = 100.0 * b["bits_nom"] / tot
                bar = (f"<span class='bitbar' title='nomination {b['bits_nom']:.2f} b &middot; "
                       f"general, if nominated {b['bits_gn']:.2f} b'>"
                       f"<i class='nom' style='width:{wn:.1f}%'></i>"
                       f"<i class='gen' style='width:{100.0 - wn:.1f}%'></i></span>")
            chg = 100.0 * (b["change"] or 0.0)
            cls = " class='chg up'" if chg > 0.05 else " class='chg down'" if chg < -0.05 else ""
            thin = " <span class='thin-t'>thin</span>" if b["thin"] else ""
            body.append(
                "<tr>"
                f"<td class='l'><span class='sw' style='background:{swatch}'></span>{b['candidate']}{thin}</td>"
                f"<td class='num'>{_pc(b['p_nom'])}</td>"
                f"<td class='num hi'>{_pc(b['p_pres'])}</td>"
                f"<td class='num'>{_pc(b['q'], 0)}</td>"
                f"<td class='bar'>{bar}<b>{tot:.2f}</b></td>"
                f"<td class='num'>{b['carried_pres']:.3f}</td>"
                f"<td{cls}>{chg:+.1f}</td>"
                "</tr>")
        return (
            f"<div><div class='readout-title' style='font-size:14px;margin-top:0'>{heading}</div>"
            "<table class='elect-tbl ce-tbl'>"
            "<thead><tr><th>Candidate</th><th class='num'>Nomination<br>odds</th>"
            "<th class='num'>Presidency<br>odds</th><th class='num'>Wins if<br>nominated</th>"
            "<th>Bits to the<br>presidency (b)</th><th class='num'>Suspense<br>carried (b)</th>"
            "<th class='num'>&Delta;1D<br>pres. odds</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>")

    heads = " &nbsp;·&nbsp; ".join(
        f"<span class='lg'><span class='lg-sq' style='background:{IX_COLORS[CE_RACE_KEY[r]]}'></span>"
        f"{races[r]['name']} suspense {races[r]['H']:.2f} b</span>" for r in ("D", "R", "G"))
    dem = [b for b in board if b["party"] == "Dem"]
    gop = [b for b in board if b["party"] == "Rep"]
    return (
        '<div class="readout-title">The Candidate Board</div>'
        '<div class="readout-note" style="margin-top:0;margin-bottom:8px">'
        'every candidate priced in both a primary and the general, by presidency odds &middot; '
        f'<span class="lg"><span class="lg-sq" style="background:{BLUE}"></span>nomination</span> '
        '<span class="lg"><span class="lg-sq" style="background:#9DBCF5"></span>general, if nominated</span>'
        f' &middot; <i>thin</i>: nomination odds under {100 * q_min_p:.0f}%, so no split and no '
        f"wins-if-nominated &middot; {heads}</div>"
        f'<div class="elect-wrap ce-board">{table(dem, "Democrats", BLUE)}{table(gop, "Republicans", CRIMSON)}</div>')


def _ce_dep_summary(dep: pd.DataFrame, window: str) -> str:
    """Per group, the most negative and most positive plain link of the window
    among those the data can tell from zero."""
    out = []
    for g, name in CE_GROUPS.items():
        cur = dep[(dep["window"] == window) & (dep["group"] == g) & dep["rho"].notna()
                  & ((dep["lo"] > 0.0) | (dep["hi"] < 0.0))]
        if cur.empty:
            out.append(f"<b>{name}</b>: no link can be told from zero")
            continue
        lo, hi = cur.loc[cur["rho"].idxmin()], cur.loc[cur["rho"].idxmax()]
        s = f"<b>{name}</b>: strongest rivalry {_ce_pair_label(lo['a'], lo['b'])} {_rho(lo['rho'], 2)}"
        if hi["rho"] > 0.0:
            s += f" &middot; strongest ally {_ce_pair_label(hi['a'], hi['b'])} {_rho(hi['rho'], 2)}"
        out.append(s)
    return " &nbsp;·&nbsp; ".join(out)


def render_candidate_panel() -> None:
    C = load_candidate()
    if C is None:
        st.info("Candidate Entropy indices are pending — run `python -m pipeline.candidate` "
                "once all three markets are bootstrapped.")
        return
    W, S, party = C["wide"], C["stats"], C["party"]
    board, dep, one, R = S["board"], C["dep"], C["one"], C["rho"]
    races = S["races"]
    last_date = C["share"].index[-1]
    x1 = last_date + pd.Timedelta(days=1)
    conf = int(round(100 * S.get("conf", 0.9)))
    q_min_p = float(S.get("q_min_p", 0.02))
    colors = {}                       # a candidate keeps one colour in every view
    for p, base in (("Dem", BLUE), ("Rep", CRIMSON)):
        fam = _shades(base, CE_MAX_CANDS)
        for i, b in enumerate(b for b in board if b["party"] == p):
            colors[b["candidate"]] = fam[i % len(fam)]
    cm = load_crossmarket()
    vol_all = cm[0]["vol_dollars"] if cm else pd.Series(dtype=float)

    # ── the three races' suspense ──────────────────────────────────────────────
    cards = []
    for r in ("D", "R", "G"):
        Rr = races[r]
        d = Rr["H"] - Rr["H_prev"]
        cards.append(
            f'<div class="acard" style="--c:{IX_COLORS[CE_RACE_KEY[r]]}" '
            f'title="Shannon entropy of the closed probability field over every candidate, in bits '
            f'(completed NY day {S["last_date"]}). Effective candidates = 2^H: how many evenly matched '
            f'candidates would hold this much suspense.">'
            f'<div class="aq">{Rr["name"]} &middot; suspense</div>'
            f'<div class="av">{Rr["H"]:.2f} b</div>'
            f'<div class="ar">{Rr["eff"]:.0f} effective candidates &middot; top 3 hold '
            f'{100 * Rr["top3_share"]:.0f}%</div>'
            f'<div class="ac {"up" if d >= 0 else "down"}">1D {d:+.2f} b</div>'
            '</div>')
    st.markdown(
        f"""
<div class="h2-name">CoBOE Candidate Entropy Indices<span class="tkr">CE</span></div>
<div class="ans-strip ce-strip">{"".join(cards)}</div>
""",
        unsafe_allow_html=True,
    )

    # ── controls: zoom (or window) … scale / view · reading … download / the view's own ──
    # The pills row sits above the view dropdown it depends on, so it reads the
    # dropdown's value from the previous run (the default view on the first).
    vmode = CE_VIEWS.get(st.session_state.get("variant_ce"), "path")
    time_view = vmode in ("path", "share")
    windows = S.get("windows") or [S.get("default_window", "6m")]
    zw1, zw2, zw3 = st.columns([0.55, 6.5, 1.4], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown(f'<span class="zoom-word">{"Zoom" if time_view else "Window"}</span>',
                    unsafe_allow_html=True)
    with zw2:
        if time_view:
            zoom_choice = st.radio("Zoom", CE_ZOOMS, index=1, horizontal=True,
                                   key="zoom_ce", label_visibility="collapsed")
        else:
            window = st.radio(
                "Window", windows,
                index=windows.index(S["default_window"]) if S.get("default_window") in windows else 0,
                horizontal=True, key="window_ce", label_visibility="collapsed")
    with zw3:
        scale_choice = (st.radio("Scale", ["Linear", "Log"], index=0, horizontal=True,
                                 key="scale_ce", label_visibility="collapsed")
                        if time_view else "Linear")            # both time charts, as on the VIX tab
    lw1, lw2, lw3, lw4 = st.columns([3.7, 3.4, 0.3, 1.0], gap="small", vertical_alignment="center")
    with lw1:
        vlabel = st.selectbox("Candidate Entropy view", list(CE_VIEWS), index=0,
                              key="variant_ce", label_visibility="collapsed")
        vmode = CE_VIEWS[vlabel]
        vname = vlabel.split(" ·")[0]
    with lw2:
        rlabel = (st.selectbox("Reading", list(CE_READINGS), index=0, key="reading_ce",
                               label_visibility="collapsed") if vmode == "path" else None)
    with lw3:
        pass                                     # flexible spacer — keeps the download right
    with lw4:
        dl_slot = st.empty()                     # the download, once its data exists
    col, scale, suffix, dec, ref = (CE_READINGS[rlabel] if rlabel else (None, 1.0, "", 0, None))
    spans = {"3m": 91, "6m": 183, "1y": 365}
    if time_view:
        start = (C["share"].index[0] if zoom_choice == "All"
                 else last_date - pd.Timedelta(days=spans[zoom_choice]))

    def lg(color: str, text: str, dash: bool = False) -> str:
        style = (f"background:repeating-linear-gradient(90deg,{color} 0 4px,transparent 4px 7px)"
                 if dash else f"background:{color}")
        return f'<span class="lg"><span class="lg-line" style="{style}"></span>{text}</span>'

    # the group pills need a wider left column than a legend does
    sw1, sw2 = st.columns([3.3, 4.9] if time_view else [3.9, 4.3], gap="small",
                          vertical_alignment="center")
    if vmode == "path":
        default = [b["candidate"] for b in board[:6]]
        with sw1:
            picked = st.multiselect(
                "Candidates", [b["candidate"] for b in board], default=default,
                max_selections=CE_MAX_CANDS, key="ce_cands", label_visibility="collapsed",
                format_func=lambda c: f"{c} · {'D' if party[c] == 'Dem' else 'R'}")
        cands = [c for c in picked if c in colors][:CE_MAX_CANDS] or default
        with sw2:
            st.markdown('<div class="chart-legend cm">' + "".join(lg(colors[c], c) for c in cands)
                        + '<span class="lg"><span class="lg-bar"></span>Volume ($), all three races</span>'
                        + '</div>', unsafe_allow_html=True)
    elif vmode == "share":
        with sw1:
            race = st.radio("Race", list(CE_GROUPS)[:3], index=0, horizontal=True, key="race_ce",
                            format_func=lambda k: CE_GROUPS[k], label_visibility="collapsed")
        with sw2:
            sh_cols = [c for c in C["share"].columns if c.startswith(race + "|")]
            sub = C["share"].loc[C["share"].index >= start, sh_cols]
            # the bands drawn: on a log axis, those that are ever above zero
            drawn = set(_ce_share_series(sub, scale_choice == "Log"))
            chips = "".join(
                lg({CE_REST: CE_REST_COLOR, CE_OTHER: CE_OTHER_COLOR}.get(n, colors.get(n, "#666")),
                   {CE_REST: CE_REST_LABEL, CE_OTHER: CE_OTHER_LABEL}.get(n, n))
                .replace('class="lg">', f'class="lg" style="opacity:{0.35 if c not in drawn else 1}">', 1)
                for c, n in ((c, c.split("|", 1)[1]) for c in sh_cols))
            st.markdown('<div class="chart-legend cm">' + chips
                        + '<span class="lg"><span class="lg-bar"></span>Volume ($), this race</span>'
                        + ('<span class="lg" style="color:#8d93a3">log scale: one line per candidate, '
                           'since areas cannot stack on it</span>' if scale_choice == "Log" else "")
                        + '</div>', unsafe_allow_html=True)
    else:
        with sw1:
            group = st.radio("Group", list(CE_GROUPS), index=0, horizontal=True, key="group_ce",
                             format_func=lambda k: CE_GROUP_SHORT[k], label_visibility="collapsed")
        with sw2:
            if vmode == "dep":
                est = st.radio("Link", ["Plain link", "Direct link"], index=0, horizontal=True,
                               key="est_ce", label_visibility="collapsed")
            else:
                cand = st.selectbox("Candidate", S["groups"][group]["candidates"], index=0,
                                    key=f"cand_ce_{group}", label_visibility="collapsed")

    plot_kw = dict(config={"displayModeBar": False, "responsive": True}, width="stretch")
    unit = "%" if suffix == "%" else "bits"

    # ── the view ───────────────────────────────────────────────────────────────
    if vmode == "path":
        fig, series = _ce_path_chart(W, cands, colors, col, scale, suffix, dec, ref, start, x1,
                                     vol_all, scale_choice == "Log")
        st.plotly_chart(fig, **plot_kw)
        if col == "q":
            st.markdown(
                f'<div class="readout-note" style="margin-top:0">P(pres&nbsp;|&nbsp;nom) is published only while '
                f'the nomination odds are at least {100 * q_min_p:.0f}% and the two markets agree that the '
                'general is no likelier than the nomination; elsewhere the line has a gap, and a thin '
                'candidate has none.</div>', unsafe_allow_html=True)
        if not series:
            st.info("None of the selected candidates has this reading in the selected zoom.")
        dl_df = pd.DataFrame({f"{c} · {rlabel.split(' ·')[0]} ({unit})": scale * s for c, s in series})
        dl_name = f"{vname}_{zoom_choice}.csv"
    elif vmode == "share":
        mkt = load_market(CE_RACE_KEY[race])
        vol_s = mkt[2]["dollars"] if mkt else pd.Series(dtype=float)
        fig, sub = _ce_share_chart(C, race, CE_GROUPS[race], colors, start, x1, vol_s,
                                   log_scale=scale_choice == "Log")
        st.plotly_chart(fig, **plot_kw)
        now = sub.iloc[-1] if len(sub) else pd.Series(dtype=float)
        named = [c for c in sub.columns if CE_REST not in c and CE_OTHER not in c]
        st.markdown(
            f'<div class="readout-note" style="margin-top:0">the top edge is the whole '
            f'{CE_GROUPS[race]} suspense: the {len(named)} candidates itemised carry '
            f'{float(now[named].sum()):.2f} b, {CE_REST_LABEL.lower()} {float(now.get(race + "|" + CE_REST, 0.0)):.2f} b'
            f' and {CE_OTHER_LABEL.lower()} {float(now.get(race + "|" + CE_OTHER, 0.0)):.2f} b '
            f'&middot; a candidate&rsquo;s band is its own odds &times; its bits</div>', unsafe_allow_html=True)
        dl_df = sub[[c for c in sub.columns if c in drawn]].rename(
            columns={c: {CE_REST: CE_REST_LABEL, CE_OTHER: CE_OTHER_LABEL}.get(
                c.split("|", 1)[1], c.split("|", 1)[1]) for c in sub.columns})
        dl_df.insert(0, "Race suspense", sub.sum(axis=1))
        dl_name = f"CE-SHARE_{race}_{zoom_choice}.csv"
    elif vmode == "dep":
        spec = S["groups"][group]
        rows_c, cols_c = spec.get("a") or spec["candidates"], spec.get("b") or spec["candidates"]
        Dg = dep[(dep["window"] == window) & (dep["group"] == group)]
        lookup = {(r_.a, r_.b): r_._asdict() for r_ in Dg.itertuples()}
        c1, c2 = st.columns([0.95, 1.1], gap="small")
        with c1:
            st.markdown(
                f'<div class="vrs-title">Who moves with whom</div><div class="vrs-sub">{CE_GROUPS[group]} '
                f'&middot; {window} window &middot; '
                + ("direct link: a pair&rsquo;s moves with every other candidate in the group held fixed"
                   if est == "Direct link" else
                   "plain link: the correlation of two candidates&rsquo; daily moves")
                + f' &middot; bold: can be told from zero at {conf}% &middot; regular: cannot &middot; blank: no estimate</div>',
                unsafe_allow_html=True)
            st.plotly_chart(_ce_dep_heat(rows_c, cols_c, lookup, spec.get("a") is None,
                                         est == "Direct link", conf), **plot_kw)
        with c2:
            pairs = ([(a, b) for i, a in enumerate(rows_c) for b in rows_c[i + 1:]] if spec.get("a") is None
                     else [(a, b) for a in rows_c for b in cols_c])
            pairs = [p for p in pairs if any(f"{group}|{x}|{y}|exp" in R.columns for x, y in (p, p[::-1]))]
            if not pairs:
                st.info("No pair in this group has enough history yet.")
            else:
                by_rho = Dg[Dg["rho"].notna()]
                strongest = (by_rho.loc[by_rho["rho"].abs().idxmax()] if len(by_rho) else None)
                top = (strongest["a"], strongest["b"]) if strongest is not None else None
                pair_of = {_ce_pair_label(a, b): (a, b) for a, b in pairs}
                labels = list(pair_of)
                pick = next((i for i, lab in enumerate(labels) if pair_of[lab] == top), 0)
                # one widget per group: a selectbox keeps its index when its options
                # change, which would land a new group on an arbitrary pair
                plabel = st.selectbox("Pair", labels, index=pick, key=f"pair_ce_{group}",
                                      label_visibility="collapsed")
                a, b = pair_of[plabel]
                st.markdown(
                    f'<div class="vrs-title">{a} &times; {b}</div><div class="vrs-sub">expanding ρ̂ with its '
                    f'90% Fisher band &middot; dashed: trailing 180 days &middot; dotted: no link</div>',
                    unsafe_allow_html=True)
                st.plotly_chart(_ce_pair_fig(R, group, a, b), **plot_kw)
        dl_df = Dg.sort_values("rho").reset_index(drop=True)
        dl_name = f"CE-DEP_{group}_{window}.csv"
    else:
        if "a_on_b" not in dep.columns:      # built before this view existed: nothing to draw from it
            st.info("This view needs the candidate tables rebuilt (`python -m pipeline.candidate`); "
                    "the tab's other views are unaffected.")
            dl_df, dl_name = pd.DataFrame(), f"CE-ONE_{group}_{window}.csv"
        else:
            members = S["groups"][group]["candidates"]
            O = one[(one["window"] == window) & (one["group"] == group)]
            r2 = O.loc[O["candidate"] == cand, "r2"]
            r2 = float(r2.iloc[0]) if len(r2) and np.isfinite(r2.iloc[0]) else None
            Dg = dep[(dep["window"] == window) & (dep["group"] == group)
                     & ((dep["a"] == cand) | (dep["b"] == cand))]
            links = []
            for r_ in Dg.itertuples():
                if not np.isfinite(r_.rho):
                    continue
                # what cand alone accounts for of the other's moves: the pair's own direction
                other, share = (r_.b, r_.a_on_b) if r_.a == cand else (r_.a, r_.b_on_a)
                links.append({"other": other, "share": share if np.isfinite(share) else 0.0,
                              "direct": r_.rho_partial, "plain": r_.rho, "lo": r_.lo, "hi": r_.hi,
                              "n": int(r_.n)})
            ranked = sorted(links, key=lambda r_: r_["share"], reverse=True)
            top = ranked[0] if ranked else None
            avg = float(np.mean([r_["share"] for r_ in links])) if links else None
            with_link = [r_ for r_ in links if np.isfinite(r_["direct"])]
            rival = min(with_link, key=lambda r_: r_["direct"]) if with_link else None
            ally = max(with_link, key=lambda r_: r_["direct"]) if with_link else None
            # a link inside ±CE_LINK_MIN is neither: a "strongest rival" of −0.01 is no rival
            has_rival = rival is not None and _ce_link_read(rival["direct"])[1] == "rival"
            has_ally = ally is not None and _ce_link_read(ally["direct"])[1] == "ally"
            sh = _ce_short(cand)

            cards = [
                ("Accounts for most", f"{100 * top['share']:.1f} pts" if top else "—",
                 (f"of {_ce_short(top['other'])}&rsquo;s moves, {sh} alone &middot; "
                  f"{_ce_link_read(top['direct'])[1]}" if top else "no pair yet"), NAVY),
                ("Average", f"{100 * avg:.1f} pts" if avg is not None else "—",
                 "per other candidate in the group", INK),
                ("Strongest rival", f"{rival['direct']:+.2f}" if has_rival else "none",
                 (f"with {_ce_short(rival['other'])} &middot; plain link {rival['plain']:+.2f}"
                  if has_rival else "no candidate gains as this one loses"), CE_RIVAL),
                ("Strongest ally", f"{ally['direct']:+.2f}" if has_ally else "none",
                 (f"with {_ce_short(ally['other'])} &middot; plain link {ally['plain']:+.2f}"
                  if has_ally else "no candidate rises and falls with this one"), CE_ALLY),
            ]
            st.markdown(
                '<div class="ans-strip ce-strip">' + "".join(
                    f'<div class="acard" style="--c:{c}"><div class="aq">{q}</div><div class="av">{v}</div>'
                    f'<div class="ar">{note}</div></div>' for q, v, note, c in cards) + '</div>',
                unsafe_allow_html=True)
            st.markdown(
                f'<div class="vrs-title">Whose moves {cand} accounts for</div><div class="vrs-sub">{CE_GROUPS[group]} '
                f'&middot; {window} window &middot; each bar: the share of that candidate&rsquo;s daily moves that '
                f'{sh} alone accounts for, holding every other candidate in the group fixed'
                + (f' &middot; for comparison, the other {len(members) - 1} explain {100 * r2:.0f}% of '
                   f'{sh}&rsquo;s own moves' if r2 is not None else "") + '</div>',
                unsafe_allow_html=True)
            st.markdown('<div class="chart-legend">' + lg(CE_ALLY, "ally: they rise and fall together")
                        + lg(CE_RIVAL, "rival: one gains as the other loses")
                        + lg(CE_NO_LINK, f"neither: the direct link is within &plusmn;{CE_LINK_MIN:.2f}")
                        + '<span class="lg" style="color:#8d93a3">figures: points of their moves, accounted for by '
                        f'{sh} alone</span></div>', unsafe_allow_html=True)
            if links:
                st.plotly_chart(_ce_one_fig(cand, links), **plot_kw)
            else:
                st.info("This candidate has no pair with enough history in this window.")
            dl_df = pd.DataFrame(links)
            dl_name = f"CE-ONE_{group}_{window}.csv"
    dl_slot.download_button("Download ↓", key="dl_ce", data=dl_df.to_csv(), file_name=dl_name, mime="text/csv")

    # ── readout ────────────────────────────────────────────────────────────────
    def cells(fn) -> str:
        return "".join(f"<td class='num'>{fn(r)}</td>" for r in ("D", "R", "G"))

    def chg(r: str) -> str:
        d = races[r]["H"] - races[r]["H_prev"]
        return f"<span class='{'up' if d >= 0 else 'down'}'>{d:+.2f} b</span>"

    heads = "".join(
        f"<th class='num' style='color:{IX_COLORS[CE_RACE_KEY[r]]}'>{races[r]['name']}</th>" for r in ("D", "R", "G"))
    win_txt = S["default_window"] if time_view else window
    st.markdown(
        f"""
<div class="readout-title">Candidate Entropy Readout</div>
<table class="elect-tbl ce-readout">
<thead><tr><th></th>{heads}</tr></thead>
<tbody>
  <tr><td>Race suspense (entropy H)</td>{cells(lambda r: f"{races[r]['H']:.2f} b")}</tr>
  <tr><td>1D change</td>{cells(chg)}</tr>
  <tr><td>Effective candidates (2<sup>H</sup>)</td>{cells(lambda r: f"{races[r]['eff']:.1f}")}</tr>
  <tr><td>Leader&rsquo;s share of the suspense</td>{cells(lambda r: f"{100 * races[r]['top1_share']:.0f}%")}</tr>
  <tr><td>Top-3 share of the suspense</td>{cells(lambda r: f"{100 * races[r]['top3_share']:.0f}%")}</tr>
  <tr><td>Total correlation (overlap of the candidates&rsquo; questions)</td>{cells(lambda r: f"{races[r]['total_corr']:.2f} b")}</tr>
  <tr><td>Candidates priced / liquid</td>{cells(lambda r: f"{races[r]['n_priced']} / {races[r]['n_liquid']}")}</tr>
</tbody>
</table>
<div class="readout-note">
  <div>who moves with whom, {win_txt} window: {_ce_dep_summary(dep, win_txt)}</div>
  <div>completed daily series through {S['last_date']} &middot; liquid: ever priced at 5&cent; or better on 100 days &middot;
  a link needs {S['min_pair']} paired days &middot; intervals: {conf}% block bootstrap</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(_ce_board_html(board, races, q_min_p), unsafe_allow_html=True)

    st.markdown(
        f"""
<div class="fine">
CoBOE Candidate Entropy Indices (CE) read the three races&rsquo; closed probability fields
(the <i>About</i> tab, &ldquo;From trades to a closed probability field&rdquo;) candidate by
candidate. A candidate&rsquo;s <b>bits</b> are the information their eventual result still
holds: PRES = &minus;log&#8322; P(president), NOM = &minus;log&#8322; P(nominated) and
GEN|NOM = &minus;log&#8322; P(president&nbsp;|&nbsp;nominated), which add exactly
(PRES = NOM + GEN|NOM) and whose last term is the same implied electability as the
Cross-Market tab&rsquo;s <i>Wins if nominated</i>. <b>Suspense carried</b> is a
candidate&rsquo;s odds times its bits: their share of the race&rsquo;s entropy, and the
shares of every candidate add up to the race&rsquo;s E in bits, which is what CE-SHARE
stacks. <b>Who moves with whom.</b> Within each race, and across the two
parties&rsquo; leading candidates, every liquid candidate&rsquo;s daily move is read on
the probit scale and the correlations between them taken. The plain link (the raw
ρ̂) is the ordinary correlation of two candidates&rsquo; daily moves &mdash; negative when one
gains as the other loses, positive when they rise and fall together, zero when a move
in one says nothing about the other. The direct link (the partial ρ̂) holds every other
candidate in the group fixed, so a pair that moves together only because both track a
third candidate shows a small direct next to a large plain link. A candidate&rsquo;s
<b>effect on another</b> (CE-ONE) is the share of the other&rsquo;s daily moves that the whole
group explains with this candidate in it, less the share without them &mdash; what this
candidate alone accounts for. Unlike a link it has a direction, the two being measured
from different baselines; and because the others are held fixed it can exceed the
plain link&rsquo;s own ρ². R² is the share of one candidate&rsquo;s moves that all the others
explain at once. These are realized co-movements of thin
markets&rsquo; closes (carried forward on untraded days), not causal links or the
candidates&rsquo; intentions; intervals come from a seeded circular block bootstrap
(10-day blocks); a candidate is liquid once priced at 5&cent; or better on 100 days; and a
link is published after {S['min_pair']} paired days. CoBOE is an affectionate tribute
to Cboe Global Markets and to Conrad; it is not affiliated with, endorsed by, or in
any way aware of Cboe Global Markets, any prediction market, or any candidate.
Nothing here is investment advice.
</div>
""",
        unsafe_allow_html=True,
    )


# ── about tab ────────────────────────────────────────────────────────────────
def _about_h4(text: str) -> None:
    st.markdown(f'<div class="about-h4">{text}</div>', unsafe_allow_html=True)


def render_about_panel() -> None:
    with st.container(key="about_panel"):
        st.markdown('<div class="about-h2">Summary</div>', unsafe_allow_html=True)
        st.markdown(
            """
For background on information theory, see [Shannon Entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory)), a statistical measure of both remaining uncertainty and expected new information revealed before an outcome settles.

CoBOE variously measures how uncertain the 2028 U.S. presidential race is. We publish three indices:

- **D28VIX** (Democratic primary), **R28VIX** (Republican primary), and **G28VIX** (general election). Each "VIX" is computed from every trade on Kalshi's candidate contracts, and all three are charted together on the **Volatility Indices** tab.
- The **Cross-Market (X28)** tab tracks implied probabilities the three races together.  
- The **Candidate Entropy (CE)** tab takes the races apart candidate by candidate: each candidate's bits, the suspense they carry, and whose odds move together.
- The **Vance & Rubio Standoff (VRS)** tab prices the two "will they run?" contracts jointly. 

NB: The CBOE's VIX prices uncertainty out of an options chain. Kalshi data has no public options chain. Only trades are available, so each index is computed directly from the candidates' prices, using the arithmetic of information (bits and entropy) rather than a fitted forecasting model.

**Quick Variable Explanations** is written for everyone. **Complete Variable Explanations**, further down, gives the full definitions for those seeking methodological detail.
"""
        )

        st.markdown(
            '<div class="about-h3">Quick Variable Explanations</div>',
            unsafe_allow_html=True,
        )
        _about_h4("The one idea behind everything: bits")
        st.markdown(
            r"""
Every index on this page measures **uncertainty**, and uncertainty is measured in **bits**. One bit is the marginal data of a single fair coin flip: you don't know the answer now, and learning the answer later delivers exactly one bit of information. Two evenly matched candidates hold one coin flip's worth of suspense (1 bit), eight evenly matched candidates hold three (3 bits), and a decided race holds none (0 bits). A strong frontrunner leaves only a fraction: with one candidate at 90%, the race keeps just 0.47 bits of suspense.

The idea that makes all of this work: **the uncertainty in a race today is the same quantity as the information its result will reveal**. That is why "how uncertain is this race?" can be read straight off market prices, without needing to guess or predict what will happen.

Bits also add up. Election information can be variously parsed, e.g. by party: first which party, then which candidate - which is simply the cumulative and quantitative suspense of each stage added together. The cross-market indices rely on this.
"""
        )
        _about_h4("Volatility Indices tab readings: D28VIX, R28VIX and G28VIX")
        st.markdown(
            r"""
The **Volatility Indices** tab publishes the same six readings for each race, computed identically and prefixed with the index name (D28VIX-E, R28VIX-RV30, etc).

The chart draws one reading for all three races at once, so they can be compared directly. Zoom, the reading and the scale apply to every index together, and the legend beside the dropdown is a set of switches: untick an index to take it off the chart and out of the download, tick it to bring it back. The quote table and the readout under the chart keep all three whichever are plotted. The volume bars pool the races on the chart; hover a bar for each race's share.

- **E · Field Openness: how undecided is the race?** E takes every candidate's odds and asks how many evenly matched candidates would feel this hard to call, then places the answer on a 0–100 scale. **0 means settled, 50 is a two-way tie, 90 is a ten-way tie, and 95 is a twenty-way tie.** It counts everyone on the board, long-tails included, which makes it the broadest measure of how open a race is. E is a score, not a percentage chance of anything, and because the scale is fixed, listing a new longshot contract can only nudge E up, never down.

- **V · Frontrunner(s)-ness: how many candidates really have a chance?** V uses the same scale and the same anchor points, but concentrates on the candidates with genuine chances. Conceptually, two people each pick a winner at random, weighted by the market's odds. V is the percentage chance they pick *different* people - 50 in a two-way tie, 90 in a ten-way tie, 0 in a settled race. An outside candidate / long-tail is almost never picked, so it barely moves V. Reading the two together, when E and V sit close, the odds are spread fairly evenly; when E is well above V, a few frontrunners hold most of the chances and the rest is a long tail of longshots.

- **RV7 / RV30 · repricing speed: how fast are beliefs changing?** E and V are today's snapshot of uncertainty, and RV is the speedometer. Each day it measures how far the *whole set of odds* moved, treating the field as one connected system (a gain for one candidate is a loss for the others), then smooths those daily moves over the past week (**RV7**) or month (**RV30**). A candidate doubling from 1¢ to 2¢ counts as a real move; a one-point wobble at 50¢ barely registers. **Higher means a market actively repricing on news, lower is a quiet market.** Consider these rolling averages of historical repricing rates.

- **T7 / T30 · weighted repricing speed: is the market ahead of schedule or behind?** Similar to RV, Adding tempo judges the recent speed of change against the speed the race *"needs"*. A set amount of uncertainty is left (in bits) and a set number of days remain until the election, which implies the even pace at which news would have to arrive to resolve everything on time. Tempo is the actual recent pace divided by that even pace, over roughly a week (**T7**) or a month (**T30**). **1.0×, the dotted line on the chart, is exactly on schedule. Above 1.0× the market is moving faster than the calendar requires: heavy news flow, and some churning back and forth. Below 1.0× it is a quiet, "coiled" market that will have to do more of its resolving later.** Values above 1.0× are probably to be expected while the election is still far off.

In summary: E and V track how undecided the race is, RV tracks how fast beliefs are moving, and T whether that speed is ahead of or behind the schedule the calendar requires.
"""
        )
        _about_h4("Cross-market readings: X28 tab")
        st.markdown(
            r"""
These indices combine the three races to answer questions about general election pass through: how much of the general election's uncertainty is about *which party* and how much about *which person*, and whether some nominees would be stronger than others.

- **G28-SPLIT: Party vs. Person?** G28-SPLIT breaks the total suspense about who wins the presidency into its two natural questions and plots both in bits. 
    - **General Election Uncertainty** is "which party wins the presidency?" 
    - **Primary Uncertainty** is "who, inside that party, is the nominee?" 
    - **Total Uncertainty** is the sum of the two. When most of the total sits in the Primary line, the nominations are the big unknown; as nominees lock in, the suspense shifts to the party question.

- **G28-PARTY: how close is the general election to a 50/50 toss-up?** This is *toss-up-ness*, the headline number on the tab. It keeps only one question, "Democrat or Republican?" and **scores it from 0 to 1**: 1.00 is a dead-even 50/50 and 0.00 means one party is a lock. **It is not Total Uncertainty.** Total Uncertainty also carries the who-is-the-nominee question, so it runs to several bits while toss-up-ness can never exceed 1. Toss-up-ness is the General Election Uncertainty line of G28-SPLIT stripped of everyone who is neither a Democrat nor a Republican (the unlisted residual included). It is a competitiveness meter, not a direction indicator: a 64%-to-36% lead still reads 0.94, because a race that lopsided remains almost a coin flip in terms of suspense. For who is ahead, use the **Dem / Rep two-party share** shown beside it.

- **ELECT-KL: do the primary and general-election markets rank a party's candidates differently?** For each party, ELECT-KL compares how the party's primary market rates its candidates with how the general-election market rates the same people. If every candidate were seen as equally electable, the two rankings would match and the reading would be **0**. Anything higher means the market expects some candidates to do better in the general election than others - therefore, an implied *electability gap*. Readings are small (hundredths of a bit), so don't take point observations too seriously. On the chart, **GOP** and **Dem** are the two parties and **Combined** blends them, weighted by each party's chance of winning the presidency. The table underneath shows the idea candidate by candidate: **Wins if nominated** is the implied chance of winning the presidency *if* nominated.

- **TEMPO-ALL: which race is repricing fastest?** TEMPO-ALL, the Weighted Repricing Rate, puts the 30-day information tempo of all three races on one chart. **Democratic primary**, **Republican primary** and **General election** are all scored against their own schedules.

- **Other NBs on this tab.** **Party Share of Total** is the share of the total suspense that is about which party rather than which candidate, and **Primary Uncertainty** is the rest. **Combined Electability Divergence** blends the two parties' electability readings, weighted by each party's chance of winning the presidency. The **unlisted residual** is the probability the market assigns to someone who is not on the board.
"""
        )
        _about_h4("Candidate Entropy readings: CE tab")
        st.markdown(
            r"""
The **Candidate Entropy** tab does what the cross-market tab does for a party, for each candidate: how much of a race's suspense sits with one person, and whose odds rise and fall together. The three cards repeat each race's total suspense in bits - the number behind E.

- **CE-PATH: a candidate's bits over time.** One line per candidate (pick up to 16; it opens on the six with the best presidency odds) and a **Reading** dropdown for what the line shows. The first three readings are the bits it would take to settle that candidate's fate, stage by stage, and they **add up exactly**: *bits to the presidency* = *bits to the nomination* + *bits to the general, if nominated*. The last of the three is the same implied electability the cross-market tab calls *Wins if nominated*, counted in bits instead: **0 bits means the general is a certainty if they are nominated, 1 bit a coin flip.** *Suspense carried* is a candidate's odds times their bits - **their share of the race's suspense** - and everyone's shares add up to the race's total. The last three readings simply plot the odds themselves, in percent, with a dotted line at the 50% coin flip. *P(pres | nom)* is published only while the nomination odds are at least 2% and the two markets agree that the general is no likelier than the nomination: elsewhere the line has a gap. **Linear | Log** switches the scale, as on the Volatility Indices tab - most visible on the odds readings, where a long shot's line leaves the floor.

- **CE-SHARE: the race's suspense, split by candidate.** One race at a time. Each band is one candidate's suspense carried, stacked so that **the top edge is the race's whole suspense** - the same number as the card. The grey cap is the long tail: everyone on the board who is not among the eight itemised, plus anyone unlisted. **It is usually the biggest band of all** - in a wide race most of the suspense sits with the field, not the frontrunners. **Linear | Log** switches the scale here too; areas cannot stack on a log axis, so the same bands become one line per candidate, breaking wherever a band is zero.

- **CE-DEP: who moves with whom.** A grid of every pair among the eight most liquid candidates of a race (or the six leading Democrats against the six leading Republicans, under *Across parties*). Each cell is the ordinary correlation of the two candidates' daily moves: **green when they rise and fall together, red when one gains as the other loses, white at zero**, and deeper the further it is from zero. The colour is always the value; what the data cannot pin down is said by the figure's weight instead - **bold, the link can be told from zero with 90% confidence; regular, it cannot.** The figures are one solid colour. Under *Across parties* most figures are regular at six months. (The red and green are the page's own, not the parties' blue and crimson, which in that grid would read as Democrat and Republican.) The chart beside it follows one pair's link through time, opening on the strongest pair of the window. The **Link** switch swaps the plain link for the **direct** one, which holds every other candidate in the group fixed: **a pair with a strong plain link and a weak direct one is two candidates tracking a third.** That is how a one-against-many dependence shows itself.

- **CE-ONE: candidate effects on other candidates.** One candidate against the rest of the group. Each bar is **how much of another candidate's daily moves this candidate alone accounts for**, in points: the share of their moves the whole group explains with this candidate in it, less the share without them. It has a direction - what Vance accounts for of DeSantis's moves is not what DeSantis accounts for of Vance's - which a link does not have, the plain link being the same read from either side. The colour is the **direct link**: green when they rise and fall together, red when one gains as the other loses, grey when it is within ±0.02 - too small to have a direction. The cards name the candidate whose moves this one accounts for most, the average, and the strongest rival and ally by that direct link (a rival only from −0.02, an ally only from +0.02), each with its plain link alongside for comparison. The subtitle gives, the other way round, how much of *this* candidate's own moves the rest of the group explain at once (R²).

Other NBs on this tab: **the candidate board** lists every candidate priced in both a primary and the general with their odds, their bits to the presidency split into nomination and general-if-nominated, and their 1D change; *thin* candidates (nomination odds under 2%) get no split. **Effective candidates** is 2^H, the **top-3 share** is the share of the suspense the three leaders carry, and **total correlation** is how much the candidates' separate "will they win?" questions overlap - zero if their odds were independent of one another.
"""
        )
        _about_h4("Standoff readings: Vance & Rubio tab")
        st.markdown(
            r"""
The **Vance & Rubio Standoff** tab answers four questions about two separate yes-or-no contracts:
1. *Will J.D. Vance announce a 2028 Republican presidential campaign,* and 
2. *Will Marco Rubio?*
We have subsequent conditional odds that Vance runs and Rubio doesn't, that Rubio runs and Vance doesn't, that both run, and that neither does. Each contract's own price gives one candidate's odds directly. The hard part is that the two prices do not, on their own, say how the two decisions hang together.

- **The four answer cards** are the four outcomes, each with a 90% interval and its change since the last completed day's close (labelled *"intraday"* when today's trading is included). The line under the chart's readout repeats all four as independence would give them.

The chart underneath has four views, chosen from its dropdown; in every one, a dashed extension carries the last completed day to the latest live reading.

- **VRS-OUTCOMES: what are the four odds, and how have they moved?** The default view, and the tab's headline as a history: all four answers — *Vance only, Rubio only, both run, neither runs*, as four lines in percent (nb: each estimate is wrapped in its 90% semi-transparent interval range, but these are very tight and hard to read, even in LOG view). Each day's point combines that day's two prices with the link between them as measured up to that day, and the four always add to 100%. 

- **VRS-BOTH: what are the odds both run, and does the link between the two decisions matter?** The "both run" answer on its own, with its 90% interval. The two references show what the link is worth. The red line is the odds **if the two decisions were unlinked**: simply Vance's odds × Rubio's odds, drawn just under the navy estimate, so wherever the two agree it shows as a red edge on either side of the navy line. The shaded band is every value the two prices alone could be consistent with, from one decision ruling the other out to the two moving in lockstep. **Where the navy estimate hugs the red line, any observed link (causal or not) is minimal. The further it sits toward the top or bottom of the band, the more the market is pricing the two decisions as helping or hurting each other.**

- **VRS-FIELD: are the two decisions linked, and is their link typical?** The navy line is the **link** (labelled *dependence ρ* elsewhere on the tab): how much the two odds move together from day to day. **It is an ordinary correlation, measured on the two contracts' daily price moves, and it runs from −1 to +1. So a negative relationship counts exactly as much informationally as a positive one.** **+1** means they always move the same way (one getting in always comes with the other getting in), **−1** that they always move opposite ways (one getting in always comes with the other sitting out), and **0** that a move in one tells you nothing about the other. The shaded band is the link's 90% interval and the dotted line marks 0. **A band straddling the dotted line means the history so far cannot tell the link from no link at all.** The dashed green line is the **GOP field mean**, the same kind of link averaged over every other pair of candidates in the "who will run?" event whom the market still treats as undecided: **if the navy line tracks it, the market is pricing Vance and Rubio like any other pair.**

- **VRS-RUN: where do the two odds come from?** The inputs: the two contracts' own prices, the odds that Vance runs and that Rubio runs, in percent, taken straight from the market with nothing to devig, because more than one candidate can run. A short vertical tick marks the closing bid and ask on the days both exist. **Everything else on the tab is built from these two lines and ρ.** It is also the only view that reaches back to the pair's first day of trading: the four answers need 180 days of history before they exist.

Other NBs and snapshots on this tab:

- **The 2×2 today** draws the four outcomes as areas that add up to 100%: the left column is Vance running, with a width equal to his odds, and the bottom part is Rubio running.

- **What dependence could do** plots each answer for every possible link, ρ from −1 to +1, so a standoff (negative) just as much as lockstep (positive). Where the curves are flat around the estimate, the answers do not hinge on it.

- **Is this pair special?** compares the Vance–Rubio dependence with the dependence between every other pair of contracts in the same Kalshi event — the field mean behind VRS-FIELD, shown pair by pair. A pair in the middle of the pack is being priced like any other two candidates.

- **The robustness table** recomputes P(both run) under every other reasonable way of measuring dependence - longer horizons, synchronized trading days, the price scale, the field average. If the rows agree, the answer does not rest on one method.

- **Mutual information** is a separate readout that feeds nothing in the answers: how many bits learning one decision tells you about the other, 0 when there is no link. The answers use the correlation ρ, not this number. **P(Rubio runs | Vance runs)** and **P(Rubio runs | Vance doesn't)** are the conditionals behind ρ.

- **The remaining readouts.** **P(both) 52-Week High / Low** are that answer's extremes over the past year, **Joint history** is the number of daily moves behind ρ, and **Days to Jan 1, 2028** counts down to the contracts' deadline.
"""
        )
        _about_h4("Other / Final NBs")
        st.markdown(
            r"""
- **Last Price** is the latest value of E: live through the most recent trade when today's hours are in, otherwise the last completed day's close. **1D Change** compares it with the prior completed day's close (it is labelled *Intraday Change* when live hours are included). **Open** is that prior close carried into midnight, and **High** and **Low** are the day's extremes of the hourly E series.

- **52-Week and All-Time High / Low** are E's extremes over the past year and over the full history. **Candidates priced** is the number of candidates with a nonzero price.

- **Entropy (bits), ¹D and ²D** are the raw numbers behind E and V: the bit count, its "equally matched candidates" equivalent (¹D), and V's "candidates with a real chance" equivalent (²D).

- **Information pace** shows the two speeds behind the "Tempo" concept: the even pace (implied) and the recent actual pace (realized), in bits per day, with the days left until the market resolves.

- **Volume** is money actually at risk, not raw trade size. Each contract is weighted by the price of its less likely side, so a 1¢ longshot counts for about a cent and a 50¢ toss-up for about fifty cents. That keeps floods of cheap longshot trading from drowning out the genuine two-way markets.
"""
        )

        st.markdown(
            '<div class="about-h3">Complete Variable Explanations</div>',
            unsafe_allow_html=True,
        )
        _about_h4("1. From trades to a closed probability field")
        st.markdown(
            r"""
Every index is a function of one object: a probability distribution $\hat p_t$ over the candidates in a race, one per completed ET calendar day (and per UTC hour for the intraday series).

- *Denoised closing price.* Kalshi's last trade alternates between a buy at the ask (`taker_side = "yes"`) and a sell at the bid (`taker_side = "no"`), so raw close-to-close changes are dominated by bid–ask bounce. For each candidate we instead use the midpoint of the last YES-taker and last NO-taker prints in the closing window (the hour before the candidate's last trade of the day), whenever both exist with a non-crossed spread no wider than $\max(0.05,\,p/2)$; otherwise the window's VWAP. Prices are forward-filled after first trade and non-positive prices are treated as untraded.

- *Closing the simplex.* Kalshi lists no "field" contract, so the prices do not sum to one. With $S_t=\sum_i p_{i,t}$:
  - **Overround ($S_t>1$): power devigging.** Take the unique $\gamma_t>1$ with $\sum_i p_{i,t}^{\gamma_t}=1$ and set $\hat p_{i,t}=p_{i,t}^{\gamma_t}$. This rescales every pairwise log-odds ratio by the same $\gamma_t$, so rankings are preserved, and because $x\mapsto x^\gamma$ bites hardest near zero it removes the excess mainly from longshots, where tick floors and favorite–longshot bias put it. Proportional devigging would instead shrink favorites too much and leave the tail overweighted.
  - **Underround ($S_t<1$): explicit residual.** Keep $\hat p_{i,t}=p_{i,t}$ and add one atom $\hat p_{\text{other},t}=1-S_t$ for unlisted candidates (or funding discounting). Merging every unlisted name into a single atom can only lower entropy (Shannon's grouping axiom), so the result is a model-free lower bound on true uncertainty, and the mapping stays continuous across $S_t=1$.

- *Completed days.* Daily series and RV use completed 24-hour New York days only, so a partial session never enters a daily bar; the hourly series (stored in UTC) and the quote strip stay live through the latest tick.

- *Volume.* Each trade is weighted $\min(p,1-p)\cdot\text{count}$, the capital genuinely at risk on a binary contract. It is symmetric between YES and NO and stops sub-penny longshot churn from dominating. Volume is context only; no index takes it as an input.

The daily downloads carry $S_t$, $\gamma_t$ and $\hat p_{\text{other},t}$ as `field_sum_raw`, `devig_gamma` and `other_mass`.
"""
        )
        _about_h4("2. The identity behind the level indices")
        st.markdown(
            r"""
If prices are martingales, $\mathbb E[\hat p_s\mid\mathcal F_{s-1}]=\hat p_{s-1}$, ending at the winner $e_W$ at $T$, then for any strictly convex $\phi$, with Bregman divergence $B_\phi(q\,\|\,p)=\phi(q)-\phi(p)-\langle\nabla\phi(p),\,q-p\rangle$:

$$\mathbb E\Big[\sum_{s=t+1}^{T} B_\phi(\hat p_s\,\|\,\hat p_{s-1})\,\Big|\,\mathcal F_t\Big]=\mathbb E[\phi(e_W)\mid\mathcal F_t]-\phi(\hat p_t)$$

The total belief revision ahead of the market is fixed, in expectation, by today's distribution. E and V are this budget under $\phi=-H$ and $\phi=\|\cdot\|_2^2$, and T's denominator is the same identity expressed per day. It is exact only for true martingales: funding costs or discounting over a multi-year horizon make raw prices drift upward unless they are normalized.
"""
        )
        _about_h4("3. Per-market indices")
        st.markdown(
            r"""
**E — Shannon dispersion (Field Openness)**

- *Mechanical:* $H_t=-\sum_{\hat p_{i,t}>0}\hat p_{i,t}\ln\hat p_{i,t}$, ${}^1D_t=e^{H_t}$ and

  $$\text{E}_t=100\,\big(1-e^{-H_t}\big)=100\,\Big(1-\frac{1}{{}^1D_t}\Big)$$

  Raw $H$ in bits and ${}^1D_t$ are reported alongside.
- *Information-theoretic:* $\phi=-H$ makes $B_\phi$ the KL divergence, so the identity reads

  $$\mathbb E\Big[\sum_{s=t+1}^{T} D_{KL}(\hat p_s\,\|\,\hat p_{s-1})\,\Big|\,\mathcal F_t\Big]=H_t$$

  $H_t$ is the expected KL information flow between now and resolution, the market's remaining information budget, and ${}^1D_t$ is its perplexity: the number of equally likely candidates that would carry the same uncertainty. E places that on a 0–100 scale with fixed anchors (0, 50 and 90 at a 1-, 2- and 10-way tie). Nothing is divided by the field size, so E's scale does not depend on how many contracts are listed, and a new listing, which only ever adds uncertainty, can only raise E.

**V — Gini–Simpson variance (Frontrunner(s)-ness)**

- *Mechanical:*

  $$\text{V}_t=100\Big(1-\sum_i\hat p_{i,t}^2\Big)=100\sum_i\hat p_{i,t}\big(1-\hat p_{i,t}\big)=100\Big(1-\frac{1}{{}^2D_t}\Big),\qquad {}^2D_t=\frac{1}{\sum_i\hat p_{i,t}^2}$$

- *Information-theoretic:* $\phi=\|\cdot\|_2^2$ makes $B_\phi$ the squared Euclidean distance, so

  $$\mathbb E\Big[\sum_{s=t+1}^{T}\|\hat p_s-\hat p_{s-1}\|_2^2\,\Big|\,\mathcal F_t\Big]=\sum_i\hat p_{i,t}\big(1-\hat p_{i,t}\big)$$

  $\text{V}_t/100$ is the expected sum of squared steps of the probability vector before settlement — the "Gini–Simpson variance" of the chart label — equivalently the trace of the terminal multinomial covariance, $1-\text{HHI}$, or the probability that two odds-weighted draws disagree on the winner. Because ${}^1D_t\ge{}^2D_t$, $0\le\text{V}_t\le\text{E}_t<100$, with equality only for a uniform field. The gap is the uncertainty in the longshot tail beyond the top contenders.

**RV7 / RV30 — Fisher–Rao velocity (repricing speed)**

- *Mechanical:* score each consecutive daily pair by the geodesic distance

  $$d_t=2\arccos\Big(\sum_i\sqrt{\hat p_{i,t}\,\hat p_{i,t-1}}\Big)\in[0,\pi],\qquad \text{RV}_{k,t}=\sqrt{365\cdot\operatorname{EWMA}_k\!\left(d^2\right)_t}$$

  for $k\in\{7,30\}$ (minimum 4 and 10 observations), in $\text{radians}/\sqrt{\text{year}}$.
- *Information-theoretic:* by Čencov's theorem Fisher–Rao is the only Riemannian metric on the simplex that is invariant under sufficient statistics, so it scores the field's move as one constrained object rather than candidate by candidate. For small steps $d_t^2\approx\sum_i(\Delta\hat p_i)^2/\hat p_i\approx 2\,D_{KL}(\hat p_t\,\|\,\hat p_{t-1})$, which ties it to E's budget: $\text{RV}^2/(2\ln 2)$ is approximately annualized bits of KL flow. The same form explains its behavior at the edges: a move from 1¢ to 2¢ counts as real, a one-point wobble at 50¢ barely registers, and nothing blows up or needs clipping at $\hat p=0$.
- *Smoothing:* zero-mean RMS, because a multi-day repricing trend is signal rather than a mean to subtract; exponential weights react at once to a discrete shock (a withdrawal, a debate) and fade without the day-8 and day-31 cliffs of a rectangular window; 365 because these markets trade weekends.

**T7 / T30 — Information Tempo (weighted repricing speed)**

- *Mechanical:*

  $$\lambda_{\text{imp},t}=\frac{H^{\text{bits}}_t}{\max(T-t,\,1)},\qquad \lambda_{\text{real},k,t}=\operatorname{EWMA}_k\big(4\,\text{JSD}_{\text{bits}}(\hat p_s,\hat p_{s-1})\big)_t,\qquad \text{T}_{k,t}=\frac{\lambda_{\text{real},k,t}}{\lambda_{\text{imp},t}}$$

  where $T$ is the contract's resolution date.
- *Information-theoretic:* the identity above says $H^{\text{bits}}_t$ bits of KL flow are still to come, so $\lambda_{\text{imp}}$ is the pace that spreads them evenly to resolution. The numerator uses Jensen–Shannon divergence because it is symmetric, bounded in $[0,1]$ bit, and finite when a candidate enters from zero — where one-step KL does not exist — while $4\,\text{JSD}\to D_{KL}$ as steps shrink.
- *Reading:* $1.0\times$ is even pace. Above it, the recent pace would overshoot the remaining budget if sustained: movement in excess of what resolution requires (excess belief movement; Augenblick & Rabin 2021), typical at long horizons. Below it, the market will have to move faster later, in expectation, than it is moving now.
"""
        )
        _about_h4("4. Cross-market indices (X28)")
        st.markdown(
            r"""
Every G28VIX candidate is matched by name to D28VIX or to R28VIX; names in neither, names in both, and the residual atom go to Other. The series run over the days all three markets share.

**G28-SPLIT — chain-rule decomposition.** With $P_b=\sum_{i\in b}\hat p^G_i$ for $b\in\{\text{Dem},\text{Rep},\text{Other}\}$:

$$H(G)=\underbrace{H(P_{\text{Dem}},P_{\text{Rep}},P_{\text{Other}})}_{\text{Party/Bloc}}+\underbrace{\sum_b P_b\,H\big(\hat p^G_{\cdot\mid b}\big)}_{\text{Primaries}}$$

- *Mechanical:* the identity is exact, so the components add to **Total Uncertainty**, which is G28VIX's own entropy in bits. **General Election Uncertainty** (Party/Bloc) is the entropy of the bloc shares and **Primary Uncertainty** (Primaries) their probability-weighted average of G28VIX's within-bloc entropies. Also reported: $H(\hat p^G_{\cdot\mid\text{Dem}})$ and $H(\hat p^G_{\cdot\mid\text{Rep}})$ — the general-election market's view of each nomination, not the primary market's — and **Party Share of Total** $=100\,H(\text{Bloc})/H(G)$.
- *Information-theoretic:* the chain rule of entropy. Identifying the winner takes two questions, which bloc and then who within it, and the split is the entropy carried by each. **Party Share of Total** is the fraction of general-election uncertainty that is inter-party.

**G28-PARTY — two-party toss-up-ness $H_2$.**

- *Mechanical:* $H_2=h\big(P_{\text{Dem}}/(P_{\text{Dem}}+P_{\text{Rep}})\big)\in[0,1]$ bit, the binary entropy function of the two-party split, reported with the two-party shares themselves.
- *Information-theoretic:* the entropy of the winning party conditional on the winner being a Democrat or a Republican. It discards the residual and the within-party question, leaving exactly one bit when the blocs are even and zero when one is certain. As nominations settle and Primary Uncertainty goes to zero, $H_2$ becomes most of what is left; until then Total Uncertainty is the larger number, because it still carries the nominee question.

**ELECT-KL — electability divergence.**

- *Mechanical:* for party $b$, renormalize $\hat p^G$ over the candidates shared with that party's primary market to get $q=\hat p^G_{\cdot\mid b}$, renormalize the primary field over the same candidates to get $p$, and compute

  $$\text{ELECT-KL}_b=D^{\text{bits}}_{KL}(q\,\|\,p)=\sum_i q_i\log_2\frac{q_i}{p_i}$$

  This needs at least two shared, positively priced candidates. **Combined KL** is the $P_b$-weighted mean over the two parties.
- *Information-theoretic:* Bayes' rule gives $q_i\propto p_i\,r_i$ with $r_i=P(\text{Pres}\mid\text{Nom}=i)$, so

  $$\text{ELECT-KL}_b=\mathbb E_q[\log_2 r]-\log_2\mathbb E_p[r]\ge 0$$

  That is the general-election market's expected log-electability minus the log of the party's average electability under primary weights. It is zero if and only if every candidate is equally electable; otherwise it is the information gained about the eventual president by ranking the party's candidates as the general-election market does rather than as the primary does. The candidate table reports $r_i$ directly as $\hat p^G_i/\hat p^{\text{Primary}}_i$, under **Wins if nominated**. These are separate markets, so part of any divergence is cross-market inconsistency rather than a true electability signal.

**TEMPO-ALL (Weighted Repricing Rate).** The three markets' T30 series over their common days. No new math; a convenience overlay.
"""
        )
        _about_h4("5. Vance–Rubio Standoff (VRS)")
        st.markdown(
            r"""
Kalshi's event `KX2028RRUN-28` lists one binary contract per candidate ("announces a presidential campaign to contest the Republican nomination … before Jan 1, 2028"); the contracts are not mutually exclusive, so nothing is devigged. For the pair (Vance, Rubio) let $M_t$ and $N_t$ be the denoised YES closes, live through the latest tick. They are the marginals $P(A\mid\mathcal F_t)$ and $P(B\mid\mathcal F_t)$.

- *Identification.* The marginals alone bound the joint only through the Fréchet–Hoeffding envelope $\max(0,\,M+N-1)\le P(A\cap B)\le\min(M,N)$.

- *Martingale product rule.* $M_TN_T = M_tN_t + \sum_{s>t}\big(M_{s-1}\Delta N_s + N_{s-1}\Delta M_s + \Delta M_s\Delta N_s\big)$ and the first two sums have zero conditional expectation, so

  $$P(A\cap B\mid\mathcal F_t) = M_tN_t + \mathbb E\Big[\sum_{s>t}\Delta M_s\,\Delta N_s\,\Big|\,\mathcal F_t\Big]$$

  The joint is the product of the marginals plus the remaining quadratic covariation of the two price paths — the cross-contract analogue of the variance budget behind V — which is why dependence can be read off the realized co-movement of the two prices.

- *Estimating dependence.* On the probit scale $z_t=\Phi^{-1}(M_t)$ a diffuse-information price is homoskedastic, so the Pearson correlation $\hat\rho$ of the daily innovations $\Delta z_V$, $\Delta z_R$ over the full joint history estimates the correlation of the two decisions' latent propensities — the tetrachoric correlation of the $2\times2$ table. Its 90% interval comes from a seeded circular block bootstrap (10-day blocks, 2,000 resamples); $\hat\rho$ is published once 180 joint days exist, and the expanding band scales that precision by history length. This is genuine co-movement, not an information measure: $\hat\rho\in[-1,1]$, and a negative estimate — one entry crowding the other out — enters the joint exactly as a positive one does. Mutual information is reported alongside but feeds nothing.

- *The joint.* A Gaussian copula

  $$P(A\cap B)=\Phi_2\big(\Phi^{-1}(M),\,\Phi^{-1}(N);\,\hat\rho\big),\qquad P(A\cap B^c)=M-P(A\cap B),$$

  $$P(A^c\cap B)=N-P(A\cap B),\qquad P(A^c\cap B^c)=1-M-N+P(A\cap B)$$

  with $\Phi_2$ in Owen's integral form (64-node Gauss–Legendre; closed forms at $\hat\rho=\pm1$). It matches the marginals exactly and nests independence ($\hat\rho=0$) and both Fréchet bounds ($\hat\rho=\pm1$).

- *Intervals.* Each answer's interval is the corner search over $\hat\rho$'s interval and each marginal's quote $\pm$ half the closing bid–ask spread; every outcome is monotone in its three arguments.

- *Robustness.* Newey–West long-run correlations (5- and 10-day bandwidth) undo the bid–ask-bounce attenuation of thin closes; 5- and 21-day overlapping innovations, both-traded days only, the price scale and a trailing 180-day window probe horizon and sample. The *field mean* is the average pairwise dependence across every contract in the event traded on ≥ 60 days with an expanding median price in $[0.10,\,0.92]$ (block-bootstrap interval over those pairs), and the pair's percentile rank within it says whether Vance–Rubio is priced like any other pair.

**The four chart views.** Each re-plots the daily table and shares the volume bars (the pair's pooled risk dollars) and the dashed extension to the live reading.

- **VRS-OUTCOMES: the 2×2 as four series.**
  - *Composition:* the four cells in percent, $100\,P_t(A\cap B^c)$, $100\,P_t(A^c\cap B)$, $100\,P_t(A\cap B)$ and $100\,P_t(A^c\cap B^c)$, each from that day's $M_t,N_t$ and the $\hat\rho_t$ in force, banded by the same cells at the edges of $\hat\rho_t$'s interval; they sum to 100 at every date.
  - *Purpose:* the answers as a history rather than a snapshot: where probability has moved between cells, and how fast the intervals contract as joint history accrues.
- **VRS-BOTH: one cell against its two references.**
  - *Composition:* $100\,P_t(A\cap B)$ with its band, the odds if the two decisions were unlinked, $100\,M_tN_t$, and the Fréchet envelope $\big[\,100\max(0,\,M_t+N_t-1),\;100\min(M_t,N_t)\,\big]$ — every value the marginals alone permit, from perfect opposition to perfect lockstep — as a shaded region.
  - *Purpose:* $P(A\cap B)$ is the only cell that depends on $\hat\rho$; the other three are it plus a marginal. One panel therefore carries the whole dependence correction — the gap to the unlinked line, upward for $\hat\rho>0$ and downward for $\hat\rho<0$ — set against the width of what the marginals alone leave open.
- **VRS-FIELD: the link, and the pair against the event.**
  - *Composition:* $\hat\rho_t$ — the expanding Pearson correlation of the two contracts' daily probit innovations, from the 180th joint day — with its Fisher-$z$ band and the line at 0, plus the field mean $\bar\rho_t$: the equal-weighted average pairwise probit-innovation correlation over every contract in the event that by $t$ has traded on ≥ 60 days and has an expanding median price in $[0.10,\,0.92]$, each pair needing ≥ 60 paired innovations.
  - *Purpose:* the link itself. Its sign says whether the market prices the decisions as helping or hurting each other, and its band how precisely the history pins that down — contracting at roughly $n_t^{-1/2}$, and while it spans 0 the link is indistinguishable from none. $\bar\rho_t$ is the benchmark: what dependence between two run decisions looks like in general, so the pair's distance from it is the evidence on whether Vance–Rubio is priced as a special relationship.
- **VRS-RUN: the marginals.**
  - *Composition:* $100\,M_t$ and $100\,N_t$, the denoised YES closes (closing-window midpoint or VWAP, forward-filled after first trade), each with a vertical marker spanning the closing bid–ask where one exists, extended to the live tick.
  - *Purpose:* the inputs, undevigged because the contracts are independent binaries. Every other number on the tab is a function of these two lines and $\hat\rho$, and this is the only view over the full joint history — the cells begin where $\hat\rho$ does.

- *Reading.* $\hat\rho>0$: the market moves the two decisions together; $\hat\rho<0$: a standoff. Mutual information $I(A;B)$ and the conditionals $P(B\mid A)$, $P(B\mid A^c)$ come off the same table. These are thin markets (about three prints a day between the pair; closes are carried forward on untraded days), so dependence is the least precise ingredient on the page — the sensitivity chart gives every answer for any $\hat\rho\in[-1,1]$.
"""
        )
        _about_h4("6. Candidate Entropy (CE)")
        st.markdown(
            r"""
Built from the same three closed fields, one per completed NY day; no new data.

**Per-candidate bits.** For a candidate $i$ with nomination odds $n_i=\hat p^{\text{nom}}_i$ and presidency odds $g_i=\hat p^{G}_i$:

$$\text{PRES}_i=-\log_2 g_i,\qquad \text{NOM}_i=-\log_2 n_i,\qquad \text{GEN|NOM}_i=-\log_2 q_i,\qquad q_i=\frac{g_i}{n_i}$$

so $\text{PRES}=\text{NOM}+\text{GEN|NOM}$ exactly: the chain rule for surprisals, $-\log P(A\cap B)=-\log P(B)-\log P(A\mid B)$. $q_i=P(\text{pres}\mid\text{nom})$ is the implied electability behind X28's ELECT-KL; it is published only when $n_i\ge 0.02$ and $g_i\le n_i$.

- *Mechanical:* a candidate's bits are surprisals, not the binary entropy $h(\hat p_i)$, which is largest at 50% and identical at 5% and 95%. What adds up across stages is $-\log_2\hat p$.
- *Information-theoretic:* $-\log_2\hat p_i$ is the information learning that candidate $i$ wins would deliver; **suspense carried** $c_i=\hat p_i\cdot\text{bits}_i$ is its expected value, the $i$-th term of the race's entropy, so $\sum_i c_i=H$ in bits. CE-SHARE stacks the $c_i$ (the eight most liquid itemised, the rest of the board and the unlisted residual bucketed) and its top edge is E's bit count.

**Co-movement.** For a group of liquid candidates, the daily innovations $\Delta z_{i,t}$ on the probit scale $z=\Phi^{-1}(\hat p)$, as in VRS:

- *Raw $\hat\rho_{ij}$* (the grid's **plain link**): the Pearson correlation of $\Delta z_i$ and $\Delta z_j$ over the window.
- *Partial $\hat\rho_{ij\cdot S}$* (the grid's **direct link**): $-\omega_{ij}/\sqrt{\omega_{ii}\omega_{jj}}$ from the precision matrix $\Omega=C^{-1}$ of the group's correlation matrix — the link between $i$ and $j$ with every other member held fixed. A pair that moves together only through a third candidate shows a large plain link and a small direct one: the one-against-many reading.
- *$R^2_i$:* $1-1/(C^{-1})_{ii}$, the multiple correlation of $\Delta z_i$ on all the others — the share of $i$'s moves the group explains at once.
- *Unique share $U_{ij}$:* $R^2_j-R^2_{j\setminus i}$, the share of $j$'s moves the group explains with $i$ in it less the share without $i$ — the squared semipartial correlation: what $i$ alone accounts for of $j$. By the precision matrix, $U_{ij}=\dfrac{1}{\omega_{jj}-\omega_{ij}^2/\omega_{ii}}-\dfrac{1}{\omega_{jj}}$ (the build checks both routes agree). Unlike a link it has a direction, $U_{ij}\ne U_{ji}$, the two being measured from different baselines; and since the others are held fixed it is not a part of the plain link's $\hat\rho^2$ and can exceed it. CE-ONE's bars are $100\,U_{ij}$, in points.
- *Intervals and groups:* a seeded circular block bootstrap (1,000 resamples, 10-day blocks, 90%); a link is published after 120 paired days. A cell's fill is always its value; its figure is bold where the plain link's interval leaves zero out, regular where it cannot, in one solid colour (a direct link has no interval of its own: bold when $|\hat\rho|\ge 2/\sqrt n$). Groups are the eight most liquid candidates of each race and the leading six Democrats against the leading six Republicans; windows are 6 months, 1 year and all. Liquid means ever priced at 5¢ or better on 100 days.
- *Reading:* $\hat\rho<0$, the market trades the two as competing for the same voters; $\hat\rho>0$, as rising and falling together. These are realized co-movements of thin closes (carried forward on untraded days), not causation: nothing here says which candidate moved first.
"""
        )
        _about_h4("7. Final NBs, Display fields")
        st.markdown(
            r"""
- *Quote table.* One row per index on the Volatility Indices tab. **Last Price** is the latest E, live if today's hourly data extends past the last completed day and otherwise the last completed close. **1D Change** is against the prior completed close, **Open** is that close carried into midnight, and **High** / **Low** are the extremes of the hourly E series for the day, open included. **Last Updated** is the timestamp of the most recent trade. The X28 strip headlines toss-up-ness ($H_2$) with its 1-day change.

- *Readout.* **52-Week and All-Time High / Low** are E's extremes over the trailing year and the full history. **Entropy (bits)** is $H_t/\ln 2$; **¹D** and **²D** are the effective field and the effective contenders; **Candidates priced** counts $\hat p>0$. **Implied and realized bits per day** are $\lambda_{\text{imp},t}$ and $\lambda_{\text{real},30,t}$, and **days to resolution** is $T-t$. On X28, **common days** is the length of the shared history and **overlap** is the number of candidates matched to each party's primary.

- *Standoff cards.* Each of the four answers is shown with its 90% interval and a change labelled **Intraday** (against the last completed close, when the latest tick is from the current day) or **1D** (against the prior close). **Joint history** is the number of daily innovations behind $\hat\rho$, and **Fréchet bounds on P(both)** is the envelope the marginals alone permit. The readout adds the two marginals, **P(both) 52-Week High / Low** (that answer's extremes over the trailing year's closes) and **Days to Jan 1, 2028** (calendar days to the deadline).

- *Candidate Entropy tab.* The three **suspense** cards are each race's $H$ in bits with its 1D change — the number behind E, on its own scale. The **candidate board** lists every candidate priced in both a primary and the general: nomination and presidency odds, **Wins if nominated** ($q_i$), **Bits to the presidency** split into nomination and general-if-nominated (grey and unsplit for *thin* candidates, whose nomination odds are under 2%), **Suspense carried** ($c_i$ against the presidency) and the 1D change in presidency odds, in points. The readout adds **Effective candidates** ($2^H$), the **leader's share** and **top-3 share** of the suspense and **total correlation** $\sum_i h(\hat p_i)-H$, and names the links of the window that can be told from zero. **CE-ONE**'s bars and cards are on the direct link, its bars in points of the other candidate's moves ($100\,U_{ij}$), its rival and ally cards with the plain link alongside; **CE-DEP**'s fill is the link's value on one red–white–green scale and its figure says whether the link can be told from zero.
"""
        )


# ── tabs: About + the indices on one chart + Cross-Market + Candidate + Standoff ─
all_tabs = st.tabs(
    ["About",
     "Volatility Indices · " + " / ".join(MARKETS[key].index_name for key in MARKETS),
     "Cross-Market · Party vs. Primary & Electability",
     "Candidate Entropy",
     "Mark's Vance & Rubio Standoff"]
)
about_tab, indices_tab, cross_tab, cand_tab, standoff_tab = all_tabs

with about_tab:
    render_about_panel()
with indices_tab:
    render_indices_panel()
with cross_tab:
    render_crossmarket_panel()
with cand_tab:
    render_candidate_panel()
with standoff_tab:
    render_standoff_panel()


# ── footer ───────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="coboe-footer">
  <div>© 2026 CoBOE · Conrad's Board of Options Entropy</div>
</div>
""",
    unsafe_allow_html=True,
)