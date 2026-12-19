"""CoBOE — Political Index Dashboard (the deployed page).

One page, three CoBOE volatility indices — D28VIX (2028 Democratic
presidential primary), R28VIX (2028 Republican presidential primary), and
G28VIX (next presidential election) — rendered as tabs, with a family strip
showing every index's last value + daily change above them. Each tab is a
full panel: quote strip, interactive chart with volume bars, readout grid,
and per-market fine print.

Data comes from the committed per-market caches (built by
`python -m pipeline.bootstrap`, refreshed daily by `python -m pipeline.update`
via GitHub Actions — see PRD.md). The market registry lives in
pipeline/config.py; this app adds nothing market-specific.

Run (repo root):  .venv/bin/streamlit run app/coboe_dashboard.py
Deploy: Streamlit Community Cloud, main file app/coboe_dashboard.py (see
specs/tech-spec-4-deployment.md).
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:                 # so `pipeline` is importable
    sys.path.insert(0, str(REPO_ROOT))             # both locally and on Streamlit Cloud
from pipeline.config import CROSSMARKET_PATHS, MARKETS, TZ   # noqa: E402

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
@st.cache_data(ttl="1h")
def load_market(key: str):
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


@st.cache_data(ttl="1h")
def load_crossmarket():
    """(daily_df, stats_dict) for cross-market decomposition & electability,
    or None if not yet built."""
    if not CROSSMARKET_PATHS["daily"].exists() or not CROSSMARKET_PATHS["stats"].exists():
        return None
    df = pd.read_parquet(CROSSMARKET_PATHS["daily"])
    stats = json.loads(CROSSMARKET_PATHS["stats"].read_text())
    if df.index.tz is not None:
        df.index = df.index.tz_convert(TZ).normalize().tz_localize(None)
    return df, stats


def variants(m) -> dict[str, tuple[str, bool]]:
    """Variant menu: display label → (column, has intraday hourly data?)."""
    ix = m.index_name
    return {
        f"{ix}-E · Shannon dispersion": (f"{ix}_E", True),
        f"{ix}-V · Gini–Simpson variance budget": (f"{ix}_V", True),
        f"{ix}-RV30 · 30d Fisher-Rao velocity": (f"{ix}_RV30", False),
        f"{ix}-RV7 · 7d Fisher-Rao velocity": (f"{ix}_RV7", False),
        f"{ix}-T30 · 30d information tempo (× pace)": (f"{ix}_T30", False),
        f"{ix}-T7 · 7d fast information tempo (× pace)": (f"{ix}_T7", False),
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
.fam-strip {
    display: flex; flex-wrap: wrap; gap: 10px;
    margin: 0 0 22px;
}
.fcard {
    flex: 1 1 220px; display: flex; align-items: baseline; gap: 10px;
    padding: 10px 14px; border-radius: 4px; box-sizing: border-box;
    background: #F5F6F8; border: 1px solid GRID_X;
}
.fcard .fn { font: 600 14px Inter, sans-serif; color: NAVYTEXT_X; }
.fcard .fv { font: 600 24px/1 Inter, sans-serif; white-space: nowrap; }
.fcard .fc { font: 600 13px Inter, sans-serif; white-space: nowrap; }
.fcard .fd { font: 400 11px 'Open Sans', sans-serif; color: #8d93a3;
             margin-left: auto; white-space: nowrap; }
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
    display: flex; align-items: center; gap: 18px;
    font: 400 11px 'Open Sans', sans-serif; color: #666; padding-top: 4px;
}
.lg { display: inline-flex; align-items: center; gap: 6px; }
.lg-line { width: 18px; height: 2px; background: GREEN_X; display: inline-block; }
.lg-bar { width: 10px; height: 8px; background: VOLBAR_X; opacity: .75;
          display: inline-block; }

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
"""

st.markdown(
    "<style>"
    + css(NAVY=NAVY, NAVYTEXT=NAVY_TEXT, GRAYCARD=GRAY_CARD, REDBG=RED_BG,
          REDTEXT=RED_TEXT, GREEN=GREEN, BLUE=BLUE, INK=INK, GRID=GRID,
          VOLBAR=VOL_BAR)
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
                f'<span class="fd">{RACE_BLURB[key]}</span>'
                f'<span class="fc" style="color:#8d93a3">bootstrap pending</span></div>')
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


# ── one full market panel (a tab's content) ────────────────────────────────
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


def render_market_panel(key: str) -> None:
    m = MARKETS[key]
    data = load_market(key)
    if data is None:
        st.info(f"{m.index_name} ({RACE_BLURB[key]}) is bootstrapping — "
                f"its panel appears once its data lands in the repo.")
        return
    daily, hourly, vol_daily, vol_hourly, S = data
    frames = (daily, hourly, vol_daily, vol_hourly)
    ix = m.index_name
    VARIANTS = variants(m)
    last_tick = pd.Timestamp(S["last_tick"]).strftime("%Y-%m-%d T: %H:%M:%S")
    eff_f = S.get("eff_field", float(np.exp(S["entropy_bits"] * np.log(2.0))))
    eff_c = S.get("eff_contenders", 1.0 / max(1.0 - S[f"{ix}_V"] / 100.0, 1e-9))

    # panel: index name + quote strip
    chg_cls = "qcard-down" if S["change"] < 0 else "qcard-up"
    chg_label = "Intraday Change:" if S.get("has_live_intraday") else "1D Change:"
    st.markdown(
        f"""
<div class="h2-name">CoBOE Volatility Index<span class="tkr">{ix}</span></div>
<div class="quote-strip">
  <div class="qcard qcard-last" title="Latest {ix}-E level (0–100 N-invariant Shannon dispersion scale) as of Last Updated">
    <div class="ql">Last Price:</div>
    <div class="qv">{S['last_value']:.2f}</div>
  </div>
  <div class="qcard {chg_cls}" title="Change vs. prior completed NY day close ({S['prev_date']})">
    <div class="ql">{chg_label}</div>
    <div class="qv">{S['change']:+.2f} ({S['change_pct']:+.2f}%)</div>
  </div>
  <div class="qstats">
    <div class="qrow">
      <div>High: <b>{S['high']:.2f}</b></div>
      <div>Open: <b>{S['open']:.2f}</b></div>
      <div>Low: <b>{S['low']:.2f}</b></div>
      <div>Prev Close: <b>{S['prev_value']:.2f}</b></div>
    </div>
    <div class="qlast">Last Updated: <b>{last_tick}</b></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # zoom selection (state per market — tabs render together)
    zw1, zw2 = st.columns([0.55, 8], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
    with zw2:
        zoom_choice = st.radio("Zoom", ZOOMS, index=7, horizontal=True,
                               key=f"zoom_{key}", label_visibility="collapsed")

    # chart header row: variant | volume legend | scale | spacer | download
    lw1, lw2, lw3, lw4, lw5 = st.columns([2.3, 0.8, 1.15, 1.9, 1.0],
                                        gap="small", vertical_alignment="center")
    with lw1:
        variant_label = st.selectbox(f"{ix} index", list(VARIANTS), index=0,
                                    key=f"variant_{key}",
                                    label_visibility="collapsed")
        variant_col, hourly_ok = VARIANTS[variant_label]
        variant_name = variant_label.split(" ·")[0]
        idx_s, vol_s, x0, x1, freq = window(frames, ix, zoom_choice,
                                           variant_col, hourly_ok)
    with lw2:
        st.markdown(
            """
<div class="chart-legend">
  <span class="lg"><span class="lg-bar"></span>Volume ($)</span>
</div>
""",
            unsafe_allow_html=True,
        )
    with lw3:
        scale_choice = st.radio("Scale", ["Linear", "Log"], index=0,
                                horizontal=True, key=f"scale_{key}",
                                label_visibility="collapsed")
    with lw4:
        pass  # flexible spacer — keeps controls left, download right
    with lw5:
        st.download_button(
            "Download ↓", key=f"dl_{key}",
            data=idx_s.rename(variant_name).to_csv(),
            file_name=f"{variant_name}_{zoom_choice}.csv", mime="text/csv",
        )
    # v2 (more markets than tabs): restore the index-selector chip + Compare
    # button here — <span class="chip"><b>{ix}</b><span class="x">×</span></span>
    crit = st.session_state.get(f"crit_{key}", False)

    # chart
    if idx_s.empty:
        st.info(f"No {variant_name} observations in the selected {zoom_choice} window.")
        return
    end_ts, end_val = idx_s.index[-1], float(idx_s.iloc[-1])
    bar_ms = (3600 * 1000 if freq == "h" else 86400 * 1000) * 0.62
    vol_cap = max(float(vol_s.quantile(0.98)) if len(vol_s) else 1.0, 1.0)
    log_scale = scale_choice == "Log"

    is_tempo = variant_col.endswith(("_T30", "_T7"))
    val_sfx = "×" if is_tempo else ""
    fig = go.Figure()
    fig.add_bar(
        x=vol_s.index, y=vol_s.values, name="Volume ($)",
        marker_color=VOL_BAR, marker_opacity=0.5,
        width=bar_ms, yaxis="y2",
        hovertemplate="$%{y:,.0f} traded<extra></extra>",
    )
    fig.add_scatter(
        x=idx_s.index, y=idx_s.values, name=variant_name,
        mode="lines+markers" if len(idx_s) < 3 else "lines",
        marker=dict(size=5, color=GREEN),
        line=dict(color=GREEN, width=2), connectgaps=True,
        fill="tozeroy" if not log_scale else None,
        fillcolor="rgba(0,135,29,0.05)",
        hovertemplate=f"{variant_name} %{{y:.2f}}{val_sfx}<extra></extra>",
    )
    if is_tempo:
        fig.add_hline(
            y=1.0, line_dash="dot", line_color="#8d93a3", line_width=1.2,
            annotation_text="1.0× steady-state pace",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#666"),
        )
    fig.add_annotation(
        x=end_ts, y=end_val, text=f"{end_val:.2f}{val_sfx}", showarrow=False,
        bgcolor=GREEN, font=dict(color="#fff", size=11), borderpad=3,
        xanchor="right", yanchor="bottom", yshift=14,
    )
    fig.add_annotation(
        x=0.985, xref="paper", y=0.93, yref="paper", text="CoBOE",
        showarrow=False,
        font=dict(size=34, color="#DEDEDE", family="Source Sans 3, sans-serif"),
        xanchor="right",
    )
    if crit:
        fig.add_vrect(
            x0=S["crit_start"], x1=S["crit_end"],
            fillcolor="rgba(102,133,194,0.18)", line_width=0,
            annotation_text="critical period", annotation_font_size=10,
            annotation_font_color="#6680A8",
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

    # log mode logs BOTH axes; explicit ranges (plotly log autorange
    # misbehaves with overlaid axes); guard against all-zero series
    y1_extra, y2_extra = {}, {}
    if log_scale:
        pos_idx = idx_s[idx_s > 0]
        lo = max(float(pos_idx.min()), 1e-2) if len(pos_idx) else 1e-2
        hi = max(float(idx_s.max()), lo * 1.1)
        y1_extra = {"range": [np.log10(lo * 0.97), np.log10(hi * 1.03)]}
        pos = vol_s[vol_s > 0]
        if len(pos):
            y2_extra = {"range": [np.log10(float(pos.min()) * 0.7),
                                  np.log10(float(pos.max()) * 1.15)]}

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

    # index readout
    t30_v = S.get(f"{ix}_T30")
    t7_v = S.get(f"{ix}_T7")
    t30_str = f"{t30_v:.2f}×" if t30_v is not None else "—"
    t7_str = f"{t7_v:.2f}×" if t7_v is not None else "—"
    imp_bd = S.get("implied_bits_day")
    real_bd = S.get("realized_bits_day_30")
    days_left = S.get("days_to_resolution")
    pace_note = (f"<div>information pace: implied {imp_bd:.4f} vs. 30d realized "
                 f"{real_bd:.4f} bits/day · {days_left:,} days to resolution</div>"
                 if imp_bd is not None and real_bd is not None and days_left is not None
                 else "")
    daily_note = (f"completed daily series through {S['last_date']} · "
                  f"live quote {S['live_date']}"
                  if S.get("has_live_intraday")
                  else f"completed daily series through {S['last_date']}")
    st.markdown(
        f"""
<div class="readout-title">{ix} Index Readout</div>
<div class="readout-grid">
  <div><span class="rl">{ix}-E · Shannon dispersion</span><b>{S['last_value']:.2f}</b></div>
  <div><span class="rl">{ix}-V · Gini–Simpson (L2)</span><b>{S[f'{ix}_V']:.2f}</b></div>
  <div><span class="rl">{ix}-RV30 · 30d Fisher-Rao</span><b>{S[f'{ix}_RV30']:.2f}</b></div>
  <div><span class="rl">{ix}-RV7 · 7d Fisher-Rao</span><b>{S[f'{ix}_RV7']:.2f}</b></div>
  <div><span class="rl">{ix}-T30 · 30d info tempo</span><b>{t30_str}</b></div>
  <div><span class="rl">{ix}-T7 · 7d info tempo</span><b>{t7_str}</b></div>
  <div><span class="rl">Entropy (bits) · ¹D = {eff_f:.1f}</span><b>{S['entropy_bits']:.2f}</b></div>
  <div><span class="rl">52 Week High</span><b>{S['w52_high']:.2f}</b></div>
  <div><span class="rl">52 Week Low</span><b>{S['w52_low']:.2f}</b></div>
  <div><span class="rl">All-Time High</span><b>{S['all_high']:.2f}</b></div>
  <div><span class="rl">All-Time Low</span><b>{S['all_low']:.2f}</b></div>
  <div><span class="rl">Candidates priced</span><b>{S['n_priced']}</b></div>
</div>
<div class="readout-note">
  <div>{daily_note} · last tick {last_tick} ET</div>
  {pace_note}
  <div>{S['n_trades_total']:,} trades across {S['n_candidates']} candidate contracts · ¹D = {eff_f:.1f} eff. field · ²D = {eff_c:.1f} eff. contenders</div>
  <div>{m.resolution_note}</div>
</div>

<div class="fine">
The CoBOE Volatility Index ({ix} — the VIX of {m.event_title.lower()})
measures the uncertainty priced into {RACE_TEXT[key]}. Where the CBOE VIX
aggregates a strip of SPX options into 30-day implied volatility, {ix}
aggregates the full field of candidate contracts into model-free
information-theoretic readings on a denoised, closed probability simplex
(closing-window bid-ask midpoints/VWAP, Power devigging for overround, and
explicit unlisted residual mass for underround): {ix}-E,
100&thinsp;&middot;&thinsp;(1&minus;e<sup>&minus;H(p&#770;)</sup>), an
N-invariant Shannon dispersion scale (0&ndash;100, paired with raw entropy
H in bits and effective field size <sup>1</sup>D&nbsp;=&nbsp;e<sup>H</sup>);
{ix}-V, 100&thinsp;&middot;&thinsp;(1&minus;&Sigma;&nbsp;p&#770;<sub>i</sub><sup>2</sup>)
= 100&thinsp;&middot;&thinsp;&Sigma;&nbsp;p&#770;<sub>i</sub>(1&minus;p&#770;<sub>i</sub>),
the Gini&ndash;Simpson / L2 martingale variance budget still on the table;
{ix}-RV30/{ix}-RV7, annualized EWMA Fisher&ndash;Rao geodesic simplex
velocities in radians/&radic;year over 30- and 7-day spans; and
{ix}-T30/{ix}-T7, Information Tempo (realized EWMA bits/day divided by
steady-state implied bits/day H/(T&minus;t), where 1.0&times; is exact
martingale schedule pace). Daily bars reflect completed 24-hour
America/New_York calendar days; 1D/5D charts and the quote strip extend
live through the latest tick. Volume bars show symmetric minority-side
risk dollars traded, min(p,&thinsp;1&minus;p)&thinsp;&middot;&thinsp;count,
which preserves YES/NO symmetry while filtering sub-penny longshot contract
churn. {ORDINAL[key]} in CoBOE's political-data family &mdash; more races
to come. CoBOE is an affectionate tribute to Cboe Global Markets and to
Conrad; it is not affiliated with, endorsed by, or in any way aware of Cboe
Global Markets, any prediction market, or any candidate. Nothing here is
investment advice.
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
ORDINAL = {"d28vix": "D28VIX is the eldest index",
           "r28vix": "R28VIX is the second index",
           "g28vix": "G28VIX is the third index"}


# ── cross-market panel (Party vs. Primary decomposition & Electability) ──────
CM_ZOOMS = ["1m", "3m", "6m", "YTD", "1y", "All"]
CRIMSON = "#C62828"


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
        f"<thead><tr><th>Candidate</th><th class='num'>Primary p̂</th>"
        f"<th class='num'>General p̂</th><th class='num'>P(Pres | Nom)</th></tr></thead>"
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
  <div class="qcard qcard-last" title="Pure two-party general-election entropy H₂(Dem, Rep) in bits (0 = one-party lock, 1.00 = exact 50/50 toss-up)">
    <div class="ql">Two-Party H₂:</div>
    <div class="qv">{S['H_2party']:.3f} b</div>
  </div>
  <div class="qcard {chg_cls}" title="1-day change vs. prior completed NY day ({S['prev_date']})">
    <div class="ql">1D Change:</div>
    <div class="qv">{S['H_2party_change']:+.3f} ({S['H_2party_change_pct']:+.2f}%)</div>
  </div>
  <div class="qstats">
    <div class="qrow">
      <div>Party Share of G28: <b>{S['party_share_pct']:.1f}%</b></div>
      <div>Dem 2-Party: <b>{S['dem_share_2p']:.1f}%</b></div>
      <div>GOP Elect. KL: <b>{S['elect_kl_rep']:.4f} b</b></div>
      <div>Dem Elect. KL: <b>{S['elect_kl_dem']:.4f} b</b></div>
    </div>
    <div class="qlast">Completed Daily Series Through: <b>{S['last_date']}</b> &middot; {S['n_days']} common days &middot; {S['n_dem_overlap']} Dem / {S['n_rep_overlap']} Rep overlap</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    zw1, zw2 = st.columns([0.55, 8], gap="small", vertical_alignment="center")
    with zw1:
        st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
    with zw2:
        zoom_choice = st.radio("Zoom", CM_ZOOMS, index=5, horizontal=True,
                               key="zoom_crossmarket", label_visibility="collapsed")

    cm_variants = {
        "G28-SPLIT · Party vs. Primary entropy decomposition (bits)": "split",
        "G28-PARTY · Two-party toss-up entropy H₂ (0–1 bit)": "party",
        "ELECT-KL · Electability divergence (GOP vs. Dem, bits)": "elect",
        "TEMPO-ALL · Information Tempo across all 3 races (× pace)": "tempo",
    }

    lw1, lw2, lw3, lw4, lw5 = st.columns([2.7, 1.3, 1.15, 1.0, 1.0],
                                        gap="small", vertical_alignment="center")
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
            f'<span class="lg"><span class="lg-line" style="background:{NAVY}"></span>Total G28</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Primaries</span>'
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>Party/Bloc</span>'
        )
        export_cols = ["H_total", "H_within", "H_bloc", "H_2party", "party_share_pct"]
    elif vmode == "party":
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Two-Party H₂</span>'
            f'<span class="lg"><span class="lg-bar"></span>Pooled Vol ($)</span>'
        )
        export_cols = ["H_2party", "dem_share_2p", "p_dem", "p_rep", "p_other"]
    elif vmode == "elect":
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{CRIMSON}"></span>GOP KL</span>'
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>Dem KL</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>Combined</span>'
        )
        export_cols = ["elect_kl_rep", "elect_kl_dem", "elect_kl_comb"]
    else:
        legend_html = (
            f'<span class="lg"><span class="lg-line" style="background:{BLUE}"></span>D28</span>'
            f'<span class="lg"><span class="lg-line" style="background:{CRIMSON}"></span>R28</span>'
            f'<span class="lg"><span class="lg-line" style="background:{GREEN}"></span>G28</span>'
        )
        export_cols = [c for c in ("D28VIX_T30", "R28VIX_T30", "G28VIX_T30") if c in sub.columns]

    with lw2:
        st.markdown(f'<div class="chart-legend">{legend_html}</div>', unsafe_allow_html=True)
    with lw3:
        scale_choice = st.radio("Scale", ["Linear", "Log"], index=0,
                                horizontal=True, key="scale_crossmarket",
                                label_visibility="collapsed")
    with lw4:
        pass
    with lw5:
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

    fig = go.Figure()
    fig.add_bar(
        x=vol_s.index, y=vol_s.values, name="Pooled Volume ($)",
        marker_color=VOL_BAR, marker_opacity=0.4,
        width=bar_ms, yaxis="y2",
        hovertemplate="Pooled $%{y:,.0f}<extra></extra>",
    )

    series_vals = []
    if vmode == "split":
        for col, name, color, w in (
            ("H_total", "Total G28 H", NAVY, 2.2),
            ("H_within", "Within-Party Primary H(C|Bloc)", GREEN, 2.0),
            ("H_bloc", "Party / Bloc H(Bloc)", BLUE, 2.0),
        ):
            s = sub[col].dropna()
            series_vals.append(s)
            fig.add_scatter(
                x=s.index, y=s.values, name=name, mode="lines",
                line=dict(color=color, width=w), connectgaps=True,
                hovertemplate=f"{name}: %{{y:.3f}} bits<extra></extra>",
            )
        end_val = float(sub["H_total"].iloc[-1])
        fig.add_annotation(
            x=sub.index[-1], y=end_val, text=f"{end_val:.2f} b", showarrow=False,
            bgcolor=NAVY, font=dict(color="#fff", size=11), borderpad=3,
            xanchor="right", yanchor="bottom", yshift=10,
        )
    elif vmode == "party":
        s = sub["H_2party"].dropna()
        series_vals.append(s)
        dem_pct = sub.loc[s.index, "dem_share_2p"]
        fig.add_scatter(
            x=s.index, y=s.values, name="Two-Party H₂", mode="lines",
            line=dict(color=GREEN, width=2.2), connectgaps=True,
            fill="tozeroy" if not log_scale else None,
            fillcolor="rgba(0,135,29,0.05)",
            customdata=np.stack([dem_pct, 100.0 - dem_pct], axis=-1),
            hovertemplate="H₂ %{y:.3f} bits (Dem %{customdata[0]:.1f}% / Rep %{customdata[1]:.1f}%)<extra></extra>",
        )
        fig.add_hline(
            y=1.0, line_dash="dot", line_color="#8d93a3", line_width=1.2,
            annotation_text="1.00 bit (50/50 toss-up max)",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#666"),
        )
        end_val = float(s.iloc[-1])
        fig.add_annotation(
            x=s.index[-1], y=end_val, text=f"{end_val:.3f} b", showarrow=False,
            bgcolor=GREEN, font=dict(color="#fff", size=11), borderpad=3,
            xanchor="right", yanchor="bottom", yshift=10,
        )
    elif vmode == "elect":
        for col, name, color, w in (
            ("elect_kl_rep", "Republican Electability KL", CRIMSON, 2.2),
            ("elect_kl_dem", "Democratic Electability KL", BLUE, 2.0),
            ("elect_kl_comb", "Combined Party-Weighted KL", GREEN, 1.8),
        ):
            s = sub[col].dropna()
            series_vals.append(s)
            fig.add_scatter(
                x=s.index, y=s.values, name=name, mode="lines",
                line=dict(color=color, width=w), connectgaps=True,
                hovertemplate=f"{name}: %{{y:.4f}} bits<extra></extra>",
            )
    else:
        for col, name, color in (
            ("D28VIX_T30", "D28VIX-T30", BLUE),
            ("R28VIX_T30", "R28VIX-T30", CRIMSON),
            ("G28VIX_T30", "G28VIX-T30", GREEN),
        ):
            if col not in sub.columns:
                continue
            s = sub[col].dropna()
            series_vals.append(s)
            fig.add_scatter(
                x=s.index, y=s.values, name=name, mode="lines",
                line=dict(color=color, width=2.0), connectgaps=True,
                hovertemplate=f"{name}: %{{y:.2f}}× pace<extra></extra>",
            )
        fig.add_hline(
            y=1.0, line_dash="dot", line_color="#8d93a3", line_width=1.2,
            annotation_text="1.0× steady-state martingale pace",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#666"),
        )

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

    y1_extra, y2_extra = {}, {}
    if log_scale:
        all_vals = pd.concat(series_vals) if series_vals else pd.Series(dtype=float)
        pos_vals = all_vals[all_vals > 0]
        lo = max(float(pos_vals.min()), 1e-4) if len(pos_vals) else 1e-4
        hi = max(float(all_vals.max()) if len(all_vals) else lo * 1.1, lo * 1.1)
        y1_extra = {"range": [np.log10(lo * 0.9), np.log10(hi * 1.08)]}
        pos_v = vol_s[vol_s > 0]
        if len(pos_v):
            y2_extra = {"range": [np.log10(float(pos_v.min()) * 0.7),
                                  np.log10(float(pos_v.max()) * 1.15)]}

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
  <div><span class="rl">G28 Total Entropy</span><b>{S['H_total']:.2f} b</b></div>
  <div><span class="rl">Party / Bloc Entropy</span><b>{S['H_bloc']:.2f} b</b></div>
  <div><span class="rl">Within-Party Primary</span><b>{S['H_within']:.2f} b</b></div>
  <div><span class="rl">Two-Party H₂ (0–1 b)</span><b>{S['H_2party']:.3f}</b></div>
  <div><span class="rl">GOP Electability KL</span><b>{S['elect_kl_rep']:.4f}</b></div>
  <div><span class="rl">Dem Electability KL</span><b>{S['elect_kl_dem']:.4f}</b></div>
  <div><span class="rl">Party Share of G28</span><b>{S['party_share_pct']:.1f}%</b></div>
  <div><span class="rl">Dem / Rep 2-Party</span><b>{S['dem_share_2p']:.0f}/{S['rep_share_2p']:.0f}</b></div>
  <div><span class="rl">Combined Elect. KL</span><b>{S['elect_kl_comb']:.4f}</b></div>
  <div><span class="rl">D28 Tempo (30d)</span><b>{d_t30}</b></div>
  <div><span class="rl">R28 Tempo (30d)</span><b>{r_t30}</b></div>
  <div><span class="rl">G28 Tempo (30d)</span><b>{g_t30}</b></div>
</div>
<div class="readout-note">
  <div>chain-rule identity: H(Winner) {S['H_total']:.3f} b = H(Bloc) {S['H_bloc']:.3f} b + H(Cand | Bloc) {S['H_within']:.3f} b &middot; unlisted G28 residual {S['p_other_pct']:.1f}%</div>
  <div>within-party G28 entropy: Dem {S['H_c_dem']:.2f} b &middot; Rep {S['H_c_rep']:.2f} b &middot; completed daily series through {S['last_date']}</div>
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
between primary frontrunners and challengers (illustrated by implied
conditional win probabilities P(Pres&thinsp;|&thinsp;Nom) = p&#770;<sub>G</sub>/p&#770;<sub>Primary</sub>
above). Nothing here is investment advice.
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
CoBOE measures how uncertain the 2028 U.S. presidential race is, and how fast the market is changing its mind. We publish three indices — **D28VIX** for the Democratic primary, **R28VIX** for the Republican primary, and **G28VIX** for the general election — each computed from every trade on Kalshi's candidate contracts, plus a **Cross-Market (X28)** tab that reads the three races together. The strip at the top of every tab shows each index's latest value and daily change.

The CBOE's VIX reads uncertainty out of an options chain. A political race has no options chain — only win contracts — so each index is computed directly from the candidates' prices, using the arithmetic of information (bits and entropy) rather than a fitted forecasting model.

For background on information theory, see [Shannon entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory)) — a statistical measure of both remaining uncertainty and expected new information revealed before an outcome settles.

**Quick Variable Explanations** is written for everyone. **Complete Variable Explanations**, further down, gives the full definitions for specialists.
"""
        )

        st.markdown(
            '<div class="about-h3">Quick Variable Explanations</div>',
            unsafe_allow_html=True,
        )
        _about_h4("The one idea behind everything: bits")
        st.markdown(
            r"""
Every index on this page measures **uncertainty**, and uncertainty is counted in **bits**. One bit is the suspense of a single fair coin flip: you don't know the answer now, and learning the answer later delivers exactly one bit of information. Two evenly matched candidates hold one coin flip's worth of suspense (1 bit), eight evenly matched candidates hold three (3 bits), and a decided race holds none (0 bits). A strong frontrunner leaves only a fraction: with one candidate at 90%, the race keeps just 0.47 bits of suspense.

The idea that makes all of this work is that **the uncertainty in a race today is the same quantity as the information its result will reveal**. That is why "how uncertain is this race?" can be read straight off market prices, without any guess about what will happen.

Bits also add up. The suspense in a two-stage question — first which party, then which candidate — is simply the suspense of each stage added together. The cross-market indices rely on this.
"""
        )
        _about_h4("Market tab readings: D28VIX, R28VIX and G28VIX")
        st.markdown(
            r"""
Each race's tab publishes the same six readings, computed identically and prefixed with the index name (D28VIX-E, R28VIX-RV30, and so on).

- **E — how undecided is the race?** E takes every candidate's odds and asks how many evenly matched candidates would feel this hard to call, then places the answer on a 0–100 ruler. **0 means settled, 50 is a two-way tie, 90 is a ten-way tie, and 95 is a twenty-way tie.** It counts everyone on the board, longshots included, which makes it the broadest measure of how open a race is. E is a score, not a percentage chance of anything, and because the ruler is fixed, listing a new longshot contract can only nudge E up, never down.

- **V — how many candidates really have a chance?** V uses the same ruler and the same anchor points, but concentrates on the candidates with genuine chances. Picture it as a bet: two people each pick a winner at random, weighted by the market's odds. V is the percentage chance they pick *different* people — 50 in a two-way tie, 90 in a ten-way tie, 0 in a settled race. A 1¢ longshot is almost never picked, so it barely moves V. Read the two together: when E and V sit close, the odds are spread fairly evenly; when E is well above V, a few frontrunners hold most of the chances and the rest is a long tail of longshots.

- **RV7 / RV30 — how fast are beliefs changing?** E and V are today's snapshot; RV is the speedometer. Each day it measures how far the *whole set of odds* moved, treating the field as one connected system (a gain for one candidate is a loss for the others), then smooths those daily moves over roughly the past week (**RV7**) or month (**RV30**). A candidate doubling from 1¢ to 2¢ counts as a real move; a one-point wobble at 50¢ barely registers. **Higher means a market actively repricing on news; lower means quiet. RV7 above RV30 is a fresh burst, and RV7 below RV30 is a market calming down.** RV's scale is not a percentage, so read it against its own history and across the three races.

- **T7 / T30 — is the market ahead of schedule or behind?** Tempo judges the recent speed of change against the speed the race *needs*. A set amount of suspense is left (in bits) and a set number of days remain until the election, which implies the even pace at which news would have to arrive to resolve everything on time. Tempo is the actual recent pace divided by that even pace, over roughly a week (**T7**) or a month (**T30**). **1.0×, the dotted line on the chart, is exactly on schedule. Above 1.0× the market is moving faster than the calendar requires: heavy news flow, and some churning back and forth. Below 1.0× it is a quiet, "coiled" market that will have to do more of its resolving later.** Values above 1.0× are common while the election is still far off.

Put together: E and V say how undecided the race is, RV how fast beliefs are moving, and T whether that speed is ahead of or behind the schedule the calendar requires.
"""
        )
        _about_h4("Cross-market readings: X28 tab")
        st.markdown(
            r"""
These indices combine the three races to answer questions no single race can: how much of the general election's suspense is about *which party* and how much about *which person*, and whether some nominees would be stronger than others.

- **G28-SPLIT — which party, or which person?** G28-SPLIT breaks the general election's total suspense into its two natural questions and plots both in bits. **Party/Bloc** is "which party wins the presidency?" and **Primaries** is "who, inside that party, is the candidate?" The two lines always add up to **Total G28**. When most of the total sits in the Primaries line, the nominations are the big unknown; as nominees lock in, the suspense shifts to the party question.

- **G28-PARTY — is the general election a toss-up?** G28-PARTY is the headline number on the tab. It keeps only one question — Democrat or Republican? — and scores it from **0 to 1 bit: 1.00 is a perfect 50/50 toss-up and 0.00 means one party is a lock.** It is a competitiveness meter, not a direction indicator: a 64%-to-36% lead still reads 0.94, because a race that lopsided remains almost a coin flip in terms of suspense. For who is ahead, use the **Dem / Rep two-party share** shown beside it.

- **ELECT-KL — do the general-election and primary markets rank a party's candidates differently?** For each party, ELECT-KL compares how the party's primary market rates its candidates with how the general-election market rates the same people. If every candidate were seen as equally electable, the two rankings would match and the reading would be **0**. Anything higher means the market expects some candidates to do better in the general election than others — an *electability gap*. Readings are small (hundredths of a bit), so compare the two parties and watch the trend. The table under the chart shows the idea candidate by candidate: **P(Pres | Nom)** is the implied chance of winning the presidency *if* nominated.

- **TEMPO-ALL — which race is moving fastest?** TEMPO-ALL puts the 30-day Information Tempo of all three races on one chart, each scored against its own schedule.

- **The other readouts on this tab.** **Party Share of G28** is the share of the general election's total suspense that is about which party rather than which candidate, and **Within-Party Primary** is the rest. **Combined Elect. KL** blends the two parties' electability readings, weighted by each party's chance of winning the presidency. The **unlisted residual** is the probability the market assigns to someone who is not on the board.
"""
        )
        _about_h4("Reading the quote strip and readout")
        st.markdown(
            r"""
- **Last Price** is the latest value of E: live through the most recent trade when today's hours are in, otherwise the last completed day's close. **1D Change** compares it with the prior completed day's close (it is labelled *Intraday Change* when live hours are included). **Open** is that prior close carried into midnight, and **High** and **Low** are the day's extremes of the hourly E series.

- **52-Week and All-Time High / Low** are E's extremes over the past year and over the full history. **Candidates priced** is the number of candidates with a nonzero price.

- **Entropy (bits), ¹D and ²D** are the raw numbers behind E and V: the bit count, its "equally matched candidates" equivalent (¹D), and V's "candidates with a real chance" equivalent (²D).

- **Information pace** shows the two speeds behind Tempo — the even pace (implied) and the recent actual pace (realized), in bits per day — with the days left until the market resolves.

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
Every index is a function of one object: a probability distribution $\hat p_t$ over the candidates in a race, one per completed New York calendar day (and per UTC hour for the intraday series).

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
**E — Shannon dispersion**

- *Mechanical:* $H_t=-\sum_{\hat p_{i,t}>0}\hat p_{i,t}\ln\hat p_{i,t}$, ${}^1D_t=e^{H_t}$ and

  $$\text{E}_t=100\,\big(1-e^{-H_t}\big)=100\,\Big(1-\frac{1}{{}^1D_t}\Big)$$

  Raw $H$ in bits and ${}^1D_t$ are reported alongside.
- *Information-theoretic:* $\phi=-H$ makes $B_\phi$ the KL divergence, so the identity reads

  $$\mathbb E\Big[\sum_{s=t+1}^{T} D_{KL}(\hat p_s\,\|\,\hat p_{s-1})\,\Big|\,\mathcal F_t\Big]=H_t$$

  $H_t$ is the expected KL information flow between now and resolution, the market's remaining information budget, and ${}^1D_t$ is its perplexity: the number of equally likely candidates that would carry the same uncertainty. E places that on a 0–100 scale with fixed anchors (0, 50 and 90 at a 1-, 2- and 10-way tie). Nothing is divided by the field size, so E's scale does not depend on how many contracts are listed, and a new listing, which only ever adds uncertainty, can only raise E.

**V — Gini–Simpson**

- *Mechanical:*

  $$\text{V}_t=100\Big(1-\sum_i\hat p_{i,t}^2\Big)=100\sum_i\hat p_{i,t}\big(1-\hat p_{i,t}\big)=100\Big(1-\frac{1}{{}^2D_t}\Big),\qquad {}^2D_t=\frac{1}{\sum_i\hat p_{i,t}^2}$$

- *Information-theoretic:* $\phi=\|\cdot\|_2^2$ makes $B_\phi$ the squared Euclidean distance, so

  $$\mathbb E\Big[\sum_{s=t+1}^{T}\|\hat p_s-\hat p_{s-1}\|_2^2\,\Big|\,\mathcal F_t\Big]=\sum_i\hat p_{i,t}\big(1-\hat p_{i,t}\big)$$

  $\text{V}_t/100$ is the expected sum of squared steps of the probability vector before settlement — the "variance budget" of the chart label — equivalently the trace of the terminal multinomial covariance, $1-\text{HHI}$, or the probability that two odds-weighted draws disagree on the winner. Because ${}^1D_t\ge{}^2D_t$, $0\le\text{V}_t\le\text{E}_t<100$, with equality only for a uniform field. The gap is the uncertainty in the longshot tail beyond the top contenders.

**RV7 / RV30 — Fisher–Rao velocity**

- *Mechanical:* score each consecutive daily pair by the geodesic distance

  $$d_t=2\arccos\Big(\sum_i\sqrt{\hat p_{i,t}\,\hat p_{i,t-1}}\Big)\in[0,\pi],\qquad \text{RV}_{k,t}=\sqrt{365\cdot\operatorname{EWMA}_k\!\left(d^2\right)_t}$$

  for $k\in\{7,30\}$ (minimum 4 and 10 observations), in $\text{radians}/\sqrt{\text{year}}$.
- *Information-theoretic:* by Čencov's theorem Fisher–Rao is the only Riemannian metric on the simplex that is invariant under sufficient statistics, so it scores the field's move as one constrained object rather than candidate by candidate. For small steps $d_t^2\approx\sum_i(\Delta\hat p_i)^2/\hat p_i\approx 2\,D_{KL}(\hat p_t\,\|\,\hat p_{t-1})$, which ties it to E's budget: $\text{RV}^2/(2\ln 2)$ is approximately annualized bits of KL flow. The same form explains its behavior at the edges: a move from 1¢ to 2¢ counts as real, a one-point wobble at 50¢ barely registers, and nothing blows up or needs clipping at $\hat p=0$.
- *Smoothing:* zero-mean RMS, because a multi-day repricing trend is signal rather than a mean to subtract; exponential weights react at once to a discrete shock (a withdrawal, a debate) and fade without the day-8 and day-31 cliffs of a rectangular window; 365 because these markets trade weekends.

**T7 / T30 — Information Tempo**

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

- *Mechanical:* the identity is exact, so the components add to **Total G28**, which is G28VIX's own entropy in bits. **Party/Bloc** is the entropy of the bloc shares and **Primaries** their probability-weighted average of G28VIX's within-bloc entropies. Also reported: $H(\hat p^G_{\cdot\mid\text{Dem}})$ and $H(\hat p^G_{\cdot\mid\text{Rep}})$ — the general-election market's view of each nomination, not the primary market's — and **Party Share** $=100\,H(\text{Bloc})/H(G)$.
- *Information-theoretic:* the chain rule of entropy. Identifying the winner takes two questions, which bloc and then who within it, and the split is the entropy carried by each. **Party Share** is the fraction of general-election uncertainty that is inter-party.

**G28-PARTY — two-party toss-up entropy $H_2$.**

- *Mechanical:* $H_2=h\big(P_{\text{Dem}}/(P_{\text{Dem}}+P_{\text{Rep}})\big)\in[0,1]$ bit, the binary entropy function of the two-party split, reported with the two-party shares themselves.
- *Information-theoretic:* the entropy of the winning party conditional on the winner being a Democrat or a Republican. It discards the residual and the within-party question, leaving exactly one bit when the blocs are even and zero when one is certain. As nominations settle and Primaries goes to zero, $H_2$ becomes most of what is left.

**ELECT-KL — electability divergence.**

- *Mechanical:* for party $b$, renormalize $\hat p^G$ over the candidates shared with that party's primary market to get $q=\hat p^G_{\cdot\mid b}$, renormalize the primary field over the same candidates to get $p$, and compute

  $$\text{ELECT-KL}_b=D^{\text{bits}}_{KL}(q\,\|\,p)=\sum_i q_i\log_2\frac{q_i}{p_i}$$

  This needs at least two shared, positively priced candidates. **Combined KL** is the $P_b$-weighted mean over the two parties.
- *Information-theoretic:* Bayes' rule gives $q_i\propto p_i\,r_i$ with $r_i=P(\text{Pres}\mid\text{Nom}=i)$, so

  $$\text{ELECT-KL}_b=\mathbb E_q[\log_2 r]-\log_2\mathbb E_p[r]\ge 0$$

  That is the general-election market's expected log-electability minus the log of the party's average electability under primary weights. It is zero if and only if every candidate is equally electable; otherwise it is the information gained about the eventual president by ranking the party's candidates as the general-election market does rather than as the primary does. The candidate table reports $r_i$ directly as $\hat p^G_i/\hat p^{\text{Primary}}_i$. These are separate markets, so part of any divergence is cross-market inconsistency rather than a true electability signal.

**TEMPO-ALL.** The three markets' T30 series over their common days. No new math; a convenience overlay.
"""
        )
        _about_h4("5. Display fields")
        st.markdown(
            r"""
- *Quote strip.* **Last Price** is the latest E, live if today's hourly data extends past the last completed day and otherwise the last completed close. **1D Change** is against the prior completed close, **Open** is that close carried into midnight, and **High** / **Low** are the extremes of the hourly E series for the day, open included. **Last Updated** is the timestamp of the most recent trade. The X28 strip headlines $H_2$ with its 1-day change.

- *Readout.* **52-Week and All-Time High / Low** are E's extremes over the trailing year and the full history. **Entropy (bits)** is $H_t/\ln 2$; **¹D** and **²D** are the effective field and the effective contenders; **Candidates priced** counts $\hat p>0$. **Implied and realized bits per day** are $\lambda_{\text{imp},t}$ and $\lambda_{\text{real},30,t}$, and **days to resolution** is $T-t$. On X28, **common days** is the length of the shared history and **overlap** is the number of candidates matched to each party's primary.
"""
        )


# ── tabs: About + one per market + Cross-Market ──────────────────────────────
TAB_LABELS = {key: f"{MARKETS[key].index_name} · {RACE_BLURB[key]}"
              for key in MARKETS}
all_tabs = st.tabs(
    ["About"]
    + [TAB_LABELS[key] for key in MARKETS]
    + ["Cross-Market · Party vs. Primary & Electability"]
)
about_tab = all_tabs[0]
market_tabs = all_tabs[1:1 + len(MARKETS)]
cross_tab = all_tabs[-1]

with about_tab:
    render_about_panel()
for tab, key in zip(market_tabs, MARKETS):
    with tab:
        render_market_panel(key)
with cross_tab:
    render_crossmarket_panel()


# ── footer ───────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="coboe-footer">
  <div>© 2026 CoBOE · Conrad's Board of Options Entropy</div>
</div>
""",
    unsafe_allow_html=True,
)