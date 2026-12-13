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
from pipeline.config import MARKETS               # noqa: E402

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
    # naive local (New York) timestamps — plotly-friendly
    if hourly.index.tz is not None:
        hourly.index = hourly.index.tz_localize(None)
    for df in (vol_daily, vol_hourly):
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
    return daily, hourly, vol_daily, vol_hourly, stats


def variants(m) -> dict[str, tuple[str, bool]]:
    """Variant menu: display label → (column, has intraday hourly data?)."""
    ix = m.index_name
    return {
        f"{ix}-E · uncertainty level": (f"{ix}_E", True),
        f"{ix}-V · variance still priced in": (f"{ix}_V", True),
        f"{ix}-RV30 · 30d repricing speed": (f"{ix}_RV30", False),
        f"{ix}-RV7 · fast repricing speed": (f"{ix}_RV7", False),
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
div[data-testid="stSelectbox"] { max-width: 330px; }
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

/* ── readout + fine print + footer ───────────────────────────────────── */
.readout-title {
    font: 600 16px 'Source Sans 3', sans-serif; color: NAVYTEXT_X;
    margin: 10px 0 6px;
}
.readout-grid {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px 28px;
    white-space: nowrap;
}
.readout-grid > div { display: flex; flex-direction: column; gap: 2px; }
.readout-grid > div:nth-child(5n) { align-items: flex-end; text-align: right; }
.readout-grid .rl { font: 400 11px/1.3 'Open Sans', sans-serif; color: #8d93a3; }
.readout-grid b { font: 600 20px/1.2 Inter, sans-serif; color: INK_X; }
.readout-note {
    font: 400 12px/1.7 'Open Sans', sans-serif; color: #8d93a3; margin-top: 8px;
}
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
    if zoom in ("1D", "5D") and hourly_ok:
        days = 1 if zoom == "1D" else 5
        start = last_date - pd.Timedelta(days=days - 1)
        idx = hourly.loc[hourly.index.normalize() >= start, col].dropna()
        vol = vol_hourly.loc[vol_hourly.index.normalize() >= start, "dollars"]
        return idx, vol, start, last_date + pd.Timedelta(days=1), "h"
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

    # panel: index name + quote strip
    chg_cls = "qcard-down" if S["change"] < 0 else "qcard-up"
    st.markdown(
        f"""
<div class="h2-name">CoBOE Volatility Index<span class="tkr">{ix}</span></div>
<div class="quote-strip">
  <div class="qcard qcard-last" title="Latest {ix}-E index level (0–100 normalized entropy scale) as of Last Updated">
    <div class="ql">Last Price:</div>
    <div class="qv">{S['last_value']:.2f}</div>
  </div>
  <div class="qcard {chg_cls}" title="1-day change vs. prior NY day close ({S['prev_date']})">
    <div class="ql">1D Change:</div>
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
    end_ts, end_val = idx_s.index[-1], float(idx_s.iloc[-1])
    bar_ms = (3600 * 1000 if freq == "h" else 86400 * 1000) * 0.62
    vol_cap = max(float(vol_s.quantile(0.98)) if len(vol_s) else 1.0, 1.0)
    log_scale = scale_choice == "Log"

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
        hovertemplate=f"{variant_name} %{{y:.2f}}<extra></extra>",
    )
    fig.add_annotation(
        x=end_ts, y=end_val, text=f"{end_val:.2f}", showarrow=False,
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
    # misbehaves with overlaid axes)
    y1_extra, y2_extra = {}, {}
    if log_scale:
        lo = max(float(idx_s.min()), 1e-2)
        y1_extra = {"range": [np.log10(lo * 0.97), np.log10(float(idx_s.max()) * 1.03)]}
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
                    use_container_width=True)

    # index readout
    st.markdown(
        f"""
<div class="readout-title">{ix} Index Readout</div>
<div class="readout-grid">
  <div><span class="rl">{ix}-E · uncertainty level</span><b>{S['last_value']:.2f}</b></div>
  <div><span class="rl">{ix}-V · variance still priced in</span><b>{S[f'{ix}_V']:.2f}</b></div>
  <div><span class="rl">{ix}-RV30 · 30d repricing speed</span><b>{S[f'{ix}_RV30']:.2f}</b></div>
  <div><span class="rl">{ix}-RV7 · fast repricing speed</span><b>{S[f'{ix}_RV7']:.2f}</b></div>
  <div><span class="rl">Entropy · bits of surprise left</span><b>{S['entropy_bits']:.2f}</b></div>
  <div><span class="rl">52 Week High</span><b>{S['w52_high']:.2f}</b></div>
  <div><span class="rl">52 Week Low</span><b>{S['w52_low']:.2f}</b></div>
  <div><span class="rl">All-Time High</span><b>{S['all_high']:.2f}</b></div>
  <div><span class="rl">All-Time Low</span><b>{S['all_low']:.2f}</b></div>
  <div><span class="rl">Candidates priced</span><b>{S['n_priced']}</b></div>
</div>
<div class="readout-note">
  <div>as of {S['last_date']}</div>
  <div>last tick {last_tick} ET</div>
  <div>{S['n_trades_total']:,} trades across {S['n_candidates']} candidate contracts</div>
  <div>{m.resolution_note}</div>
</div>

<div class="fine">
The CoBOE Volatility Index ({ix} — the VIX of {m.event_title.lower()})
measures the uncertainty priced into {RACE_TEXT[key]}. Where the CBOE VIX
aggregates a strip of SPX options into 30-day implied volatility, {ix}
aggregates the full field of candidate contracts — every trade price is a
risk-neutral probability — into model-free readings: {ix}-E, the Shannon
entropy of the normalized probability field (how undecided the race is);
{ix}-V, Σ&nbsp;p&#770;<sub>i</sub>(1−p&#770;<sub>i</sub>) (how much repricing
today's prices guarantee before the race is settled); and {ix}-RV30/{ix}-RV7,
the dollar-volume-weighted realized volatility of implied probabilities in
log-odds space over 30- and 7-day windows (how violently the market is
repricing right now). Chart volume bars show notional dollars traded per
period across all candidate contracts — dollar volume, not trade counts,
because raw tick counts are dominated by sub-penny program-trading churn on
longshot contracts. {ORDINAL[key]} in CoBOE's political-data family — more
races to come. CoBOE is an affectionate tribute to Cboe Global Markets and
to Conrad; it is not affiliated with, endorsed by, or in any way aware of
Cboe Global Markets, any prediction market, or any candidate. Nothing here
is investment advice.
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


# ── about tab ────────────────────────────────────────────────────────────────
def render_about_panel() -> None:
    with st.container(key="about_panel"):
        st.markdown('<div class="about-h2">Summary</div>', unsafe_allow_html=True)
        st.markdown(
            "We built this volatility index to explore how much uncertainty exists "
            "on a day-to-day basis in the 2028 U.S. presidential race across the "
            "Democratic primary (D28VIX), the Republican primary (R28VIX), and "
            "the general election (G28VIX), to the extent that prices transmit "
            "information, and we can therefore read that information from Kalshi's "
            "API. No public options data for these markets exist, so we developed a "
            "simple alternative methodology that fairly and accurately measures "
            "volatility through model-free dispersion metrics across the full field "
            "of candidate contracts and dollar-volume-weighted realized repricing "
            "speed."
        )

        st.markdown(
            '<div class="about-h3">Quick Variable Explanations</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            r"""
For more information on information theory, please remember your [entropy basics](https://en.wikipedia.org/wiki/Entropy_(information_theory)) - a statistical measure of both uncertainty, and marginal new information when a random outcome occurs.

- **VIX-E:**
  - **Definition:** VIX-Entropy. Takes the latest market-implied odds for every priced candidate, scales them so they sum to 100%, measures how evenly spread out those odds are across the entire field (normalized Shannon entropy), and places the result on a 0-100 scale (100 = completely wide-open tie across all candidates; 0 = settled on a single winner).
  - **Why it matters:** Captures total uncertainty in the market. Shannon entropy increases when probability spreads more evenly across contenders or dark horses gain traction; it falls when a frontrunner pulls ahead or when many new outside-odds contracts are listed without attracting much probability mass.
- **VIX-V:**
  - **Definition:** Measures how much total price movement (information) still remains mathematically "left to resolve" across the field on a 0 to 100 scale, calculated by summing each candidate's probability times the probability they lose ($100 \times \sum \hat{p}_i(1 - \hat{p}_i)$). Equivalently, it is the percentage chance that two independent draws from the market's odds pick different winners.
  - **Why it matters:** Because squaring probabilities heavily weights top contenders and nearly ignores low-odds longshots, VIX-V measures how undecided the race is among the serious contenders. It drops sharply whenever a frontrunner builds a commanding lead, and barely moves when minor longshots enter or drift.
- **RV7 / RV30:**
  - **Definition:** Measures the realized historical volatility of candidate odds moving day-to-day over the trailing 7 days (RV7) or 30 days (RV30). Daily swings are measured in log-odds (how sharply each candidate's YES-to-NO odds ratio shifted), annualized over a 365-day calendar, and combined across candidates weighted by where real dollar volume traded over the past 30 days.
  - **Why it matters:** While VIX-E and VIX-V measure how undecided the race is today, RV measures how fast the market is changing its mind (backward-looking). Quiet weeks produce low RV; news shocks, debates, withdrawals, or major polls drive RV higher. When RV7 spikes well above RV30, we can assume a repricing regime has been in effect.
- **N.B.:** In short, E and V are different signals (correlation only moderate across markets). VIX-E is the spread of the whole distribution relative to its size; VIX-V is how concentrated the serious money is.
"""
        )

        st.markdown(
            '<div class="about-h3">Complete Variable Explanations</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            r"""
**Methodology and dealing with no options data:** The CBOE VIX extracts model-free 30-day *implied* variance from a strip of S&P 500 options across strikes, $\sigma^2_{\text{VIX}} = \frac{2}{T}\sum_i \frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i) - \frac{1}{T}(F/K_0 - 1)^2$. Kalshi political markets have no options chain, no strike ladder, and no term structure of expiries, only $N$ mutually exclusive binary winner-take-all contracts settling in $\{0,1\}$ at a fixed resolution date (2028-11-07 for primaries; post-inauguration ~2029-01-21 for the general). To preserve the VIX's model-free philosophy without fabricating an options model, we build a continuous daily (and intraday hourly) America/New_York panel of last-traded YES prices $p_{i,t}$ per candidate (forward-filled after a candidate's first trade, since an untraded market stands at its last print), normalize each cross-section into a proper risk-neutral probability distribution $\hat{p}_{i,t} = p_{i,t} / \sum_j p_{j,t}$ (stripping out bid-ask overround or underround), and split "volatility" into two complementary families: **cross-sectional implied uncertainty levels** (VIX-E, VIX-V, forward-looking to resolution) and **historical realized repricing speed** (RV7, RV30, backward-looking over recent days).

- **VIX-E (Normalized Shannon Entropy):**
  - **Definition:** Computed from the normalized risk-neutral distribution $\hat{p}_t$ over the $N_t$ priced candidates on day $t$:

    $$\displaystyle H(\hat{p}_t) = -\sum_{\hat{p}_{i,t} > 0} \hat{p}_{i,t}\ln \hat{p}_{i,t}, \qquad \text{VIX-E}_t = \operatorname{clip}_{[0,100]}\!\left(100 \cdot \frac{H(\hat{p}_t)}{\ln N_t}\right)$$

    (Unnormalized entropy in bits, $H(\hat{p}_t)/\ln 2$, is also reported in the readout.)
  - **Why this model & how changes affect it:** Shannon entropy is the unique additive, model-free measure of expected surprisal $\mathbb{E}_{\hat{p}}[-\ln \hat{p}_{\text{winner}}]$, making it the discrete-outcome analogue of the log-contract payoff replicated by the CBOE VIX option strip. Dividing by maximum entropy $\ln N_t$ keeps the index bounded on $[0,100]$ and comparable as new candidates list over a multi-year cycle. Because $-\hat{p}_i\ln \hat{p}_i$ puts meaningful weight on small probabilities and $N_t$ enters the denominator, VIX-E is sensitive to both tail dispersion and field expansion: spreading mass across mid-tier and tail candidates lifts it, while consolidating onto a favorite (or listing many low-probability longshots that raise $\ln N_t$ faster than $H$) pulls it down.
- **VIX-V (Gini-Simpson Index / Implied Martingale Variance Budget):**
  - **Definition:** Computed on the same normalized cross-section $\hat{p}_t$:

    $$\displaystyle \text{VIX-V}_t = \operatorname{clip}_{[0,100]}\!\left(100 \sum_{i=1}^{N_t} \hat{p}_{i,t}(1 - \hat{p}_{i,t})\right) = \operatorname{clip}_{[0,100]}\!\left(100\left(1 - \sum_{i=1}^{N_t} \hat{p}_{i,t}^2\right)\right)$$

  - **Why this model & how changes affect it:** Under no-arbitrage, each binary contract price $p_i(t)$ is a bounded risk-neutral martingale terminating in $\{0,1\}$, which satisfies the exact path-independent identity $\mathbb{E}^{\mathbb{Q}}\!\left[\sum_{s > t}(\Delta p_{i,s})^2 \mid \mathcal{F}_t\right] = p_{i,t}(1 - p_{i,t})$. Summing across candidates gives the exact **implied total squared probability-movement still on the table before resolution** (and equals $100 \times (1 - \text{HHI})$, the probability two independent draws from $\hat{p}_t$ disagree). Without options, the market implies *how much* total variance remains before election night, though not its *timing* (term structure). Because of the quadratic $\hat{p}_i^2$ term, VIX-V is dominated by top contenders and nearly invariant to 1¢ longshots or field-size ($N_t$) changes; any consolidation at the top of the field moves it directly.
- **RV7 / RV30 (Dollar-Volume-Weighted Pooled Realized Log-Odds Volatility):**
  - **Definition:** Daily last prices are clipped to $[0.005, 0.995]$ to prevent boundary singularities and mapped to unbounded log-odds $x_{i,t} = \ln\!\big(p_{i,t}/(1 - p_{i,t})\big) = \ln(\text{YES}_i / \text{NO}_i)$, with daily returns $r_{i,t} = \Delta x_{i,t}$. Each candidate's rolling sample standard deviation over $k \in \{7, 30\}$ calendar days (minimum 4 and 10 observations, respectively) is annualized by $\sqrt{365}$ (Kalshi trades 7 days/week): $\sigma_{i,t}^{(k)} = \operatorname{sd}_k(r_{i,t})\sqrt{365}$. Cross-sectional variance is pooled using trailing 30-day notional dollar-volume shares $w_{i,t}$ (both RV30 and RV7 use the same 30-day dollar-volume weight vector):

    $$\displaystyle \text{RV}_{k,t} = \sqrt{\sum_i w_{i,t}\left(\sigma_{i,t}^{(k)}\right)^2}, \qquad w_{i,t} = \frac{DV_{i,t}^{(30)}}{\sum_{j \in \text{valid}} DV_{j,t}^{(30)}}$$

  - **Why this model & how changes affect it:**
    1. *Realized, not forward-implied:* Without a short-dated options strip, forward 30-day implied vol cannot be observed; RV7 and RV30 explicitly measure **backward-looking historical realized volatility**, capturing how fast implied probabilities have actually been repricing, with RV7 acting as a VIX9D-style fast indicator ($\text{RV7} \gg \text{RV30}$ signals an acute shock).
    2. *Log-odds coordinate:* Raw probability $p \in [0,1]$ compresses variance mechanically near 0 and 1. Log-odds $x$ is unbounded, symmetric between YES and NO contracts, and translates back to approximate probability-point moves locally via $\Delta p \approx \hat{p}(1 - \hat{p})\,\sigma\sqrt{\Delta t}$.
    3. *Dollar-volume weighting and daily sampling:* Weighting pooled variance by trailing 30-day notional dollars, rather than equal weights or trade counts, prevents sub-penny churn on illiquid longshots from dominating the index, while daily close-to-close sampling avoids tick-level bid-ask bounce (trading off pure intraday round-trips).
- **N.B.:** Technically, VIX-E and VIX-V are distinct Rényi-family summaries of $\hat{p}_t$ (normalized order $q \to 1$ vs. unnormalized order $q = 2$). Across the three markets their level correlation is only moderate to near-zero (D28VIX $\approx 0.60$, R28VIX $\approx 0.48$, G28VIX $\approx -0.02$) because tail dispersion and field-size growth shift E without moving V, while frontrunner consolidation moves both. Likewise, E and V are forward-looking *implied uncertainty levels*, whereas RV7/RV30 are backward-looking *realized repricing speeds*: a wide-open race can trade calmly (high E/V, low RV), and a lopsided race can still experience sharp short-term repricing shocks (low E/V, spiking RV7).
"""
        )


# ── tabs: About + one per market ─────────────────────────────────────────────
TAB_LABELS = {key: f"{MARKETS[key].index_name} · {RACE_BLURB[key]}"
              for key in MARKETS}
about_tab, *market_tabs = st.tabs(["About"] + [TAB_LABELS[key] for key in MARKETS])
with about_tab:
    render_about_panel()
for tab, key in zip(market_tabs, MARKETS):
    with tab:
        render_market_panel(key)


# ── footer ───────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="coboe-footer">
  <div>© 2026 CoBOE · Conrad's Board of Options Entropy</div>
</div>
""",
    unsafe_allow_html=True,
)