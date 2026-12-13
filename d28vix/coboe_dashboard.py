"""CoBOE — D28VIX Index Dashboard.

A CoBOE-skinned (that's a CBOE skin, but Conrad's) dashboard for the
D28VIX volatility index of the 2028 Democratic presidential primary
(built from the model in 2028presidential.ipynb; D28VIX was named KXVIX
in the notebook — renamed here for the politics-facing brand).

Run (from the repo root):  .venv/bin/streamlit run d28vix/coboe_dashboard.py

LEGACY — reference implementation of the single-market panel (decision tree
D15). The deployed page is the combined tabbed app: app/coboe_dashboard.py.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "KXPRESNOMD-28"

# ── CoBOE brand palette (lifted from cboe.com, computed styles) ────────────
NAVY = "#172142"        # site header
INK = "#3D4251"         # panel text
NAVY_TEXT = "#002051"   # index-name heading
GREEN = "#00871D"       # chart line / up color
RED_TEXT = "#871400"    # down text
RED_BG = "#FFD3CE"      # down card bg
GRAY_CARD = "#D3D3D3"   # last-sale card bg
BLUE = "#1B5FD9"        # buttons / links
GRID = "#E6E6E6"        # chart gridlines
SLIDER_BG = "#E6EBF5"   # range-slider band
SLIDER_BORDER = "#CCD6EB"
VOL_BAR = "#9FB1CC"     # volume bars

st.set_page_config(
    page_title="CoBOE Global Indices: Political Index Dashboard",
    page_icon="data:image/svg+xml,"
              "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
              "%3Crect width='32' height='32' rx='6' fill='%23172142'/%3E"
              "%3Ctext x='16' y='22' font-family='Arial' font-size='14' "
              "font-weight='bold' fill='white' text-anchor='middle'%3ECo%3C/text%3E%3C/svg%3E",
    layout="wide",
)


# ── data ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl="1h")
def load_data():
    daily = pd.read_parquet(DATA_DIR / "db_kxvix_daily.parquet")
    hourly = pd.read_parquet(DATA_DIR / "db_kxvix_hourly.parquet")
    vol_daily = pd.read_parquet(DATA_DIR / "db_vol_daily.parquet")
    vol_hourly = pd.read_parquet(DATA_DIR / "db_vol_hourly.parquet")
    stats = json.loads((DATA_DIR / "db_stats.json").read_text())
    # naive local (New York) timestamps — plotly-friendly
    hourly.index = hourly.index.tz_localize(None)
    for df in (vol_daily, vol_hourly):
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
    return daily, hourly, vol_daily, vol_hourly, stats


daily, hourly, vol_daily, vol_hourly, S = load_data()
LAST_DATE = daily["D28VIX_E"].index[-1]

# variant menu: display label → (column, has intraday hourly data?)
VARIANTS = {
    "D28VIX-E · uncertainty level": ("D28VIX_E", True),
    "D28VIX-V · variance still priced in": ("D28VIX_V", True),
    "D28VIX-RV30 · 30d repricing speed": ("D28VIX_RV30", False),
    "D28VIX-RV7 · fast repricing speed": ("D28VIX_RV7", False),
}


# ── css skin ───────────────────────────────────────────────────────────────
def css(**kw) -> str:
    txt = CSS
    for k, v in kw.items():
        txt = txt.replace(k.upper() + "_X", v)
    return txt


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Open+Sans:wght@400;600;700&family=Inter:wght@400;600&display=swap');

#MainMenu, header[data-testid="st-header"], div[data-testid="stDecoration"],
footer, #stStatusWidget, .stDeployButton, [data-testid="stToolbar"] {
    display: none !important;
}
.stApp { background: #fff; }
.block-container {
    max-width: 1152px !important;
    padding: 0 1.5rem 2rem !important;
}
div[data-testid="stVerticalBlock"] { gap: 0.35rem; }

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
/* row 1 — four stats distributed across the span, Prev Close flush right */
.qrow { display: grid; grid-template-columns: repeat(4, 1fr); }
.qrow .qr { text-align: right; }
/* row 2 — last updated, one string on one line */
.qlast { white-space: nowrap; }

/* ── chart controls row ──────────────────────────────────────────────── */
/* streamlit squeezes markdown blocks with -16px bottom margins — neutralize
   so our own spacing rules are the only ones in play */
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

/* download — the only secondary button on the page; flat blue text link */
button[kind="secondary"] {
    background: none !important; border: none !important; color: BLUE_X !important;
    font: 600 13px 'Open Sans', sans-serif !important; padding: 6px 0 6px 4px !important;
    box-shadow: none !important; min-height: 30px; height: 30px;
    width: auto !important; min-width: 0 !important; border-radius: 4px !important;
    white-space: nowrap !important;
}
/* the scale pills must stay on one line — wrapping breaks the legend row */
div[data-testid="stRadioGroup"][aria-label="Scale"] {
    flex-wrap: nowrap !important;
}
/* flush the download link to the right edge of the chart panel — scoped to
   the legend row (the only horizontal block containing the variant selectbox) */
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"])
    > div[data-testid="stColumn"]:last-child {
    display: flex; justify-content: flex-end;
}
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"])
    > div[data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] {
    align-items: flex-end;
}
button[kind="secondary"]:hover {
    background: #f0f4ff !important;
}
div[data-testid="stCheckbox"] p {
    font: 400 13px 'Open Sans', sans-serif; color: INK_X;
}
div[data-testid="stCheckbox"] { margin: 0; }

/* ── zoom pills (radio restyled) ─────────────────────────────────────── */
.zoom-word {
    font: 400 12px 'Open Sans', sans-serif; color: #666;
    white-space: nowrap;
}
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
.lg-bar {
    width: 10px; height: 8px; background: VOLBAR_X; opacity: .75;
    display: inline-block;
}

/* ── variant dropdown (the only selectbox on the page) ───────────────── */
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
.readout-grid .rl {
    font: 400 11px/1.3 'Open Sans', sans-serif; color: #8d93a3;
}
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
"""

st.markdown(
    "<style>"
    + css(NAVY=NAVY, NAVYTEXT=NAVY_TEXT, GRAYCARD=GRAY_CARD, REDBG=RED_BG,
          REDTEXT=RED_TEXT, GREEN=GREEN, BLUE=BLUE, INK=INK, GRID=GRID,
          VOLBAR=VOL_BAR)
    + "</style>",
    unsafe_allow_html=True,
)


# ── brand bar + page heading ───────────────────────────────────────────────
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

# ── panel: index name + quote strip ───────────────────────────────────────
last_tick = pd.Timestamp(S["last_tick"]).strftime("%Y-%m-%d T: %H:%M:%S")
chg_cls = "qcard-down" if S["change"] < 0 else "qcard-up"

st.markdown(
    f"""
<div class="h2-name">CoBOE Volatility Index<span class="tkr">D28VIX</span></div>
<div class="quote-strip">
  <div class="qcard qcard-last">
    <div class="ql">Last Sale:</div>
    <div class="qv">{S['last_value']:.2f}</div>
  </div>
  <div class="qcard {chg_cls}">
    <div class="ql">Change:</div>
    <div class="qv">{S['change']:+.2f} ({S['change_pct']:+.2f}%)</div>
  </div>
  <div class="qstats">
    <div class="qrow">
      <div>High: <b>{S['high']:.2f}</b></div>
      <div>Open: <b>{S['open']:.2f}</b></div>
      <div>Low: <b>{S['low']:.2f}</b></div>
      <div class="qr">Prev Close: <b>{S['prev_value']:.2f}</b></div>
    </div>
    <div class="qlast">Last Updated: <b>{last_tick}</b></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── zoom selection ─────────────────────────────────────────────────────────
ZOOMS = ["1D", "5D", "1m", "3m", "6m", "YTD", "1y", "All"]


def window(zoom: str, col: str, hourly_ok: bool):
    """(index series, volume series, x0, x1, freq) for a zoom + variant."""
    if zoom in ("1D", "5D") and hourly_ok:
        days = 1 if zoom == "1D" else 5
        start = LAST_DATE - pd.Timedelta(days=days - 1)
        idx = hourly.loc[hourly.index.normalize() >= start, col].dropna()
        vol = vol_hourly.loc[vol_hourly.index.normalize() >= start, "dollars"]
        return idx, vol, start, LAST_DATE + pd.Timedelta(days=1), "h"
    spans = {"1D": 1, "5D": 5, "1m": 30, "3m": 91, "6m": 183, "1y": 365}
    if zoom == "YTD":
        start = pd.Timestamp(year=LAST_DATE.year, month=1, day=1)
    elif zoom == "All":
        start = daily.index[0]
    else:
        start = LAST_DATE - pd.Timedelta(days=spans[zoom])
    idx = daily.loc[daily.index >= start, col].dropna()
    vol = vol_daily.loc[vol_daily.index >= start, "dollars"]
    return idx, vol, start, LAST_DATE + pd.Timedelta(days=1), "D"


zw1, zw2 = st.columns([0.55, 8], gap="small", vertical_alignment="center")
with zw1:
    st.markdown('<span class="zoom-word">Zoom</span>', unsafe_allow_html=True)
with zw2:
    zoom_choice = st.radio(
        "Zoom", ZOOMS, index=7, horizontal=True,
        key="zoom", label_visibility="collapsed",
    )

# ── chart header row: variant dropdown | volume legend | scale | → download ─
lw1, lw2, lw3, lw4, lw5 = st.columns([2.3, 0.8, 1.15, 1.9, 1.0],
                                     gap="small", vertical_alignment="center")
with lw1:
    variant_label = st.selectbox(
        "D28VIX index", list(VARIANTS), index=0, key="variant",
        label_visibility="collapsed",
    )
    variant_col, hourly_ok = VARIANTS[variant_label]
    variant_name = variant_label.split(" ·")[0]
    idx_s, vol_s, x0, x1, freq = window(zoom_choice, variant_col, hourly_ok)
with lw2:
    st.markdown(
        f"""
<div class="chart-legend">
  <span class="lg"><span class="lg-bar"></span>Volume ($)</span>
</div>
""",
        unsafe_allow_html=True,
    )
with lw3:
    scale_choice = st.radio(
        "Scale", ["Linear", "Log"], index=0, horizontal=True,
        key="scale", label_visibility="collapsed",
    )
with lw4:
    pass  # flexible spacer — keeps the control group left, download right
with lw5:
    st.download_button(
        "Download ↓", key="dl",
        data=idx_s.rename(variant_name).to_csv(),
        file_name=f"{variant_name}_{zoom_choice}.csv", mime="text/csv",
    )
# v2 (more markets): restore the index-selector chip + Compare button here —
#   <span class="chip"><b>D28VIX</b><span class="x">&times;</span></span>
#   <button class="btn-compare-off" disabled>Compare</button>
# v2: re-enable the critical-period toggle once the base is rock solid —
# `crit = st.checkbox("Critical period", value=False, key="crit")` renders
# the shade below; keep the shading logic wired to session state.
crit = st.session_state.get("crit", False)

# ── chart ──────────────────────────────────────────────────────────────────
end_ts, end_val = idx_s.index[-1], float(idx_s.iloc[-1])
bar_ms = (3600 * 1000 if freq == "h" else 86400 * 1000) * 0.62
# scale the volume axis to the typical day, not the spike day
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

# log mode logs BOTH the index line and the volume bars; explicit ranges —
# plotly's log autorange misbehaves with overlaid axes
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
        # labels live INSIDE the plot so the xy area right-fills the svg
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

# ── index readout ──────────────────────────────────────────────────────────
st.markdown(
    f"""
<div class="readout-title">D28VIX Index Readout</div>
<div class="readout-grid">
  <div><span class="rl">D28VIX-E · uncertainty level</span><b>{S['last_value']:.2f}</b></div>
  <div><span class="rl">D28VIX-V · variance still priced in</span><b>{S['D28VIX_V']:.2f}</b></div>
  <div><span class="rl">D28VIX-RV30 · 30d repricing speed</span><b>{S['D28VIX_RV30']:.2f}</b></div>
  <div><span class="rl">D28VIX-RV7 · fast repricing speed</span><b>{S['D28VIX_RV7']:.2f}</b></div>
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
  <div>contracts resolve 2028-11-07, the day after the 2028 general election</div>
</div>

<div class="fine">
The CoBOE Volatility Index (D28VIX — the VIX of the 2028 Democratic presidential
primary) measures the uncertainty priced into the race for the 2028 Democratic
nomination. Where the CBOE VIX aggregates a strip of SPX options into 30-day
implied volatility, D28VIX aggregates the full field of candidate contracts —
every trade price is a risk-neutral probability — into model-free readings:
D28VIX-E, the Shannon entropy of the normalized probability field (how
undecided the race is); D28VIX-V, Σ&nbsp;p&#770;<sub>i</sub>(1−p&#770;<sub>i</sub>) (how much repricing
today's prices guarantee before the nominee is settled); and D28VIX-RV30/RV7,
the dollar-volume-weighted realized volatility of implied probabilities in
log-odds space over 30- and 7-day windows (how violently the market is
repricing right now). D28VIX is the first index in CoBOE's political-data
family — more races to come. Chart volume bars show notional dollars traded
per period across all candidate contracts — dollar volume, not trade counts,
because raw tick counts are dominated by sub-penny program-trading churn on
longshot contracts. CoBOE is an affectionate tribute to Cboe Global Markets
and to Conrad; it is not affiliated with, endorsed by, or in any way aware of
Cboe Global Markets, any prediction market, or any candidate. Nothing here is
investment advice.
</div>
""",
    unsafe_allow_html=True,
)

# ── footer ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="coboe-footer">
  <div>© 2026 CoBOE · Conrad's Board of Options Entropy</div>
</div>
""",
    unsafe_allow_html=True,
)
