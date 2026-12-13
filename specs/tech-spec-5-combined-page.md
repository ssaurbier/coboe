# Tech Spec 5 — The Combined Single-Page Dashboard

Fulfills build item **5**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D12, D16).

## 1. Goal

One page, `app/coboe_dashboard.py` — the deployed artifact — showing **all
three CoBOE political indices** (D28VIX / R28VIX / G28VIX) with the same
component quality as the legacy single-market dashboard
(`d28vix/coboe_dashboard.py`, which stays as the local reference
implementation, D15).

## 2. Layout (user decision D12: tabs + family strip)

```text
┌─────────────────────────────────────────────────────────────┐
│ ███ CoBOE                              GLOBAL INDICES          │  ← brand bar (unchanged)
│ Political Index Dashboard                                     │  ← page h1
├─────────────────────────────────────────────────────────────┤
│  [D28VIX 69.30 −0.46]  [R28VIX 71.2 +0.3]  [G28VIX 55.4 +1.1] │  ← family strip:
│    Democratic primary     Republican primary    General election  3 mini quote cards,
├─────────────────────────────────────────────────────────────┤    visible on every tab
│  ┌ D28VIX · Democratic primary ┐ ┌ R28VIX … ┐ ┌ G28VIX … ┐    │
│  │  ══════════════════════════════════════════════════       │  ← st.tabs (one
│  │ CoBOE Volatility Index · D28VIX                           │     panel per market)
│  │ quote strip: Last Sale | Change | High/Open/Low | Prev    │
│  │ zoom · variant ▾ (E/V/RV30/RV7) · scale · Download ↓       │
│  │ ▄▄▄▄ chart: index line + volume bars + rangeslider ▄▄▄▄   │
│  │ Index Readout: E | V | RV30 | RV7 | bits | 52w | AT | N    │
│  │ fine print (per-market)                                    │
│  └───────────────────────────────────────────────────────────┘
├─────────────────────────────────────────────────────────────┤
│ © 2026 CoBOE · Conrad's Board of Options Entropy             │  ← footer (unchanged)
└─────────────────────────────────────────────────────────────┘
```

The family strip compensates for tabs hiding two of three indices: every
index's last value + daily change is always on screen, colored up/down like
the quote cards.

## 3. Parametrization

The legacy dashboard's component code (CSS, quote strip, controls, figure
assembly, readout) is lifted as-is into `render_market_panel(m: Market)`.
Every per-market value comes from `pipeline.config`:

| Legacy hardcode | Parametrized source |
|---|---|
| `DATA_DIR = data/KXPRESNOMD-28` | `repo_root / m.key / "data" / m.event_ticker` |
| `D28VIX` index name / ticker chip | `m.index_name` |
| `VARIANTS` dict keys + default | `f"{m.index_name}_E"` columns; labels per market |
| panel title text ("…2028 Democratic field") | `m.event_title` |
| fine print: resolution date / intro | `m.resolution_note` + per-market wording |
| "first index in CoBOE's family" line | reworded: D28VIX is the eldest of three |
| stats dict | per-market `db_stats.json` |

Session-state keys are **per-market** (`zoom_d28vix`, `variant_r28vix`,
`scale_g28vix`, …) — `st.tabs` renders all tab panels in one page render, so
keys must not collide.

## 4. Data loading

```python
@st.cache_data(ttl="1h")
def load_market(m) -> tuple[daily, hourly, vol_daily, vol_hourly, stats]: ...
```

- Reads only committed files (spec 2 §2) — no network, no local paths.
- `repo_root = pathlib.Path(__file__).resolve().parent.parent` (app/ → root).
- Files missing for a market → tab renders an explicit "bootstrap pending"
  note instead of crashing (so a partial bootstrap can't take the page down).

## 5. Per-market fine print

Same body (index definitions, methodology, disclaimer) with three
substitutions per market: the race it describes, the resolution date (D28VIX
and R28VIX resolve 2028-11-07; G28VIX resolves after the 2029 inauguration,
expected 2029-01-21), and the event title. G28VIX's copy states the
whole-field interpretation (D16): entropy across **all parties'** candidates
measures total uncertainty of the next presidency, not one nomination.

## 6. Acceptance criteria

1. Page loads logged-out; brand bar, family strip (all three indices), tabs,
   and footer render.
2. Each tab: quote strip matches its `db_stats.json`; zoom pills 1D→All work
   (1D/5D use hourly series — requires `panel_hourly_tail` ≥ those days);
   variant dropdown swaps E/V/RV30/RV7; Log scale works for both axes;
   Download writes a per-market CSV; rangeslider shows for daily frequency.
3. Family strip values match each market's quote strip; up/down coloring
   follows each market's daily change.
4. No widget state crosses markets (switching tabs keeps each market's own
   zoom/variant/scale).
5. Works identically on Streamlit Community Cloud (only repo-relative paths).