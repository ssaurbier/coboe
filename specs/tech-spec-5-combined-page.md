# Tech Spec 5 — The Combined Single-Page Dashboard

Fulfills build item **5**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D12, D16, D19).

> **Revision 2026-12-22 (D19):** the three per-market tabs were consolidated
> into one **Volatility Indices** tab that overlays D28VIX / R28VIX / G28VIX on
> a single chart with a toggle-able legend. Sections 1–3, 5 and 6 below
> describe the current layout; the original one-tab-per-market design stays
> recorded in D12.

## 1. Goal

One page, `app/coboe_dashboard.py` — the deployed artifact — showing **all
three CoBOE political indices** (D28VIX / R28VIX / G28VIX) **together on one
chart**, with the same component quality as the legacy single-market dashboard
(`d28vix/coboe_dashboard.py`, which stays as the local reference
implementation, D15).

## 2. Layout (user decisions D12 + D19: tabs + family strip, indices overlaid)

```text
┌─────────────────────────────────────────────────────────────────────┐
│ ███ CoBOE                              GLOBAL INDICES          │  ← brand bar (unchanged)
│ Political Index Dashboard                                     │  ← page h1
├─────────────────────────────────────────────────────────────────────┤
│  [D28VIX 69.30 −0.46]  [R28VIX 71.2 +0.3]  [G28VIX 55.4 +1.1] │  ← family strip:
│    Democratic primary     Republican primary    General election  │    3 mini quote cards,
├─────────────────────────────────────────────────────────────────────┤    visible on every tab
│  About │ Volatility Indices · D28VIX / R28VIX / G28VIX │ Cross-Market … │ Standoff │
│  ┌ CoBOE Volatility Indices · D28VIX · R28VIX · G28VIX ┐          │
│  │ quote table: one row per index (last | change | O/H/L/C | updated) │
│  │ zoom · Linear/Log                                        │
│  │ reading ▾ (E/V/RV30/RV7/T30/T7) · ▮Volume · ☑D28VIX ☑R28VIX ☑G28VIX · Download ↓ │
│  │ ▄▄▄▄ chart: three index lines + pooled volume bars + rangeslider ▄▄▄▄ │
│  │ Volatility Index Readout: one column per index           │
│  │ fine print (all three indices)                           │
│  └──────────────────────────────────────────────────────────┘
├─────────────────────────────────────────────────────────────────────┤
│ © 2026 CoBOE · Conrad's Board of Options Entropy             │  ← footer (unchanged)
└─────────────────────────────────────────────────────────────────────┘
```

The family strip compensates for tabs hiding the other views: every index's
last value + daily change is always on screen, colored up/down like the
quote rows. Three equal cards share one row at the page width — each card is
two lines (name · last · change, then the race), since on a single
unwrappable line a card needs ~420px and the third dropped to a second row.

### The legend is the set of switches

The chart's legend — `Volume ($)`, then one entry per index with its line
swatch — is built from Streamlit widgets, not static HTML: each index's entry
is a checkbox (`st.checkbox`, key `show_<market>`) whose swatch and fade are
CSS keyed on that widget key. An unticked index fades in the legend and leaves
the chart and the CSV download; the quote table and the readout keep every
index, so the races stay comparable whatever is plotted. State lives in
`st.session_state`, so tick marks survive every rerun (a Plotly-native legend
would reset on the next zoom). An all-unticked legend shows a notice in place
of the chart.

### One chart, one set of controls

- **One reading, every race.** The dropdown holds the six readings without an
  index prefix (`E · Shannon dispersion (Field Openess)` …); the column drawn
  for each index is `f"{index_name}_{reading}"`. Zoom and scale apply to every
  plotted index at once. Session keys are a single set: `zoom_vix`,
  `scale_vix`, `variant_vix`, `dl_vix`, `show_<market>`.
- **Colours.** D28VIX blue, R28VIX crimson, G28VIX green — the same mapping
  the X28 tab's Weighted Repricing Rate legend uses.
- **Window.** One x-range for the whole chart: the union of the plotted
  indices' windows (G28VIX's history starts 2025-05, the primaries' 2024-11),
  so "All" starts where the earliest plotted index begins. 1D/5D use the
  hourly series only when every plotted index has one (E and V do; RV and T
  are daily-only), so lines and volume bars always share one frequency.
- **Volume.** One pooled bar per hour/day — the sum of the plotted races' risk
  dollars — so three markets' bars never overprint each other; the hover
  shows each race's share.
- **Value tags.** One tag at the end of each line, laid out by the same
  no-overlap relaxation the Standoff tab uses (`_spread_tags`); the CoBOE
  wordmark steps below the tag stack when the lines end near the top.
- **Y range.** Explicit in both modes, so the tags can be placed on it. Log:
  as before. Linear: fitted to the plotted lines with headroom for the tags
  (a 0-based axis — the old single-index behaviour, forced by the area fill —
  would squash readings a few points apart into one band); a tempo reading
  always keeps the 1.0× schedule line in view.

## 3. Parametrization

Nothing in the tab is market-specific: every per-market value comes from
`pipeline/config.py` via the loop over `MARKETS`. A fourth race adds a legend
switch, a quote row and a readout column with no code change here.

| Value | Parametrized source |
|---|---|
| columns drawn | `f"{m.index_name}_{reading}"` in each market's `db_kxvix_*.parquet` |
| legend switch label, quote row, readout column | `m.index_name`, `m.event_title` |
| notes under the readout | per-market `db_stats.json`, `m.resolution_note` |
| fine print: the race each index prices | `m.event_title` + `RACE_TEXT` per market |
| quote row / readout values | per-market `db_stats.json` |

## 4. Data loading

```python
@st.cache_data(ttl="1h")
def load_market(m) -> tuple[daily, hourly, vol_daily, vol_hourly, stats]: ...
```

- Reads only committed files (spec 2 §2) — no network, no local paths.
- `repo_root = pathlib.Path(__file__).resolve().parent.parent` (app/ → root).
- Files missing for a market → the tab renders without it and says it is
  bootstrapping, instead of crashing (so a partial bootstrap can't take the
  page down).

## 5. Fine print

One block for all three indices: the race each one prices (composed from the
registry and each market's `RACE_TEXT`), then the shared definitions — the
same body as before, with the reading suffixes unprefixed and the
index-prefixed names given as examples. Resolution dates (D28VIX and R28VIX
resolve 2028-11-07; G28VIX resolves after the 2029 inauguration, expected
2029-01-21) stay in each index's note under the readout. G28VIX's copy keeps
the whole-field interpretation (D16): entropy across **all parties'**
candidates measures total uncertainty of the next presidency, not one
nomination.

## 6. Acceptance criteria

1. Page loads logged-out; brand bar, family strip (all three indices), four
   tabs, and footer render.
2. The Volatility Indices tab: quote table matches each `db_stats.json`; zoom
   pills 1D→All work (1D/5D use the hourly series — requires
   `panel_hourly_tail` ≥ those days); the reading dropdown swaps
   E/V/RV30/RV7/T30/T7 for all three indices at once; Log scale works for
   both axes; Download writes one CSV with a column per ticked index;
   rangeslider shows for daily frequency.
3. Legend toggles: unticking an index removes its line (and its volume from
   the pool) and fades its legend entry; all three unticked shows a notice;
   tick marks survive zoom / scale / reading changes.
4. Family strip values match the quote table; up/down coloring follows each
   index's daily change.
5. The Standoff tab's end-labels are unchanged by the shared tag layout.
6. Works identically on Streamlit Community Cloud (only repo-relative paths).

Criteria 2 and 3, and the no-overlap value tags, are checked headlessly by
`tests/test_dashboard.py` (Streamlit's `AppTest`, by widget key; CI runs it
on every pull request and push to `main`). The rest need a browser.
