# Tech Spec 2 — Pipeline Duplication: R28VIX + G28VIX (and D28VIX productionization)

Fulfills build items **2, 2a, 2b**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D3–D6, D8–D9, D16).

## 1. Goal

One shared pipeline produces, for each of the three markets, the exact same
artifacts the D28VIX research pipeline produced (daily index series,
dashboard parquets, stats) — from a full-history trade pull (bootstrap) and
then from daily incremental pulls ([spec 3](tech-spec-3-daily-updates.md)).

## 2. Market registry (`pipeline/config.py`)

```python
MARKETS = {
    "d28vix": Market(
        key="d28vix",
        event_ticker="KXPRESNOMD-28",
        series_ticker="KXPRESNOMD",
        index_name="D28VIX",          # display name + column prefix
        event_title="2028 Democratic Presidential Primary",
        # title: "Will Andy Beshear be the Democratic Presidential nominee?"
        candidate_of=lambda m: clean_title(m["title"]),
        resolution_note="contracts resolve 2028-11-07, the day after the 2028 general election",
        window_days=10,               # bootstrap windowing seed for mega-books
    ),
    "r28vix": Market(
        key="r28vix",
        event_ticker="KXPRESNOMR-28",
        series_ticker="KXPRESNOMR",
        index_name="R28VIX",
        event_title="2028 Republican Presidential Primary",
        candidate_of=lambda m: clean_title(m["title"]),   # same title shape
        resolution_note="contracts resolve 2028-11-07, the day after the 2028 general election",
        window_days=10,
    ),
    "g28vix": Market(
        key="g28vix",
        event_ticker="KXPRESPERSON-28",
        series_ticker="KXPRESPERSON",
        index_name="G28VIX",
        event_title="Next Presidential Election (person)",
        # title is GENERIC ("Who will win the next presidential election?")
        # name lives in no_sub_title == custom_strike["Pres candidate"]
        candidate_of=lambda m: m["no_sub_title"],
        resolution_note="contracts resolve after the next inauguration (expected 2029-01-21)",
        window_days=10,
    ),
}
```

Per-market disk layout (identical shape, differing tickers):

```
<key>/data/<EVENT_TICKER>/
  kxvix.csv                    ← committed  full daily index series (RENAME: KXVIX→<INDEX>)
  panel_daily.parquet          ← committed  date × candidate last price (ffilled)
  dollars_daily.parquet        ← committed  date × candidate $ volume
  panel_hourly_tail.parquet    ← committed  hour × candidate last price, trailing 30d + carry-in
  tick_cache.parquet           ← committed  raw trades, trailing 14d
  db_kxvix_daily.parquet       ← committed  app input
  db_kxvix_hourly.parquet      ← committed  app input (trailing 30d)
  db_vol_daily.parquet         ← committed  app input
  db_vol_hourly.parquet       ← committed  app input (trailing 30d)
  db_stats.json                ← committed  app input
  <EVENT>_all_trades.csv/.parquet ← LOCAL ONLY (gitignored)  raw pull
  <EVENT>-<TICK>.csv           ← LOCAL ONLY (gitignored)  per-market raw (D28 legacy)
```

Index columns use the market's `index_name` (D28VIX_E, R28VIX_E, G28VIX_E, …) —
the same rename the legacy `prep_dashboard_data.py` did (KXVIX → D28VIX).

## 3. API client (`pipeline/kalshi.py`)

Lifted from the notebook's cells 4/10, with two changes:

| Aspect | Notebook | Pipeline |
|---|---|---|
| Rate limiter | client-side token-bucket mirror, cost learned live from `X-Ratelimit-Cost` | **same** |
| Endpoints | `/markets` (list), `/markets/trades` + `/historical/trades` (pull both, dedupe `trade_id`) | **same** |
| Mega-books | `WINDOWED_MARKETS` hardcoded dict (only ZMAM) | **generalized**: any chain that hits the 400-page guard auto re-splits (10d → 1d → 6h) from that span's start |
| Auth | pasted key pair | **config slot, optional** — everything needed is public market data; anonymous by default |
| Retry/429 | `X-Ratelimit-Reset` countdown, else 0.5·attempt^1.6 capped 20s | **same** |

Row normalization (`_normalize`): dedupe on `trade_id`, ISO8601 UTC
timestamps, `count_fp→count`, `yes_price_dollars→yes_price`,
`notional_usd = yes_price · count`, `probability = yes_price` (0–1 dollars).

Env note: sustained throughput ≈ 20 req/s on `/historical/trades` (10 tokens)
and ≈ 4 req/s on `/markets/trades` (50 tokens) against the 200 tps refill,
600-token bucket. A full bootstrap (~3M rows across one event) is ~10–40 min
depending on throttling; resumable by construction (per-market checkpoints).

## 4. Index math (`pipeline/index.py`) — the model

Formulas are **verbatim** from notebook cells 20/22/24/29 (+ the hourly
variants from `prep_dashboard_data.py`). The parity test (§7) is the contract.

All timestamps in `America/New_York`; "day" = NY calendar day.

1. **Panels** — per candidate per day: last traded price (`panel`),
   $ volume (`dollars`); wide matrix reindexed on a continuous daily calendar,
   ffill after first trade (a silent market stands at its last price).
2. **Normalized field** — `p̂ = P0 / ΣP0` (fillna 0 for not-yet-listed).
3. **`<I>_E`** — `100 · (−Σ p̂ ln p̂) / ln N`, N = priced candidates, clipped 0–100.
4. **`<I>_V`** — `100 · (1 − Σ p̂²)`, clipped 0–100.
5. **`<I>_RV30 / RV7`** — per candidate: σ of daily Δlog-odds
   (`log(p̄/(1−p̄))`, prices clipped to [0.005, 0.995]) over trailing 30/7
   calendar days (min_periods 10/4), annualized ×√365. Pooled across the
   field as `√(Σ wᵢσᵢ²)` with `wᵢ` = trailing-window $-volume shares
   (only where σ defined and volume > 0).
6. **`entropy_bits`** — `H(p̂)/ln 2`; **`n_priced`** — `panel.notna().sum()`;
   **`field_sum_raw`** — `Σpᵢ` pre-normalization.
7. **Hourly E/V** (intraday series for 1D/5D zooms) — same cross-section math
   on a 1h-resampled last-price panel (ffill), from the tick cache window.

## 5. Bootstrap (`pipeline/bootstrap.py`)

Full-history pull for one market (CLI: `python -m pipeline.bootstrap --market r28vix`):

1. List all markets under the event ticker (paginate `/markets`,
   `event_ticker=`). Map ticker → candidate via the market parser.
2. For each market (thread pool, global rate limiter): full pull with both
   endpoints; write checkpoint parquet under `raw/<TICKER>.parquet` (skip if
   present — resume); any chain that hits the 400-page guard re-splits into
   time windows (10d → 1d → 6h) and re-pulls that span.
3. Merge → `<EVENT>_all_trades.parquet` (local-only) with candidate column.
4. Build full-history caches (§2 files) + all app outputs (§6).
5. Run sanity checks; print a dashboard-style summary (index levels,
   frontrunner, RV readings — the notebook's cell-29 printout, parametrized).

D28VIX bootstrap uses the **existing local `all_trades.csv`** (no network) and
then runs the parity check against the notebook's own `kxvix.csv`.

## 6. Outputs per market (`pipeline/outputs.py`)

- `kxvix.csv` — daily series: `<I>_E, <I>_V, <I>_RV30, <I>_RV7, entropy_bits, n_priced, field_sum_raw`.
- `db_kxvix_daily.parquet` — same columns as kxvix.csv, parquet.
- `db_kxvix_hourly.parquet` — hourly `<I>_E`, `<I>_V` (trailing 30d), tz-aware NY index.
- `db_vol_daily.parquet` / `db_vol_hourly.parquet` — pooled trades / contracts / dollars.
- `db_stats.json` — same keys as the legacy prep script
  (`last_value/change/OHLC/w52_high/…/entropy_bits/n_priced/crit_start/crit_end/…`),
  with the per-market index name substituted.

The app ([spec 5](tech-spec-5-combined-page.md)) consumes exactly these files.

## 7. Verification (`pipeline/selfcheck.py`)

**Parity (D28VIX):** rebuild everything from `d28vix/data/…/KXPRESNOMD-28_all_trades.csv`
and assert against the notebook-produced artifacts:

- `kxvix.csv`: all series equal within `1e-9` (same inputs, same ops — should be exact).
- `db_stats.json`: all numeric stats equal after rounding.

**Sanity (all markets):** E/V ∈ [0, 100]; RV ≥ 0; `n_priced` ≤ market count;
daily index ends within 2 days of today; total trade count within ~10% of the
event's summed API `volume_fp` (rows ≠ contracts — cross-check is loose);
no NaN in any final series; hourly tail stitches onto daily close.

**Idempotency (all markets):** run the update twice → byte-identical outputs.

## 8. Runbook

```bash
# from the repo root, with the repo venv
.venv/bin/python -m pipeline.bootstrap --market d28vix    # local raw, no network
.venv/bin/python -m pipeline.bootstrap --market r28vix    # full API pull (~10–40 min)
.venv/bin/python -m pipeline.bootstrap --market g28vix
.venv/bin/python -m pipeline.selfcheck                    # parity + sanity + idempotency
```

Bootstrap is resumable: interrupting and re-running skips per-market
checkpoints already on disk.