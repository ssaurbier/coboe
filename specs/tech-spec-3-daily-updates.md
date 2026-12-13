# Tech Spec 3 — Daily Automated Refresh

Fulfills build item **3**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D7, D8, D9, D13).

## 1. Goal

Every day, with no machine awake and no human involved: pull the previous
day's trades for all three markets from the public Kalshi API, fold them into
the committed caches, rebuild the affected index rows, commit, push — at
which point Streamlit Community Cloud redeploys the public page with fresh
data (see [spec 4](tech-spec-4-deployment.md)).

**Decision (D7):** GitHub Actions cron, not a local Mac cron (dies when the
laptop sleeps) and not fetch-at-page-load (hammering + slow first paint).

## 2. Schedule

`cron: "0 12 * * *"` UTC ≈ 7:00am New York (standard time; 8:00am during DST —
accepted drift, see D13), plus `workflow_dispatch` for manual/on-demand
runs. Runs daily; each run updates all three markets.

## 3. Incremental algorithm (`pipeline/update.py`)

Per market, from the committed cache (window `W` = 14 days, [D8](decision-tree.md#d8)):

```text
1. window_start = floor(today_ET − W days)
2. markets      = list event markets                      # catches new candidates
   new_tickers  = tickers with no checkpoint on disk
3. pull          = trades for EVERY ticker with
                   min_ts = window_start                    # full history for new tickers
                   both endpoints, dedupe on trade_id       # rate-limited, threaded
   ticks        = merge(pull, tick_cache)                    # dedupe again
   ticks        = ticks[created_time ≥ window_start]
4. # deterministic rebuild of every row in the window:
   daily rows    = per-candidate last price / $ volume per NY day from ticks
   panel_daily   = historical panel rows < window_start (unchanged)
                   + ffilled rows ≥ window_start (rebuilt)   # splice
   dollars_daily = same splice
   hourly panel  = carry-in prices (last row before window, from cache)
                   + 1h-resampled last price from ticks
   → recompute E / V / entropy_bits / n_priced / field_sum_raw,
     RV30 / RV7 (needs full-history panels for the rolling σ and
     dollar-volume weights — available: panel_daily/dollars_daily are full
     history with the spliced window)
   → recompute hourly E/V, vol_daily/vol_hourly, db_stats
5. write: kxvix.csv, panel_daily, dollars_daily, panel_hourly_tail,
          tick_cache, db_* parquets, db_stats.json
```

**Idempotency (D8):** steps 3–5 are deterministic functions of
`(historical cache, trades in window)` — running twice in a row produces
byte-identical outputs. A failed run changes nothing (atomic-ish writes:
build everything in memory, write files only after all checks pass).

**Missed-run healing:** W=14 days means up to ~12 consecutive missed cron
runs still rebuild correctly (the recompute window overlaps every affected
day). Daily rows older than the window are frozen history.

**New candidate listed mid-race:** step 2 sees the new ticker; step 3 pulls
its **full history** (not just the window); splicing adds its column. A
candidate's first-trade date determines when its panel column starts being
priced (NaN → ffill afterward), exactly as the notebook's full rebuild would
produce — parity-checked behavior on D28VIX.

## 4. GitHub Actions workflow (`.github/workflows/daily-update.yml`)

```yaml
name: daily-update
on:
  schedule:
    - cron: "0 12 * * *"        # ≈ 7am ET — data refresh for all markets
  workflow_dispatch:             # manual trigger
permissions:
  contents: write                # let the job commit refreshed data
concurrency:
  group: daily-update
  cancel-in-progress: false      # never cancel a running refresh
jobs:
  update:
    runs-on: ubuntu-latest
    timeout-minutes: 45
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.13", cache: pip }
      - run: pip install -r requirements.txt
      - run: python -m pipeline.update --all
        env:
          KALSHI_API_KEY_ID: ""      # optional auth slot (anonymous works)
      - name: commit + push
        run: |
          git config user.name  "coboe-bot"
          git config user.email "bot@users.noreply.github.com"
          git add -A
          git diff --cached --quiet && echo "no changes" && exit 0
          git commit -m "data: refresh $(date -u +%F)"
          git push
```

The push uses the workflow's own `GITHUB_TOKEN` — **no user credentials in
GitHub Actions ever** (D11's token is only for the initial local push).

## 5. Failure modes

| Failure | Behavior | Healing |
|---|---|---|
| 429 storm / API slow | Client backs off (reset headers, then exponential) | Same run proceeds; worst case timeout → next run's window covers the gap |
| Kalshi API outage / schema change | `api_get` raises → update aborts before any cache write | Nothing committed; page keeps serving last good data; fix client, re-run manually or wait |
| No new trades at all | Step 4 yields unchanged outputs | Step "commit" sees empty diff → "no changes" → clean exit |
| Partial market pull (one ticker fails) | Market-level exception → run aborts for that market | Other markets in the same run still update (`--all` continues on per-market try/except with error logged) |
| Re-run the same day | Idempotent rebuild → empty diff | No-op commit avoided |

## 6. Local / manual usage

```bash
.venv/bin/python -m pipeline.update                 # all markets, now
.venv/bin/python -m pipeline.update --market d28vix
```

Same code path as the workflow (the workflow just runs `--all` on schedule).
Manual runs are safe at any time — idempotent by construction.