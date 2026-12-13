# Tech Spec 4 — Deployment: GitHub + Streamlit Community Cloud

Fulfills build item **4**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D6, D7, D10, D11, D14).

## 1. Goal

The dashboard lives at a **public URL anyone can visit**, built from a
**public GitHub repo**, refreshed daily by [spec 3](tech-spec-3-daily-updates.md).
Streamlit Community Cloud hosts it free; the repo contains code + compact
committed data only (D6).

## 2. Repo layout (what gets pushed)

```
coboe/  (repo root = ~/Desktop/kalshi)
├── README.md                     ← overview · local run · deploy steps
├── PRD.md
├── requirements.txt              ← pinned: streamlit==1.68.0, plotly==7.2.0,
│                                    pandas==3.1.2, numpy==2.5.5,
│                                    pyarrow==26.0.1, requests==2.34.2
├── .gitignore                    ← allowlist strategy below
├── .github/workflows/daily-update.yml
├── specs/                         ← PRD companion docs (this tree)
├── pipeline/                      ← shared pipeline (spec 2)
│   ├── __init__.py  config.py  kalshi.py  index.py
│   ├── outputs.py  cache.py  bootstrap.py  update.py  selfcheck.py
├── app/
│   ├── coboe_dashboard.py        ← the deployed page (spec 5)
│   └── .streamlit/config.toml    ← theme config (copied from legacy)
├── d28vix/                        ← legacy + D28VIX market (F1)
│   ├── 2028presidential.ipynb     ← research artifact (committed)
│   ├── prep_dashboard_data.py    ← legacy prep (committed)
│   ├── coboe_dashboard.py        ← legacy single-market page (committed)
│   └── data/KXPRESNOMD-28/        ← committed caches/db_* · local raw
├── r28vix/data/KXPRESNOMR-28/     ← same shape
├── g28vix/data/KXPRESPERSON-28/   ← same shape
└── .venv/                         ← LOCAL ONLY (gitignored)
```

### .gitignore strategy (D6)

Per-market data dirs use a **default-deny allowlist** — anything new dropped
there (raw pulls, scratch files) is ignored unless explicitly allowed:

```
.venv/
**/__pycache__/
**/.DS_Store
**/.ipynb_checkpoints/
**/raw/

d28vix/data/KXPRESNOMD-28/*
!d28vix/data/KXPRESNOMD-28/kxvix.csv
!d28vix/data/KXPRESNOMD-28/db_*
!d28vix/data/KXPRESNOMD-28/panel_daily.parquet
!d28vix/data/KXPRESNOMD-28/dollars_daily.parquet
!d28vix/data/KXPRESNOMD-28/panel_hourly_tail.parquet
!d28vix/data/KXPRESNOMD-28/tick_cache.parquet
# … same stanza for r28vix/data/KXPRESNOMR-28 and g28vix/data/KXPRESPERSON-28
```

## 3. GitHub setup (one-time)

1. `brew install gh`
2. `gh auth login` (interactive — browser; done once by the owner)
3. `gh repo create coboe --public --source=. --remote=origin --push`

Note: `~/Desktop/kalshi` gets its own `.git` (it currently sits *inside* the
user's home-dir git repo as untracked files — the inner repo takes over for
everything inside; harmless). Verify `git lfs version` works before the first
commit: the user's global config forces the LFS filter (`required = true`) —
all committed files are ordinary blobs, the filter just passes them through.

## 4. Streamlit Community Cloud (one-time, interactive)

Sign in at **share.streamlit.com** with GitHub, then:

1. **New app** → repo `<owner>/coboe` → branch `main` →
   main file **`app/coboe_dashboard.py`**
2. **Python version 3.13** (matches the local env the parity test ran on, D14)
3. **Deploy** → the app builds from `requirements.txt` and serves at
   **`https://coboe.streamlit.app`**

### The refresh loop (steady state)

```
GitHub Actions cron (12:00 UTC)
   → pipeline.update --all  (pull → rebuild → commit → push)
      → Streamlit Cloud detects the new commit on main
         → rebuilds + redeploys the app
            → visitors see fresh data (~5–10 min after the cron)
```

No secrets, no environment variables — everything the app needs is the
committed data. Streamlit Cloud restarts the app on each push by itself;
`st.cache_data(ttl="1h")` keeps page loads cheap.

## 5. Operations runbook

| Task | How |
|---|---|
| Check freshness | `db_stats.json` → `last_date` / `last_tick` (rendered in the page's quote strip) |
| Manual refresh now | GitHub → Actions → daily-update → Run workflow (or local: `python -m pipeline.update`) |
| Rebuild a market from scratch | Delete its cache files → `python -m pipeline.bootstrap --market <key>` |
| Redeploy app manually | share.streamlit.com → app → … → Reboot / Re-deploy |
| Update dependencies | Bump `requirements.txt`, push; Streamlit Cloud redeploys (pinned = intentional, D14) |
| Move repo / rename | `gh repo rename` + update Streamlit app settings — URLs change |