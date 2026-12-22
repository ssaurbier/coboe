# CoBOE · Political Index Dashboard

**CoBOE** ("Conrad's Board of Options Entropy") publishes model-free
volatility indices for politics — the way the CBOE VIX prices equity-market
uncertainty, CoBOE prices the uncertainty implied by prediction markets.

The deployed page — **[coboe.streamlit.app](https://coboe.streamlit.app)** —
charts the three indices together on one tab (one reading at a time; the
legend switches each index on or off), plus three tabs that read the contracts
jointly:

| Index | Event | What it measures |
|---|---|---|
| **D28VIX** | 2028 Democratic presidential primary | Uncertainty of the Democratic nomination |
| **R28VIX** | 2028 Republican presidential primary | Uncertainty of the Republican nomination |
| **G28VIX** | Next presidential election (person) | Uncertainty of who the next president is — across all parties |
| **X28** | the three races together | Party vs. Primary entropy split and Electability Divergence |
| **CE** | the three races together, candidate by candidate | Each candidate's bits and the suspense they carry; who moves with whom |
| **VRS** | 2028 Republican "will run" contracts | Joint odds that Vance and/or Rubio announce a campaign |

Each index aggregates the full field of candidate contracts on Kalshi
into a denoised, closed probability simplex (closing-window bid-ask
midpoints/VWAP, Power devigging for overround, explicit unlisted residual
for underround) and reports:
**E** (`100·(1 − e⁻ᴴ)`, N-invariant Shannon dispersion — how undecided the race is),
**V** (`100·(1 − Σ p̂ᵢ²)`, Gini–Simpson L2 martingale variance budget — how
many candidates really have a chance),
**RV30/RV7** (annualized EWMA Fisher–Rao geodesic simplex velocity in rad/√yr —
how fast the probability distribution is repricing),
**T30/T7** (Information Tempo — realized bits/day relative to the steady-state
martingale pace `H/(T − t)`; 1.0 is exactly on schedule), plus a
**Cross-Market (X28)** tab decomposing general-election entropy into Party vs.
Primary uncertainty and quantifying per-party Electability Divergence
`D_KL(G|Party || Primary)`, a **Candidate Entropy (CE)** tab that takes the
races apart candidate by candidate — bits to the presidency, split exactly into
nomination and general-if-nomination; the suspense each candidate carries of
the race's entropy; who moves with whom (raw and partial dependence of the
candidates' daily moves on one scale, each link marked as told from zero or
not); and each candidate's effect on the others (the share of another
candidate's moves it alone accounts for) —
and a **Vance & Rubio Standoff (VRS)** tab publishing the joint odds of two
2028 "will run" decisions — both run, only one runs, neither runs — from the
two Kalshi contracts' marginals and a dependence estimate read off their own
co-movement (martingale product rule → tetrachoric ρ → Gaussian copula, with
Fréchet bounds, block-bootstrap intervals and a ten-estimator robustness
table).

The page refreshes **daily, automatically** (GitHub Actions cron ≈ 7am ET →
commit → Streamlit Cloud auto-redeploys). Docs: [PRD](PRD.md) ·
[decision tree](specs/decision-tree.md) · specs 2–6 in
[specs/](specs/).

> CoBOE is an affectionate tribute to Cboe Global Markets and to Conrad; it
> is not affiliated with, endorsed by, or in any way aware of Cboe Global
> Markets, Kalshi, or any candidate. Nothing here is investment advice.

## Repo layout

```
├── app/coboe_dashboard.py     ← the deployed page (tabs: Volatility Indices —
│                                 D28/R28/G28VIX overlaid on one chart, X28, CE, VRS, About)
├── pipeline/                  ← shared pipeline: kalshi client, index math,
│                                 caches, bootstrap/update CLIs, self-checks,
│                                 crossmarket.py (X28), candidate.py (CE) and standoff.py (VRS)
├── d28vix/ r28vix/ g28vix/    ← per-market data (committed caches + local raw)
│   └── data/<EVENT>/          ← db_*.parquet + kxvix.csv committed; raw CSVs
│                                 and *_all_trades.* stay local (gitignored)
├── crossmarket/data/          ← X28 outputs (committed)
├── candidate/data/            ← CE outputs (committed, ≈1.4 MB)
├── standoff/data/             ← VRS outputs + the run event's full tick cache
│                                 and contract metadata (committed, <2 MB)
├── specs/                     ← PRD companions: tech specs + decision tree
├── tests/                     ← headless check of the page (what CI runs)
├── .github/workflows/daily-update.yml  ← daily refresh cron
├── .github/workflows/test-app.yml      ← runs tests/ on PRs and pushes to main
└── d28vix/2028presidential.ipynb ← the original research notebook (source of
                                    the model; parity-tested against)
```

## Local development

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/streamlit run app/coboe_dashboard.py     # the combined page
.venv/bin/python -m tests.test_dashboard            # headless check of the page (≈25 s)
.venv/bin/python -m pipeline.selfcheck              # sanity checks, all markets
.venv/bin/python -m pipeline.update                 # manual data refresh
.venv/bin/python -m pipeline.standoff --offline     # rebuild VRS from its committed cache
.venv/bin/python -m pipeline.candidate               # rebuild CE from the committed panels
```

The page reruns by itself whenever a source file changes (`runOnSave` in
`app/.streamlit/config.toml`) — edit, save, and the open browser tab follows,
with no reload and no "Rerun" prompt (the skin hides Streamlit's toolbar).
`tests/test_dashboard.py` needs only the app's own requirements: it runs the
real page through Streamlit's `AppTest` and walks the Volatility Indices tab's
controls and the Candidate Entropy tab's four views, and CI (`.github/workflows/test-app.yml`) runs it on every pull
request and on every push to `main`.

Rebuild a market from scratch (full-history API pull, ~10–40 min, resumable):

```bash
.venv/bin/python -m pipeline.bootstrap --market r28vix   # or d28vix / g28vix
```

The shared pipeline's index math is **parity-tested**: a D28VIX rebuild from
the original notebook's raw data reproduces the notebook's `kxvix.csv`
exactly (worst |diff| ≈ 7e-14), so the three indices are the same model.

## Deployment (once, interactive)

1. One-time GitHub setup (repo `coboe`, public):
   `brew install gh && gh auth login` (browser), then from the repo root:
   `gh repo create coboe --public --source=. --remote=origin --push`
2. Sign in at [share.streamlit.com](https://share.streamlit.com) with GitHub
   → **New app** → repo `<you>/coboe`, branch `main`, main file
   `app/coboe_dashboard.py`, **Python 3.13** → **Deploy**.
3. Done — the daily-update workflow keeps the data fresh; every push
   redeploys the page automatically. To force a refresh: GitHub → Actions →
   **daily-update** → **Run workflow**.

Full detail: [specs/tech-spec-4-deployment.md](specs/tech-spec-4-deployment.md).