# CoBOE Build-Out — Decision Tree

Every decision made in this build-out, with the branches/forks considered and
why the chosen path won. Decisions are numbered chronologically; the tree at
the bottom shows how they forked. Anything not listed here was too small to
fork on (naming of local variables, etc.).

Legend: ✅ chosen · ❌ rejected · 🔶 deferred (documented in PRD roadmap)

---

## D1 — Legacy content moves into `d28vix/`

**Context:** item 1 of the build request — "everything in kalshi goes into a new
subfolder `d28vix`". The kalshi folder becomes the repo root; its prior
contents become the D28VIX market's folder.

- ✅ **Move** the notebook, prep script, legacy dashboard, `.streamlit/`,
  `data/`, `.ipynb_checkpoints/` into `d28vix/` — matches the request verbatim;
  notebook stays untouched as the original research artifact.
- ❌ Copy and leave the originals at root — duplicates 2 GB of data and forks
  the source of truth.
- ❌ Rebuild D28VIX from scratch under a new structure — unnecessary; local raw
  data (~3.1M trades) is complete and current through 2026-12-12.

## D2 — Replace `.coboe-venv` with repo-root `.venv`

**Context:** venvs embed absolute paths (script shebangs, `pyvenv.cfg`), so the
existing `.coboe-venv` breaks the moment it is moved into `d28vix/`.

- ✅ Dump `pip freeze`, create `.venv` at repo root from the same
  brew `python@3.13`, install the exact freeze, delete the stale
  `.coboe-venv`.
- ❌ Move it and fix shebangs post-hoc — brittle, easy to miss one, and the
  old name ("coboe") was venue-specific anyway.
- 🔶 Keep a per-market venv per folder — nothing market-specific about the
  environment; one repo venv is simpler and matches how Streamlit Cloud does it
  (one `requirements.txt` per app).

## D3 — Shared parametrized pipeline vs. 3× duplicated scripts

**Context:** item 2 asks to "duplicate this entire workflow" for R28VIX and
G28VIX, and says R28VIX "can be almost an exact pipeline duplicate of d28vix".

The spirit of the request is *identical outputs from an identical model* —
same math, same files, same folder layout per market. The letter (copy-pasted
scripts per market) would work today but guarantees drift tomorrow.

- ✅ **One `pipeline/` module** (API client, index math, cache, bootstrap,
  update) parametrized by a per-market config (`pipeline/config.py`). R28VIX
  is literally the same pipeline with a different event ticker and index name.
  A **parity test** (D28VIX rebuilt from the notebook's own raw data must
  reproduce `kxvix.csv` / `db_stats.json` exactly) proves the shared code is
  the same model, not a reimplementation that's *almost* the same.
- ❌ Copy `2028presidential.ipynb` per market and re-run — notebooks are
  cron-unfriendly (1.1 MB of output, hidden state, manual cell discipline),
  and three copies of the same math will diverge the first time one of them
  gets a bug fix.
- ❌ One mega-script with if/else per market — same drift risk, worse
  readability.

## D4 — New markets bootstrap via script, not notebook

**Context:** the original pipeline's data pull lives in notebook cells. The
new markets need a full-history pull (~123M and ~129M contracts) that runs
headless, resumable, and verbose.

- ✅ `pipeline/bootstrap.py` — standalone CLI, per-market checkpoint parquets
  (safe to kill and re-run), progress logging, the notebook's windowing logic
  generalized to any mega-book (not just a hardcoded `WINDOWED_MARKETS` dict).
- ❌ Per-market bootstrap notebooks — see D3.

## D5 — Candidate-name extraction differs per market

**Context:** the model keys prices by candidate name. Kalshi's API surfaces the
name differently by event:

- D28VIX (`KXPRESNOMD-28`) and R28VIX (`KXPRESNOMR-28`): market title is
  "Will <Name> be the nominee …" → existing `clean_title` regex extracts it.
- G28VIX (`KXPRESPERSON-28`): market title is **generic** ("Who will win the
  next presidential election?") — the name lives in `no_sub_title` /
  `custom_strike["Pres candidate"]` (verified against live API responses).

✅ Per-market candidate parser in `pipeline/config.py`
(title-regex for the two primaries; `no_sub_title`-first for G28VIX). ❌ Assume
the regex works for all (silently falls back to the generic title for every
G28VIX candidate — unusable readouts).

## D6 — What gets committed to git: compact derived data only

**Context:** the repo must build on Streamlit Cloud from a clone; the raw trade
CSV is 576 MB (D28VIX alone); GitHub caps repos at ~1–5 GB; Streamlit Cloud
clone-time matters; the daily job must rebuild indices *without* the full raw
history present.

- ✅ Commit per market: `kxvix.csv` (full daily series), `panel_daily.parquet`
  + `dollars_daily.parquet` (full-history price/dollar panels — what the
  rolling indices need), `tick_cache.parquet` (raw trades, trailing 14 days),
  `panel_hourly_tail.parquet` (trailing 30 days), `db_*.parquet` +
  `db_stats.json` (what the app reads). Total ≈ a few MB across three
  markets. Raw CSVs/parquets stay local via `.gitignore` allowlists
  (`db_*`, `cache_*`, `kxvix.csv`).
- ❌ Commit the raw trade dumps — blows the repo size and clone time; no
  consumer needs them once the caches exist.
- 🔶 Git LFS — unnecessary cost/complexity for ~10 MB of small parquets;
  also fragile under the user's global `lfs.required=true` filter.

## D7 — Daily refresh runs on GitHub Actions, not a local cron, not at page-load

**Context:** item 3 — "all these data need to be updated daily, automatically,
with a cron job or something … it relates to deployment." The app is deployed
from GitHub on Streamlit Cloud.

- ✅ **GitHub Actions cron** (`12:00 UTC ≈ 7am ET`, plus `workflow_dispatch`):
  pull trailing-window trades for all three markets → rebuild affected index
  rows → commit + push → Streamlit Cloud auto-redeploys. Works while the Mac
  is asleep; free on a public repo; audit trail is the commit history.
- ❌ cron on the Mac — dies with the lid closed; the Mac is a laptop, not a server.
- ❌ Fetch-at-page-load in the app — every visitor triggers API pulls
  (rate limits, slow first paint, hammering); freshness illusions; also
  Streamlit Cloud restarts wipe anything not committed.
- 🔶 Local cron *plus* Actions — complexity with no payoff; skip.

## D8 — Incremental daily update from a committed cache (the "tick cache")

**Context:** Actions must rebuild today's rows without the full raw history.
Daily rows are frozen once a day closes; only the tail can change.

- ✅ 14-day trailing `tick_cache.parquet` of raw trades per market. Each run:
  pull trades since window start (incl. full history for any *newly listed*
  market), merge + dedupe on `trade_id`, deterministically rebuild every daily
  and hourly row inside the window, splice into the full-history series.
  Re-running is a no-op (idempotent) — safe for retries and manual runs.
- ❌ Re-pull the entire history daily in Actions — 20–60 min of API abuse per
  market per day for numbers that are already frozen.
- ❌ Append-only daily rows without a rebuild window — misses late block
  trades and same-hour corrections.
- 14 days chosen to cover: 5D intraday zoom needs, late-reported trades, and
  ≥2 missed daily runs in a row without data loss.

## D9 — Hourly data: trailing 30 days, not full history, in the repo

**Context:** the dashboard's hourly series feed only the 1D/5D zoom levels;
all longer zooms use daily series. Full-history hourly parquets are ~5× the
size of the daily ones across three markets.

- ✅ `panel_hourly_tail` + `db_kxvix_hourly` / `db_vol_hourly` keep the
  trailing 30 days (with a carry-in row so ffills are exact); the app's window
  math only ever asks for ≤6 days.
- ❌ Keep full-history hourly — bigger repo for data nobody renders.

## D10 — Repo name and visibility: `coboe`, public

**Context:** Streamlit Community Cloud free tier + free unlimited GitHub
Actions (public) + "anyone can visit my pages". The repo contains no secrets —
everything pulled is public market data, no API keys needed (anonymous
access works and is what the original pipeline used).

- ✅ `coboe` (public) — matches the on-page brand; app URL `coboe.streamlit.app`.
- ❌ Private — blocks free Actions unlimited minutes and complicates
  Community Cloud hosting; nothing in the repo warrants privacy.

**User decision** (asked and answered 2026-12-13).

## D11 — Push method: install `gh`, owner logs in once

**Context:** neither SSH key on this machine authenticates to github.com; no
`gh` installed; brew available.

- ✅ `brew install gh` → owner runs `gh auth login` once (browser) → I create
  and push the repo; future pushes (fixes, manual data refreshes) also just
  work.
- ❌ Fine-grained PAT pasted to me — usable, but a credential handed around
  for a single push; the daily loop never needs it (Actions uses its own
  token).
- ❌ Owner pushes manually — fine once, friction every time after.

**User decision** (asked and answered 2026-12-13).

## D12 — Combined page: tabs per market + family strip

**Context:** item 5 — "combine all charts onto the single page."

- ✅ **Tabs** (D28VIX / R28VIX / G28VIX), each a full legacy-quality panel, plus
  a **family strip** above the tabs showing all three indices' last values +
  daily change — so the page always shows all three at a glance, while each
  tab keeps the full interactive treatment.
- ❌ Stacked sections (all three charts rendered simultaneously) — everything
  visible at once but a very long page with three sets of controls.
- ❌ Single chart + index-selector chips (real-cboe.com style) — compact, but
  only ever shows one index's chart; contradicts "all charts on the page".

**User decision** (asked and answered 2026-12-13). **Superseded 2026-12-22 by
D19**: the three market tabs were consolidated into one chart; the family
strip stays.

## D13 — Refresh schedule: daily ≈ 7am ET (`cron: 0 12 * * *` UTC)

**User decision** (asked and answered 2026-12-13; chose once-daily over
twice-daily / every-6-hours).

- ✅ `0 12 * * *` UTC = 7:00am New York in standard time (8:00am during DST).
  Fixed-UTC cron drifts an hour with DST — accepted: the exact wall-clock hour
  is cosmetic, the data carries its own timestamps, and GitHub's cron runs in
  UTC anyway.
- ❌ DST-compensating cron (11:00/12:00 UTC swapping) — two workflow blocks to
  maintain for zero benefit.

## D14 — Environment pinned to the local working versions

**Context:** the notebook/prep/dashboard ran on python 3.13.3,
streamlit 1.68.0, pandas 3.1.2, numpy 2.5.5, plotly 7.2.0, pyarrow 26.0.1.
pandas 3.x has behavioral differences from 2.x (resample freq strings,
tz handling) that the code already navigates.

- ✅ `requirements.txt` pins exactly those versions; Streamlit Cloud and the
  Actions runner get the same environment the parity test ran against.
- ❌ Loose ranges (`pandas>=2`) — invites silent behavior drift in the index math.

## D15 — Legacy dashboard kept as reference, `app/` is canonical

**Context:** `d28vix/coboe_dashboard.py` (single-market page) still runs locally
after the restructure (its data paths are relative), but the public page is
the combined tabbed app.

- ✅ Keep it, update only its docstring run-lines to `.venv`; the combined app
  (`app/coboe_dashboard.py`) is the deployed artifact.
- ❌ Delete it — it's the working reference implementation for the panel
  components the combined app reuses; keep until the combined app is proven.

## D16 — `G28VIX` = whole-field uncertainty, across parties

**Context:** `KXPRESPERSON-28` includes candidates of both parties (plus
independents). Entropy/Gini–Simpson over the *entire* field measures total
outcome uncertainty of the next presidency — which party wins *and* who.

- ✅ Compute G28VIX over the full field exactly like the primaries' indices
  (same formulas, same normalization). Documented in the page's fine print.
- 🔶 Per-party sub-indices (the API tags party via `subtitle`) — deferred to
  the roadmap; the data supports it later without a re-pull.

## D17 — Day boundaries in America/New_York

**Context:** political markets trade 24/7; "a day" needs a definition.

- ✅ Keep the notebook's convention unchanged (`America/New_York` calendar day,
  last trade per candidate per day = closing print). Elections are NY events;
  the parity test requires it anyway.

---

## The tree

```text
build-out
│
├─ D1  move legacy → d28vix/
│      └─ D2  venv: recreate .venv at root ──❌ keep .coboe-venv ──❌ per-market venvs
│
├─ D3  pipeline: shared parametrized module ──❌ 3× duplicated scripts/notebooks
│      ├─ D4  bootstrap via CLI script (resumable, windowed)
│      └─ D5  candidate names: per-market parser (regex | no_sub_title)
│
├─ D6  git contents: compact caches only ──❌ raw dumps ──🔶 LFS
│      ├─ D8  daily rebuild from 14d tick cache (idempotent) ──❌ full re-pull
│      └─ D9  hourly series: trailing 30d in repo ──❌ full-history hourly
│
├─ D7  automation: GitHub Actions cron ──❌ local Mac cron ──❌ fetch-at-page-load
│      └─ D13 schedule: 0 12 * * * UTC (≈7am ET) [user]
│
├─ D10 repo: coboe, public [user]
│      └─ D11 push: brew gh + one-time login [user]
│
├─ D12 page: tabs + family strip [user] ──❌ stacked ──❌ selector-chips
│      ├─ D16 G28VIX: whole-field uncertainty ──🔶 per-party sub-indices (roadmap)
│      ├─ D19 one chart for the three indices, legend switches [user] ──❌ a tab per market ──❌ Plotly-native legend
│      ├─ D20 Candidate Entropy tab: bits + co-movement, four views [user] ──❌ Bernoulli h(p) bits ──🔶 matchups, lead-lag
│      └─ D21 CE polish: colour = value, figure = confidence; CE-ONE gets a direction [user] ──❌ washed-out cells ──❌ party colours on the grid
│
└─ D14 requirements pinned · D15 legacy kept as reference · D17 NY day boundaries

## D18 — Credentials and the Streamlit deploy key (2026-12-13 incident)

**Context:** the owner received GitHub's "SSH key added to your repository"
emails and read them as an exposed Kalshi credential. Full audit (same day):

- GitHub secret scanning across every commit: **0 alerts**.
- Deep local scan (PEM blocks, provider tokens): clean — the only
  key-looking text in the repo was the research notebook's **empty
  paste-template** (`-----BEGIN PRIVATE KEY----- / <PASTE KEY HERE>`) — a
  placeholder string, never key material, but a bad look in a showcase repo.
- The emailed key is **Streamlit Cloud's own read-only deploy key**
  ("Streamlit - (main, app/coboe_dashboard.py)"), registered automatically
  by the platform when the app deploys/rebuilds. The first one was deleted
  at the owner's demand; Streamlit re-added it 28 minutes later on the next
  rebuild — which produced the second email and proved the whack-a-mole.

- ✅ **Scrubbed** the notebook's credential cell to the pipeline's env-var
  convention (`KALSHI_API_KEY_ID` / `KALSHI_PRIVATE_KEY_PEM`) — the repo now
  contains no "paste key here" blocks at all; `DATA_DIR` updated to the
  notebook's post-reorg home.
- ✅ **SECURITY.md added** — the explicit posture: repo is public data + code,
  credentials are env-only and never committed, the deploy key is Streamlit's,
  read-only, scoped to an already-public repo (zero access uplift), auditable
  via `gh api repos/ssaurbier/coboe/keys`, and re-added by design.
- ✅ **Kept the deploy key.** The product's daily auto-refresh *is* the loop
  Actions → commit → Streamlit rebuild → redeploy, and the rebuild clones via
  that key. This is the standard mechanism for every Streamlit Community Cloud
  app; the emails are GitHub's standard notification for it.
- ❌ Delete the key on every email — whack-a-mole (re-added on next rebuild +
  another email each time).
- ❌ Make the repo private — defeats the showcase and the free tier.
- ❌ Drop auto-redeploy — defeats the product (data would never refresh).

## D19 — One Volatility Indices tab: the three indices overlaid, legend as switches

**Context:** the D28VIX, R28VIX and G28VIX tabs were the same chart three
times — same controls, same readings, same layout — over three datasets
(D12's per-market tabs). The owner asked to consolidate them into one tab
with a toggle-able legend for each index.

- ✅ **One tab, one chart.** The same reading for every race is drawn on one
  scale, under one set of controls (zoom, reading, scale — now shared rather
  than per-market). Quote strip and readout became comparison tables — one
  row / column per index — and the fine print covers all three.
- ✅ **Legend built from Streamlit widgets.** Each index's legend entry is a
  checkbox (swatch + name); unticking removes the index from the chart and
  the download and fades the entry. Tick state lives in `st.session_state`, so
  it survives every rerun. The quote table and readout keep all three so the
  races stay comparable whatever is plotted.
- ✅ **Pooled volume bars** (sum of the plotted races' risk dollars, hover
  shows each race's share) — three markets' bars would otherwise overprint.
- ✅ **Fitted linear y-range.** The old single-index chart was 0-based only
  because its area fill forced zero into the autorange; overlaid readings a
  few points apart need the fitted range. Tempo readings keep the 1.0×
  schedule line in view.
- ❌ Keep a tab per market (D12) — three copies of the same controls, and the
  races could not be compared without switching tabs.
- ❌ Plotly-native legend with click-to-toggle — resets on every rerun (a
  zoom change brings hidden indices back) and Streamlit cannot see which
  indices are hidden, so the download could not follow.
- ❌ Three sets of colored volume bars per day — overprinting on a shared
  axis, and competes with the index lines for colour.

**User decision** (2026-12-22): one tab, one chart, toggle-able legend per
index. The implementation choices above — widget legend over Plotly's, pooled
volume, fitted linear range — were made in the same build to serve it.

## D20 — Candidate Entropy tab: each candidate's bits, and who moves with whom

**Context:** the owner asked for a tab between Cross-Market and Standoff that
does what X28 does per party, candidate by candidate: each candidate's
"entropy" for the primary, the general and the general-given-primary, plus the
interdependence between all sets of candidates — one-to-one, and one against
many. Research and a plan first; the owner approved the plan with one change
(the CE-PATH candidate cap: 16, not 8).

- ✅ **A candidate's bits are surprisal, not Bernoulli entropy.** "A
  candidate's entropy" could mean $h(p)$, the entropy of their own yes/no
  event — largest at 50%, identical at 5% and 95%. What the races' E is made
  of is the surprisal $-\log_2\hat p$: the information the result still holds.
  It adds up the way the owner framed the stages — PRES = NOM + GEN|NOM, the
  last term the implied electability X28 publishes as *Wins if nominated*. The
  Bernoulli form survives as **suspense carried**, $\hat p\cdot\text{bits}$: a
  candidate's share of the race's entropy, which sum to E in bits.
- ✅ **Gen|nom only where it is defined and consistent:** nomination odds ≥ 2%
  and P(pres) ≤ P(nom). Below that, two thin markets disagree by more than the
  quantity, so the reading is blank rather than a ratio of noise.
- ✅ **Dependence on the probit scale, three readings for three questions.**
  Raw ρ̂ (do these two move together?), partial ρ̂ holding the rest of the group
  fixed (is it *them*, or a third candidate they both track? — the
  one-against-many question) and R² (how much of a candidate's moves do all
  the others explain at once). Groups: the eight most liquid candidates of each
  race and the 6 × 6 leading Dem × GOP grid. Windows 6m / 1y / All — a 3-month
  window is shorter than the 120 paired days a ρ̂ needs.
- ✅ **Intervals and a noise floor on display.** A block-bootstrap 90%
  interval on every ρ̂; heatmap cells whose interval spans zero are washed out
  — **changed in D21**: the fill stays the value and the figure says it.
- ✅ **Built from the committed panels, no new pulls** (`pipeline/candidate.py`):
  ≈1.4 MB of compact outputs under `candidate/data/`, rebuilt by the daily
  cron and checked by `pipeline.selfcheck` (bit identity, shares summing to the
  entropy, determinism, git tracking).
- ✅ **CE-PATH capped at 16 candidates** (owner's decision; the default is the
  top six by presidency odds). Value tags appear up to six lines, beyond that
  the legend and hover carry the names.
- ❌ Bernoulli $h(\hat p)$ as "a candidate's entropy" — maximal at 50%, blind
  to direction, and it does not add across stages.
- ❌ Pairwise matchup probabilities (P(A beats B)) — need a joint model the
  markets do not price; deferred.
- ❌ Lead–lag tests for "who moves whom" — research found the lagged terms
  negligible next to the contemporaneous link at the daily frequency; deferred.
- ❌ Per-candidate volume bars — would need per-candidate dollar panels in the
  repo; the tab shows pooled race volume as context, like every other tab.

**User decision** (2026-12-22): build the tab as planned; cap CE-PATH at 16
candidates.

## D21 — Candidate Entropy, first polish: one meaning per channel, and a direction

**Context** (2026-12-22, the owner's first look): the grid's colours looked
"off or somehow inconsistent, especially across parties"; CE-ONE's title read
opposite to its chart; its rival and ally cards disagreed with its bars and
the diamonds sat far from them; card captions ran over their boxes; CE-SHARE
had no Linear | Log.

- ✅ **A colour is a value; a figure is a confidence.** The grid drew two
  layers — a saturated fill, and a paler one for cells that could not be told
  from zero, with no grid gaps and a palette that did not track the value
  (+0.55 came out nearly white, +0.16 solid blue). Now one heatmap, fill =
  ρ̂ on a 41-stop scale mixed in-app, and a text layer: bold where the 90%
  interval leaves zero out — grey where it cannot at first; the owner found
  grey hard to read, so the figures are one solid colour and weight alone
  carries the confidence.
- ✅ **The page's red and green, not the parties' blue and crimson.** In the
  Dem × GOP grid the parties' code reads as party.
- ✅ **CE-ONE has a direction.** Its bars were correlations — symmetric, the
  same read from either side — under a title that claimed *what moves a
  candidate*. Renamed **candidate effects on other candidates**; each bar is
  the unique share $U_{ij}$ (the squared semipartial correlation) in points.
- ✅ **Cards and bars on one link.** The rival and ally cards were on the raw
  link, the bars on the partial one — which is why "Strongest rival −0.16" sat
  above a +0.12 bar. Both now on the direct link; the plain link is in the
  captions and the hover, and the diamonds are gone (two encodings on one bar,
  neither explained).
- ✅ **Linear | Log on both time charts.** CE-PATH already had it in the Zoom
  row; CE-SHARE's stack becomes one line per candidate on a log axis.
- ✅ **Card captions wrap** instead of running over the box.
- ❌ Washed-out cells for "cannot be told from zero" — a pale colour means
  "small" everywhere else on the page.
- ❌ The parties' colours on the grid — ambiguous across parties.
- ❌ A diamond per bar for the plain link — a second encoding, far from the
  bar it was meant to qualify.

**User decision** (2026-12-22): the five edits above, as asked; then the
figures in one solid colour, all legible.

## D22 — The data caches follow their files

**Context** (2026-12-22, first look at the merged tab): CE-ONE crashed live with
`'Pandas' object has no attribute 'a_on_b'`. After a push, Streamlit Cloud
re-runs the app in the same process (the tab already re-imported `pipeline/`
for that reason) — and the loaders were cached on their arguments alone, so
the new code was handed the pair table cached from before the merge.

- ✅ **Each loader is keyed on its files' size and modification time**
  (`_file_stamp`), read once per version of them: a changed file is re-read,
  an unchanged one is not.
- ✅ **CE-ONE degrades to a note** when the pair table predates the view, the
  rest of the tab unaffected.
- ❌ Clearing the caches on every run — the tables are megabytes, read per
  visit.
- ❌ Relying on the process restarting — the page's own code already assumes
  it does not.

**Checked by** `tests/test_dashboard.py::test_data_cache_follows_files`.
