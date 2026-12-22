# CoBOE Political Indices — Product Requirements Document

| | |
|---|---|
| **Product** | CoBOE Political Index Dashboard (public web page) |
| **Owner** | Steven Saurbier |
| **Status** | Approved — build in progress |
| **Date** | 2026-12-13 |
| **Related** | [specs/decision-tree.md](specs/decision-tree.md), [specs/tech-spec-2-r28vix-g28vix.md](specs/tech-spec-2-r28vix-g28vix.md), [specs/tech-spec-3-daily-updates.md](specs/tech-spec-3-daily-updates.md), [specs/tech-spec-4-deployment.md](specs/tech-spec-4-deployment.md), [specs/tech-spec-5-combined-page.md](specs/tech-spec-5-combined-page.md), [specs/tech-spec-6-candidate-entropy.md](specs/tech-spec-6-candidate-entropy.md) |

---

## 1. Vision

One public, CoBOE-branded page that shows **how uncertain the 2028 U.S. presidential
race is, and how violently the market is repricing it** — for each of the three
Kalshi events that define the race:

| Index | Event | Kalshi event ticker | What it measures |
|---|---|---|---|
| **D28VIX** | 2028 Democratic presidential primary | `KXPRESNOMD-28` | Uncertainty of the Democratic nomination |
| **R28VIX** | 2028 Republican presidential primary | `KXPRESNOMR-28` | Uncertainty of the Republican nomination |
| **G28VIX** | Next presidential election (person) | `KXPRESPERSON-28` | Uncertainty of the general-election winner (all parties) |
| **VRS** | 2028 Republican "will run" contracts (Vance, Rubio) | `KX2028RRUN-28` | Joint odds of the two announcement decisions: both / only Vance / only Rubio / neither |
| **CE** | the three races together, candidate by candidate | — (built from the three panels above) | Each candidate's bits and the suspense they carry; who moves with whom |

Each index aggregates the full field of candidate contracts — every trade price
is a risk-neutral probability — into model-free readings, exactly the way the
CBOE VIX aggregates a strip of SPX options. The page refreshes **daily, fully
automatically**, and is hosted **on Streamlit Community Cloud from a public
GitHub repo** so anyone can visit.

> CoBOE ("Conrad's Board of Options Entropy") is an affectionate tribute to Cboe
> Global Markets and to Conrad. It is not affiliated with, endorsed by, or in
> any way aware of Cboe, Kalshi, or any candidate. Nothing on the page is
> investment advice.

## 2. Background

D28VIX already exists as a working one-market pipeline inside `2028presidential.ipynb`:
a full pull of every trade on the `KXPRESNOMD-28` event (~3.1M ticks, 2025-01 → now),
a daily cross-section model (last-price panels, normalized probability field), and a
volatility-index family (E / V / RV30 / RV7). `prep_dashboard_data.py` turns those
outputs into dashboard parquets, and `coboe_dashboard.py` renders a polished
Cboe-skinned Streamlit page — currently local-only, single-index.

This build-out productizes that research into a shared pipeline, clones it onto two
new markets (R28VIX, G28VIX), combines all three indices onto a single tabbed page,
and takes the whole thing to a public URL with daily automated data refresh.

## 3. Users

1. **The general public** — anyone visiting the page; no login, no explanation
   needed beyond the built-in fine print. Primary design audience.
2. **The owner** — monitoring the race, the indices, and the data pipeline's
   health (freshness, volume, anomalies).
3. **Future CoBOE research** — the pipeline is the foundation for more races
   and more index families ("more races to come").

## 4. Index definitions (the product)

From the completed-day closed probability simplex `p̂ᵢ` (closing-window bid-ask
midpoint or VWAP per candidate per completed `America/New_York` day,
forward-filled after first trade, Power-devigged when `Σ pᵢ > 1`, and paired
with an explicit unlisted residual `1 − Σ pᵢ` when `Σ pᵢ < 1`):

| Reading | Formula | Meaning |
|---|---|---|
| `*-E` | `100 · (1 − exp(−H(p̂))) = 100 · (1 − 1/¹D)` where `H(p̂) = −Σ p̂ᵢ ln p̂ᵢ` | N-invariant Shannon dispersion (0–100) — how undecided the full field is |
| `*-V` | `100 · (1 − Σ p̂ᵢ²) = 100 · (1 − 1/²D)` | Gini–Simpson (0–100) — L2 martingale variance budget (`0 ≤ V ≤ E < 100`) |
| `*-RV30` | `√(EWMA₃₀(d_FR²) · 365)` where `d_FR = 2 arccos(Σ √(p̂_t · p̂_{t−1}))` | 30d annualized Fisher–Rao simplex velocity (rad/√yr) |
| `*-RV7` | `√(EWMA₇(d_FR²) · 365)` | Fast 7d annualized Fisher–Rao simplex velocity (rad/√yr) |
| `*-T30` / `*-T7` | `EWMA_k(4·JSD_bits) / (H_bits / (T − t))` | Information Tempo (× steady-state martingale pace to resolution) |
| `X28` (Cross-Market) | `H(Winner) = H(Bloc) + H(Cand \| Bloc)` & `D_KL(p̂_{G\|Party} \|\| p̂_Primary)` | Party-vs-Primary decomposition & per-party Electability Divergence |
| `VRS` (Standoff) | `P(A∩B) = Φ₂(Φ⁻¹(P_V), Φ⁻¹(P_R); ρ̂)`, `ρ̂` = tetrachoric correlation of the two contracts' daily probit innovations | The 2×2 joint of two non-exclusive "will run" decisions; Fréchet bounds, block-bootstrap 90% intervals, field-level and ten-estimator robustness |
| `CE` (Candidate Entropy) | `PRES = NOM + GEN\|NOM` in bits (`−log₂ P(pres) = −log₂ P(nom) − log₂ P(pres\|nom)`), suspense carried `p̂ᵢ · bitsᵢ` (sums to `H`), raw / partial `ρ̂`, `R²` and unique shares `Uᵢⱼ` (what one candidate alone accounts for of another's moves) of daily probit innovations | Per-candidate information budget, each candidate's share of a race's entropy, and the co-movement of candidates' odds |
| `entropy_bits` | `H(p̂) / ln 2` (with effective field `¹D = 2^H`, contenders `²D`) | Raw Shannon entropy in bits — KL martingale information budget |
| `n_priced` | count of candidates with `p > 0` | Breadth of the active listed field |

Volume bars on every chart are **symmetric minority-side risk dollars**
(`min(p, 1 − p) · count`), preserving YES/NO symmetry while preventing
sub-penny program-trading churn on longshot contracts from dominating.

## 5. Requirements

Feature numbering matches the build request. Detailed engineering specs live in the
linked tech specs.

### F1 — Restructure into `d28vix/` ✅
Everything that was at the root of the kalshi folder moves into `d28vix/` unchanged
(notebook, prep script, legacy dashboard, `.streamlit/`, `data/`). The notebook is
preserved as the original research artifact. The old `.coboe-venv` (which embeds
absolute paths and breaks when moved) is replaced by a repo-root `.venv` rebuilt
from the exact same package freeze. [spec 2](specs/tech-spec-2-r28vix-g28vix.md)

### F1a — Documentation housecleaning ✅
This PRD, four tech specs (one per feature below), and a
[decision tree](specs/decision-tree.md) recording every decision — including
branches/forks considered and rejected — ship inside the repo under `specs/`.

### F2 — R28VIX + G28VIX pipelines
Near-exact duplicates of the D28VIX pipeline (same math, same outputs, same
folder layout) for the two new markets, productionized as one **shared,
parametrized pipeline module** instead of copy-pasted per-market scripts, with a
**parity test** proving the shared code reproduces the notebook's D28VIX numbers
exactly. [spec 2](specs/tech-spec-2-r28vix-g28vix.md)

- R28VIX — `KXPRESNOMR-28`, 67 markets, history from 2024-11.
- G28VIX — `KXPRESPERSON-28`, 54 markets, history from 2025-05. Candidate names
  come from `no_sub_title` / `custom_strike["Pres candidate"]` (market titles are
  generic). G28VIX is whole-field uncertainty across parties.

### F3 — Daily automated refresh
A GitHub Actions cron job (**12:00 UTC ≈ 7am ET daily**) pulls the trailing
trade window for all three markets from the public Kalshi API, rebuilds the
affected index rows, commits the refreshed data, and pushes. Streamlit Community
Cloud redeploys automatically on push. No machine needs to stay awake.
[spec 3](specs/tech-spec-3-daily-updates.md)

### F4 — GitHub + Streamlit Community Cloud deployment
Repo `coboe` (public) on GitHub hosts code + compact committed data (raw trade
CSVs stay local; only `db_*` dashboard parquets + rebuild caches are committed —
a few MB). The app is deployed from the repo at **`coboe.streamlit.app`** (main
file `app/coboe_dashboard.py`, Python 3.13, requirements pinned).
[spec 4](specs/tech-spec-4-deployment.md)

### F5 — One page, all indices
A single page with a **family strip** (all three indices' last values + daily
change, always visible) and **one Volatility Indices tab** that charts D28VIX,
R28VIX and G28VIX together: the same reading (E / V / RV30 / RV7 / T30 / T7)
for every race on one scale, under one set of controls — zoom pills (1D … All),
reading dropdown, Linear/Log scale, CSV download — and a **toggle-able legend**
(the three indices' swatches are switches: an unticked index leaves the chart
and the download). The tab is a full panel: quote table (one row per index:
last / change / open / high / low / prev close / last updated), interactive
chart with pooled volume bars and rangeslider, a readout table (one column per
index), and fine print covering all three indices. *(Originally three
per-market tabs — consolidated 2026-12-22, decision D19.)*
[spec 5](specs/tech-spec-5-combined-page.md)

### F6 — Vance & Rubio Standoff tab (VRS)
A tab to the right of Cross-Market, "Mark's Vance & Rubio Standoff", answering
four questions with statistically robust, displayed intervals: the odds that
Vance runs and Rubio doesn't, that Rubio runs and Vance doesn't, that both
run, and that neither runs ("runs" = announces a 2028 Republican presidential
campaign before Jan 1, 2028, per Kalshi `KX2028RRUN-28`). The two contracts are
not mutually exclusive, so their YES prices are marginals with nothing to
devig; the missing dependence is estimated from the contracts' own history
(daily probit-scale innovations → tetrachoric ρ̂, seeded circular block
bootstrap), turned into the 2×2 by a Gaussian copula, bounded by the
Fréchet–Hoeffding envelope, and stress-tested against nine alternative
estimators (Newey–West long-run, multi-day horizons, both-traded days, price
scale, trailing window, field mean across every liquid contract in the
event). The tab shows four answer cards with 90% intervals, a four-variant
interactive chart, a readout grid, a 2×2 area chart, a dependence-sensitivity
chart, a field histogram and the robustness table. Pipeline:
`pipeline/standoff.py`, refreshed by the same daily cron; outputs and the
event's full tick cache are committed under `standoff/`; `pipeline.selfcheck`
verifies the copula identities, the Fréchet envelope, 2×2 bookkeeping,
determinism and git tracking.

### F7 — Candidate Entropy tab (CE)
A tab between Cross-Market and Standoff, "Candidate Entropy", that does what
X28 does per party for each candidate. Four views: **CE-PATH** (a candidate's
bits over time — presidency, nomination, general-given-nomination, suspense
carried, or the odds themselves — for up to 16 candidates at once, default
the top six; Linear or Log), **CE-SHARE** (a race's suspense stacked by
candidate, the top edge being the race's entropy; on a log scale, one line
per candidate), **CE-DEP** (who moves with whom: a pair grid among the eight
most liquid candidates per race and the leading six Democrats against the six
leading Republicans, plain or direct link on one red–white–green scale whose
figure is bold when the link can be told from zero and regular when it
cannot, all in one solid colour,
with each pair's history) and **CE-ONE** (candidate effects on other
candidates: how much of each other candidate's daily moves the chosen one
alone accounts for, and their strongest rival and ally by the direct link).
The tab's header
shows each race's entropy in bits with its daily change, its readout the
effective number of candidates, the leaders' share and the total correlation,
and its board every candidate's odds and bits. Pipeline: `pipeline/candidate.py`,
built from the three committed panels with no new pulls, refreshed by the same
daily cron; outputs committed under `candidate/`; `pipeline.selfcheck` checks
the bit identity, that the shares sum to the entropy, determinism and git
tracking. *(Added 2026-12-22, decision D20.)*
[spec 6](specs/tech-spec-6-candidate-entropy.md)

## 6. Success criteria

1. `pipeline/selfcheck.py` parity: D28VIX rebuilt from local raw data matches the
   existing `kxvix.csv` / `db_stats.json` exactly (float tolerance) — the shared
   pipeline is provably the same model.
2. R28VIX + G28VIX bootstraps complete; sanity checks pass (indices ∈ [0, 100],
   trade totals consistent with API `volume_fp`, dates current).
3. The daily-update job is **idempotent** (second run → zero diff) and its
   GitHub Actions workflow lands a fresh-data commit when manually dispatched.
4. The public URL loads for a logged-out visitor; all five tabs render and
   interact correctly (zoom / reading / scale / legend toggles / download /
   the Candidate Entropy tab's four views, its Linear | Log on both time
   charts);
   charts show volume bars, rangesliders, and current annotations.
5. Repo stays small (committed data < ~10 MB); no secrets or credentials in the
   repo; raw 600 MB trade CSVs excluded from git.

## 7. Non-goals (explicitly out of scope for v1)

- No accounts, auth, or paywall — public page, public data.
- No trading signals or investment advice — read-only research product.
- No intraday/streaming refresh — daily cadence (data itself trades 24/7;
  the index family includes intraday hourly series for 1D/5D zooms, but the
  refresh cycle is daily).
- No Compare / critical-period overlays — the legacy dashboard code already
  has placeholders ("v2") for these; deferred again.
- No additional races or index families — the pipeline is parametrized, so
  adding a market should be a config entry + bootstrap, but none are added now.
  (The Candidate Entropy tab, F7, was added afterwards on request.)
- No prediction or aggregation beyond what the markets themselves imply.

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Anonymous API rate limits throttle bootstraps (2 big full-history pulls) | Token-bucket client that mirrors Kalshi's limits + resumable per-market checkpoints + automatic 400-page-guard re-splitting |
| GitHub Actions cron drifts / misses a day | Workflow is `workflow_dispatch`-triggerable; next run heals; cache window (14d) tolerates multi-day gaps |
| New candidates listed mid-race change the field | Update run re-lists event markets each time and pulls full history for new tickers |
| Kalshi changes API shape / renames fields | Client is small + field-normalization step in one place (`pipeline/kalshi.py`) |
| pandas 3.x behavior differences vs notebook env | Requirements pinned to the exact working versions; parity test guards the math |
| Global git LFS filter (`required = true`) blocks commits | Verify `git lfs` works in-repo before first commit; data files are plain git blobs |
| Streamlit Cloud env drift from local | Same pinned `requirements.txt`; no local paths in app code |

## 9. Roadmap after v1

- Compare mode (overlay two indices) — the legacy code's "v2" placeholder.
- Critical-period shading toggle (already wired in legacy code, off by default).
- Per-candidate probability charts (the notebook's cell-17 style) per tab —
  delivered 2026-12-22 as the Candidate Entropy tab (F7).
- Party sub-indices for G28VIX (the API's `subtitle` field carries party tags).
- More races: any Kalshi multi-candidate event is a config entry away.