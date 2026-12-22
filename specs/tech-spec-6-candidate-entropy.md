# Tech Spec 6 — The Candidate Entropy Tab

Fulfills PRD **F7**. Related: [PRD](../PRD.md) · [decision tree](decision-tree.md) (D20).

## 1. Goal

A tab between Cross-Market and Standoff — **Candidate Entropy** — that does
what X28 does per party for each candidate: how much of a race's suspense sits
with one candidate, and which candidates' odds rise and fall together. The
owner's brief: each candidate's "entropy" for the primary, the general and the
general-given-primary, and the interdependence between all sets of candidates
— one-to-one and one-against-many.

No new data: everything is built from the three committed daily panels.

## 2. What "a candidate's entropy" means (research)

- **Bits, as surprisal.** The entropy of a candidate's own yes/no event,
  $h(p)$, is largest at 50% and identical at 5% and 95% — useless for ranking
  contenders. The quantity E is made of is the surprisal $-\log_2\hat p$: the
  information the candidate's result still holds. It adds across stages
  exactly, $$\text{PRES}=-\log_2 P(\text{pres})=\underbrace{-\log_2
  P(\text{nom})}_{\text{NOM}}+\underbrace{-\log_2 P(\text{pres}\mid\text{nom})}_{\text{GEN|NOM}},$$
  the last term the implied electability X28 publishes as *Wins if nominated*.
- **Suspense carried.** $c_i=\hat p_i\cdot\text{bits}_i$ is the $i$-th term of
  the race's entropy: $\sum_i c_i=H$ in bits. It is the Bernoulli form put to
  its proper use — a candidate's *share* of the race's suspense.
- **Gen|nom is not always defined.** $q_i=g_i/n_i$ is published only when
  $n_i\ge 0.02$ and $g_i\le n_i$. Below that, two thin markets disagree by more
  than the quantity (a thin candidate's $q$ would exceed 1); the reading is blank
  rather than a ratio of noise. Nine of the 25 board candidates are thin today.
- **Half the suspense is the field.** In the Democratic primary the eight
  itemised candidates carry 2.19 of 4.40 bits; everyone else on the board
  carries 2.21. CE-SHARE's grey cap is the finding, not an artefact.
- **Co-movement is contemporaneous.** Lead–lag terms at the daily frequency
  are negligible next to the same-day link, so the tab measures the link, not
  direction. Raw and partial links differ in exactly the cases the owner
  asked about: Ossoff × Buttigieg have a plain ρ̂ of 0.00 and a partial of
  +0.24 — a one-against-many relation a pairwise table hides.
- **Matchup probabilities** (P(A beats B)) need a joint model the markets do
  not price. Deferred.

## 3. Definitions

For a candidate $i$ (completed NY days; $\hat p$ the closed fields of §1 of
the PRD):

| Reading | Formula | Published |
|---|---|---|
| NOM | $-\log_2 n_i$ | $n_i>0$ |
| PRES | $-\log_2 g_i$ | $g_i>0$ |
| GEN\|NOM | $-\log_2 (g_i/n_i)$ | $n_i\ge 0.02$ and $g_i\le n_i$ |
| CARRIED | $\hat p_i\cdot\text{bits}_i$ (presidency and nomination) | same |
| odds | $100\,n_i$, $100\,g_i$, $100\,q_i$ | same |

**Board:** named candidates priced in both a primary and the general, liquid in
either. **Liquid:** ever priced ≥ 5¢ on ≥ 100 days.

**Co-movement** of a group's liquid candidates, on the daily probit innovations
$\Delta z_{i,t}$, $z=\Phi^{-1}(\hat p)$ clipped at 0.01 (as VRS):

| Reading | Formula | Question |
|---|---|---|
| raw $\hat\rho_{ij}$ | Pearson correlation of $\Delta z_i,\Delta z_j$ over the window | do these two move together? |
| partial $\hat\rho_{ij\cdot S}$ | $-\omega_{ij}/\sqrt{\omega_{ii}\omega_{jj}}$, $\Omega=C^{-1}$ | is it them, or a third candidate both track? |
| $R^2_i$ | $1-1/(C^{-1})_{ii}$ | how much of $i$'s moves do all the others explain? |

- **Groups:** the 8 most liquid candidates of each race (28 pairs, lower
  triangle) and the leading 6 Democrats × 6 Republicans (36 pairs, full grid).
- **Windows:** 6 months (default), 1 year, all. A 3-month window is shorter
  than the 120 paired days a link needs, so it is not offered.
- **Intervals:** seeded circular block bootstrap, 1,000 resamples, 10-day
  blocks, 90%. A link is published after 120 paired days; a candidate whose
  price never moves in the window sits out the partials.
- **Through time:** the expanding ρ̂ from the 120th paired day, with its count,
  and the trailing 180-day ρ̂.

**Race readout:** entropy $H$ in bits and its 1D change, effective candidates
$2^H$, the leader's and top-3 share of the suspense, total correlation
$\sum_i h(\hat p_i)-H$ (how much the candidates' "will they win?" questions
overlap), candidates priced / liquid.

## 4. Pipeline

`pipeline/candidate.py`, rebuilt by `pipeline.update` after the three markets
and X28/VRS. Outputs under `candidate/data/` (committed, ≈1.4 MB):

| File | Shape |
|---|---|
| `db_candidate_daily.parquet` | long, one row per candidate-day: odds, the three bit readings, suspense carried |
| `db_candidate_share.parquet` | wide, suspense carried per `race\|candidate` (top 8 itemised + rest + unlisted) |
| `db_candidate_rho.parquet` | wide, per pair: expanding ρ̂, trailing-180 ρ̂, n (zstd, no dictionaries: 1.39 → 0.88 MB) |
| `db_candidate_dep.parquet` | long, per window × pair: n, ρ̂, 90% interval, partial ρ̂ |
| `db_candidate_one.parquet` | long, per window × candidate: R², n |
| `db_candidate_stats.json` | the snapshot: races, groups, strongest pairs, the board |

`pipeline.selfcheck` verifies: the bit identity wherever $q$ is published; $q$
only above the floor and inside $[0,1]$; the share sums equal `entropy_bits`;
ρ̂ inside $[-1,1]$ and inside its interval; R² inside $[0,1]$; the snapshot
matches the frames; two builds are identical; nothing is stale or untracked.

## 5. Layout

```text
│  CoBOE Candidate Entropy Indices · CE
│  [Democratic primary · suspense 4.40 b] [Republican primary 3.66 b] [General election 4.55 b]
│  Zoom  (3m 6m 1y All)                                   Linear | Log      ← or: Window (6m 1y All)
│  view ▾ (CE-PATH / CE-SHARE / CE-DEP / CE-ONE)   reading ▾              Download ↓
│  the view's own controls · legend
│  the view's chart(s)
│  Candidate Entropy Readout: one column per race
│  The Candidate Board: Democrats | Republicans
│  fine print
```

The top pills row is drawn above the view dropdown it depends on (zoom and
scale for the time charts, the estimation window for the dependence views), so
it reads the dropdown's value from the previous run.

### CE-PATH — a candidate's bits over time

- **Candidates:** a multiselect over the board, `max_selections=16`
  (owner's cap), default the top six by presidency odds. Democrats in blue
  shades, Republicans in red shades, one colour per candidate in every view.
- **Reading:** the eight readings of §3. Bits readings get a fitted axis and a
  dotted line at 1 bit (an even two-way race); odds and suspense carried start
  at zero, odds with a dotted line at 50%. $q$ is drawn with gaps where it is
  unpublished.
- **Value tags** at the end of each line up to six; beyond that the legend
  (colour chips) and the hover carry the names. Laid out by the shared
  no-overlap relaxation (`_spread_tags`).
- **Volume:** the three races pooled. **Log scale:** `_log_axis`, as elsewhere.

### CE-SHARE — the race's suspense, split by candidate

One race at a time (pills). Stacked areas of suspense carried: the eight most
liquid itemised at the bottom (leader first), *everyone else on the board*,
*unlisted* on top; a navy line marks the top edge, the race's entropy, with
its value as a tag. The wordmark sits inside the grey cap. This race's volume
bars. A note gives the three totals at the last date.

### CE-DEP — who moves with whom

Two charts. Left, the pair grid: crimson (−1) ↔ white (0) ↔ blue (+1), the
value in each cell, a colour bar. Cells whose 90% interval spans zero are
washed out (partials: $|\hat\rho|<2/\sqrt n$); cells without an estimate are
blank. Hover: the interval, n, and the partial link. Right, one pair's
expanding ρ̂ with its Fisher band (90%, $n-3$), the trailing-180 estimate
dashed, the line at zero — opening on the strongest pair of the window. The
**Estimate** pills swap raw and partial links; the pair dropdown is keyed per
group (a Streamlit selectbox keeps its *index* when its options change, which
would land a new group on an arbitrary pair).

### CE-ONE — what moves a candidate

One candidate (dropdown, keyed per group) against the rest of the group. Four
cards — **Share of moves explained** (R²), **Group average**, **Strongest
rival** and **Strongest ally** (the most negative and most positive raw link,
an ally only from +0.02) — then a bar per other candidate with an estimate:
the partial link, the raw link as a diamond, sorted.

### The board

Two tables (Democrats | Republicans), every board candidate by presidency
odds: nomination and presidency odds, *Wins if nominated* ($q$, a dash when
thin), **Bits to the presidency** as a bar split into nomination and
general-if-nominated (grey and unsplit when thin), suspense carried, and the
1D change in presidency odds.

## 6. State

Keys: `zoom_ce`, `scale_ce`, `variant_ce`, `reading_ce`, `ce_cands`,
`race_ce`, `window_ce`, `group_ce`, `est_ce`, `pair_ce_<group>`,
`cand_ce_<group>`, `dl_ce`. Downloads: `CE-PATH_<zoom>.csv`,
`CE-SHARE_<race>_<zoom>.csv`, `CE-DEP_<group>_<window>.csv`,
`CE-ONE_<group>_<window>.csv`.

## 7. Acceptance criteria

1. The tab sits between Cross-Market and Standoff and renders for a logged-out
   visitor with its three suspense cards equal to each race's `entropy_bits`.
2. CE-PATH: the multiselect is capped at 16 and opens on the top six; one line
   per candidate; a value tag per line up to six, none overlapping; each
   reading plots the same candidates on its own scale; the CSV carries a
   column per candidate.
3. CE-SHARE: ten stacked bands per race whose sum is the top edge, equal to
   the race's entropy.
4. CE-DEP: a lower triangle within a race and a full 6 × 6 grid across
   parties; every cell inside $[-1,1]$; the pair chart opens on the strongest
   pair; only estimable windows are offered.
5. CE-ONE: one bar per other candidate with an estimate, each equal to the
   partial link; the cards and the board are on the page.
6. Works identically on Streamlit Community Cloud (repo-relative paths only);
   `pipeline.selfcheck` and `tests/test_dashboard.py` stay green.

Criteria 1–5 are checked headlessly by `tests/test_dashboard.py`
(`test_candidate_path`, `test_candidate_share`, `test_candidate_dep`,
`test_candidate_one`, plus the tab order in `test_page_renders`); CI runs them
on every pull request and push to `main`.
