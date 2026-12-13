# Security Policy · `ssaurbier/coboe`

## What this repo is

A public data product: Python code and **public market data only** (Kalshi
trade prices — every trade on a public exchange) plus derived indices. It
requires **no credentials to operate** — the daily pipeline pulls everything
it needs anonymously from Kalshi's public market-data API, and the GitHub
Actions workflow authenticates with GitHub's built-in per-run token.

## Credentials: none in the repo, ever

| Credential | How it's handled |
|---|---|
| Kalshi API key (optional) | **Environment variables only** — `KALSHI_API_KEY_ID` / `KALSHI_PRIVATE_KEY_PEM` (`pipeline/config.py`). Only useful for a calmer rate-limit bucket; the pipeline defaults to anonymous. The research notebook uses the same env-var convention (its original paste-in template block was an **empty placeholder — no key material ever existed in git** — scrubbed 2026-12-13 for presentation hygiene). |
| GitHub Actions | Uses the workflow's own ephemeral `GITHUB_TOKEN` (contents: write, this repo only). No personal tokens, no PATs, no secrets configured. |
| Deployment host | Streamlit Community Cloud, connected via the owner's GitHub OAuth (the owner deploys apps themselves in the console). |

If you ever suspect a Kalshi key was exposed: rotate it at
kalshi.com → Account Settings → API Keys. Nothing in this repo or pipeline
would need to change — credentials live outside it by design.

## About the "Streamlit" SSH key on this repo

If GitHub emailed you *"The following SSH key was added to the
ssaurbier/coboe repository… Streamlit - (main, app/coboe_dashboard.py)"* —
that is **Streamlit Community Cloud's own deploy key**, registered
automatically when the app is deployed so its builders can clone the repo
for builds and redeploys. GitHub notifies the repo owner on every deploy-key
change; this email is expected and repeats whenever the app is redeployed.

Properties of that key:

- **read-only** (`read_only: true` — audit anytime with
  `gh api repos/ssaurbier/coboe/keys`);
- it is Streamlit's public key, **not any credential of the owner's** —
  the owner's Kalshi/GitHub keys never enter this repo;
- it grants clone access to a repository that is **already fully public** —
  zero access beyond what any anonymous visitor has;
- it cannot authenticate anyone to anything else (deploy keys are scoped to
  this one repo, read-only).

Removing it is self-defeating: the next deploy/rebuild re-adds it (and
triggers another email). **The daily auto-refresh architecture depends on
Streamlit's rebuilds** (GitHub Actions commits fresh data → Streamlit
redeploys the public page), and the deploy key is how those rebuilds
clone. It is kept deliberately, with this rationale, as part of the
architecture (see `specs/decision-tree.md` D18).

## Audits

| Check | Result |
|---|---|
| GitHub secret scanning (all commits) | **0 alerts** |
| Full-worktree pattern scan (PEM blocks, provider tokens, AWS/GH/OpenAI-style keys) | clean — only coincidental base64 inside matplotlib PNG outputs (case-insensitive `aKIa…` fragments), verified non-matching to real formats |
| Committed data files | derived market-data parquet/CSV only; raw trade dumps and venvs are gitignored (`d28vix/data/**` allowlist) |

## Reporting

Open a private GitHub security advisory on this repo, or email the owner
via the address on the GitHub profile. Please include reproduction steps
and what you believe is exposed.