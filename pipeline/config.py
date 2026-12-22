"""Per-market configuration — the single place anything market-specific lives.

The pipeline (API client, index math, caches, bootstrap/update CLIs) is
market-agnostic; a fourth race is a new Market entry here plus one bootstrap
run (decision tree D3; PRD §9 roadmap). The cross-contract analyses register
here too: cross-market paths (X28) and the Vance–Rubio Standoff (VRS).
"""
from __future__ import annotations

import os
import pathlib
import re
import typing as t
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TZ = "America/New_York"          # political markets run on the NY calendar (D17)

API_BASE = "https://external-api.kalshi.com/trade-api/v2"

# Optional authenticated access (calmer bucket): set KALSHI_API_KEY_ID +
# KALSHI_PRIVATE_KEY_PEM in the environment. Everything the pipeline pulls is
# public market data — anonymous is the default (spec 2 §3).
API_KEY_ID = os.environ.get("KALSHI_API_KEY_ID", "").strip()
PRIVATE_KEY_PEM = os.environ.get("KALSHI_PRIVATE_KEY_PEM", "").strip()

# Daily-update window (days of raw ticks kept in the committed cache) — see
# spec 3 §3: covers 1D/5D intraday zooms, late trades, and ≥2 missed runs.
TICK_CACHE_DAYS = 14
# How far back the hourly dashboard series reaches (app only asks for ≤6d).
HOURLY_TAIL_DAYS = 30


def clean_title(title: str) -> str:
    """'Will Andy Beshear be the Democratic Presidential nominee?' → 'Andy Beshear'."""
    m = re.match(r"^Will\s+(.+?)\s+be\b", str(title))
    return m.group(1) if m else str(title)


def pres_candidate(market: t.Mapping[str, t.Any]) -> str:
    """KXPRESPERSON markets have generic titles — the candidate is no_sub_title
    == custom_strike['Pres candidate'] (verified against live API responses)."""
    return str(market.get("no_sub_title")
               or (market.get("custom_strike") or {}).get("Pres candidate")
               or market.get("ticker", "?"))


def run_candidate(market: t.Mapping[str, t.Any]) -> str:
    """KX2028RRUN markets share one generic title; the candidate is no_sub_title
    (verified against live API responses: 'J.D. Vance', 'Marco Rubio')."""
    return str(market.get("no_sub_title") or market.get("ticker", "?"))


def nominee_candidate(market: t.Mapping[str, t.Any]) -> str:
    """Primary markets (KXPRESNOMD/R): the title names the candidate —
    'Will <Name> be the nominee …' → '<Name>'."""
    return clean_title(str(market.get("title", "")))


@dataclass(frozen=True)
class Market:
    key: str                  # repo folder ("d28vix")
    event_ticker: str         # Kalshi event ticker ("KXPRESNOMD-28")
    index_name: str           # CoBOE index name ("D28VIX")
    event_title: str          # human-facing title
    resolution_note: str      # fine-print line about resolution
    resolution_date: str      # ISO YYYY-MM-DD expected contract resolution date
    candidate_of: t.Callable[[t.Mapping[str, t.Any]], str]
    window_days: int = 10     # bootstrap re-split ladder seed for mega-books

    @property
    def data_dir(self) -> pathlib.Path:
        return REPO_ROOT / self.key / "data" / self.event_ticker

    @property
    def raw_dir(self) -> pathlib.Path:
        return self.data_dir / "raw"

    @property
    def paths(self) -> dict[str, pathlib.Path]:
        d = self.data_dir
        return {
            "kxvix":             d / "kxvix.csv",
            "panel_daily":       d / "panel_daily.parquet",
            "dollars_daily":     d / "dollars_daily.parquet",
            "panel_hourly_tail": d / "panel_hourly_tail.parquet",
            "tick_cache":        d / "tick_cache.parquet",
            "meta":             d / "cache_meta.json",
            "db_daily":          d / "db_kxvix_daily.parquet",
            "db_hourly":         d / "db_kxvix_hourly.parquet",
            "db_vol_daily":      d / "db_vol_daily.parquet",
            "db_vol_hourly":     d / "db_vol_hourly.parquet",
            "stats":             d / "db_stats.json",
            "all_trades_local":  d / f"{self.event_ticker}_all_trades.parquet",
        }


MARKETS: dict[str, Market] = {
    "d28vix": Market(
        key="d28vix",
        event_ticker="KXPRESNOMD-28",
        index_name="D28VIX",
        event_title="2028 Democratic Presidential Primary",
        resolution_note="contracts resolve 2028-11-07, the day after the 2028 general election",
        resolution_date="2028-11-07",
        candidate_of=nominee_candidate,
    ),
    "r28vix": Market(
        key="r28vix",
        event_ticker="KXPRESNOMR-28",
        index_name="R28VIX",
        event_title="2028 Republican Presidential Primary",
        resolution_note="contracts resolve 2028-11-07, the day after the 2028 general election",
        resolution_date="2028-11-07",
        candidate_of=nominee_candidate,
    ),
    "g28vix": Market(
        key="g28vix",
        event_ticker="KXPRESPERSON-28",
        index_name="G28VIX",
        event_title="Next Presidential Election",
        resolution_note="contracts resolve after the next inauguration (expected 2029-01-21)",
        resolution_date="2029-01-21",
        candidate_of=pres_candidate,
    ),
}

CROSSMARKET_DIR = REPO_ROOT / "crossmarket" / "data"
CROSSMARKET_PATHS = {
    "daily": CROSSMARKET_DIR / "db_crossmarket_daily.parquet",
    "csv":   CROSSMARKET_DIR / "crossmarket.csv",
    "stats": CROSSMARKET_DIR / "db_crossmarket_stats.json",
}

# ── Candidate Entropy (CE) ────────────────────────────────────────────────────
# Per-candidate readings built from the three committed daily panels (no event
# of its own, no extra pulls): bits to the presidency by stage, the entropy each
# candidate carries, and the co-movement of candidates' odds. Compact outputs
# only (D6); rebuilt by the daily update like the cross-market table.
CANDIDATE_DIR = REPO_ROOT / "candidate" / "data"
CANDIDATE_PATHS = {
    "daily": CANDIDATE_DIR / "db_candidate_daily.parquet",   # one row per candidate-day
    "share": CANDIDATE_DIR / "db_candidate_share.parquet",   # entropy carried, wide, per race
    "rho":   CANDIDATE_DIR / "db_candidate_rho.parquet",     # pair ρ̂ over time, wide
    "dep":   CANDIDATE_DIR / "db_candidate_dep.parquet",     # ρ̂ per estimation window, long
    "one":   CANDIDATE_DIR / "db_candidate_one.parquet",     # one-vs-the-field R², long
    "stats": CANDIDATE_DIR / "db_candidate_stats.json",
}

# ── Vance–Rubio Standoff (VRS) ───────────────────────────────────────────────
# One Kalshi event of NON-mutually-exclusive binary contracts ("announces a
# 2028 Republican presidential campaign before Jan 1, 2028"): each YES price is
# that candidate's marginal P(run) with nothing to devig. The pair A/B are the
# two contracts whose joint 2×2 the tab answers. `run_candidate` names them.
# Unlike a Market, the event's whole trade history is small (~20k trades), so
# its full tick cache is committed and every daily row is rebuilt from scratch.
STANDOFF_EVENT = "KX2028RRUN-28"
STANDOFF_PAIR = {"a": "KX2028RRUN-28-JVAN",      # J.D. Vance
                 "b": "KX2028RRUN-28-MRUB"}      # Marco Rubio
STANDOFF_RESOLUTION_DATE = "2028-01-01"          # both contracts' close/expiry
STANDOFF_DIR = REPO_ROOT / "standoff" / "data"
STANDOFF_PATHS = {
    "tick_cache": STANDOFF_DIR / STANDOFF_EVENT / "tick_cache.parquet",
    "meta":       STANDOFF_DIR / STANDOFF_EVENT / "meta.json",
    "daily":      STANDOFF_DIR / "db_standoff_daily.parquet",
    "csv":        STANDOFF_DIR / "standoff.csv",
    "stats":      STANDOFF_DIR / "db_standoff_stats.json",
    "field":      STANDOFF_DIR / "db_standoff_field.parquet",
    "sens":       STANDOFF_DIR / "db_standoff_sensitivity.parquet",
}


def market(key: str) -> Market:
    try:
        return MARKETS[key]
    except KeyError:
        raise SystemExit(f"unknown market {key!r} — choose from {sorted(MARKETS)}")