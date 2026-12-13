"""Committed per-market cache — the pipeline's durable state (D8).

What lives in git (per market data dir) and how it's loaded back:
  db_kxvix_daily.parquet   full daily series     (index-name columns)
  panel_daily.parquet      full date × candidate last-price panel
  dollars_daily.parquet    full date × candidate $ volume
  db_kxvix_hourly.parquet   trailing 30d hourly E/V
  db_vol_daily.parquet     full daily volume
  db_vol_hourly.parquet    trailing 30d hourly volume
  tick_cache.parquet       raw trades, trailing 14 days
  cache_meta.json           cumulative counters + seen sets
"""
from __future__ import annotations

import json
import typing as t

import pandas as pd

from .config import HOURLY_TAIL_DAYS, TICK_CACHE_DAYS, TZ, Market
from .outputs import CANON_TRADE_COLS


class State:
    """Loaded cache frames, all in the pipeline's generic-column form."""

    series: pd.DataFrame          # daily series, generic columns
    panel_daily: pd.DataFrame
    dollars_daily: pd.DataFrame
    db_hourly: pd.DataFrame        # hourly E/V, generic columns
    vol_daily: pd.DataFrame
    vol_hourly: pd.DataFrame
    tick_cache: pd.DataFrame       # canonical trades frame (or None)
    meta: dict


def _empty_ticks() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in CANON_TRADE_COLS})
    df["trade_id"] = df["trade_id"].astype("str")
    return df.set_index(pd.DatetimeIndex([], name="created_time", tz="UTC"))


def load_state(m: Market, required: bool = True) -> State | None:
    """Read the whole per-market cache; None if never bootstrapped."""
    p = m.paths
    if not p["panel_daily"].exists():
        if required:
            raise SystemExit(f"no cache for {m.key} — run "
                             f"python -m pipeline.bootstrap --market {m.key} first")
        return None

    st = State()
    inv = {f"{m.index_name}_E": "E", f"{m.index_name}_V": "V",
           f"{m.index_name}_RV30": "RV30", f"{m.index_name}_RV7": "RV7"}
    st.series = pd.read_parquet(p["db_daily"]).rename(columns=inv)
    st.series.index.name = "date"
    st.panel_daily = pd.read_parquet(p["panel_daily"])
    st.dollars_daily = pd.read_parquet(p["dollars_daily"])
    st.db_hourly = pd.read_parquet(p["db_hourly"]).rename(columns=inv)
    st.vol_daily = pd.read_parquet(p["db_vol_daily"])
    st.vol_hourly = pd.read_parquet(p["db_vol_hourly"])
    # the rebuild logic works in naive New-York wall times; the hourly/volume
    # db files (legacy convention) store tz-aware NY — strip on load,
    # re-localize before writing (outputs.write does it)
    for frame in (st.db_hourly, st.vol_daily, st.vol_hourly):
        if frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)
    st.tick_cache = (pd.read_parquet(p["tick_cache"])
                     if p["tick_cache"].exists() else _empty_ticks())
    st.meta = (json.loads(p["meta"].read_text())
               if p["meta"].exists() else {})
    if "n_trades_total" not in st.meta:
        # cache_meta.json is committed (D6), so this is a pre-meta cache or the
        # file was dropped. Reconstruct from the other committed files rather
        # than restarting the counters: a restart publishes the window's trade
        # count as the event's whole history and makes every ticker look newly
        # listed (full-history re-pull). Tickers can't be recovered here (no
        # ticker → candidate map) — update() falls back to the panels.
        st.meta.setdefault("n_trades_total", _published_total(m))
        st.meta.setdefault("candidates_seen", list(st.panel_daily.columns))
        st.meta.setdefault("traded_tickers", [])
    return st


def _published_total(m: Market) -> int:
    """Cumulative trade count last published to db_stats.json, else 0."""
    try:
        return int(json.loads(m.paths["stats"].read_text())["n_trades_total"])
    except (OSError, ValueError, TypeError, KeyError):
        return 0


# ── update-window helpers (spec 3 §3) ────────────────────────────────────────

def window_start_date(last_date: pd.Timestamp,
                      first_date: pd.Timestamp | None = None,
                      days: int = TICK_CACHE_DAYS) -> pd.Timestamp:
    """First NY day of the rebuild window — the trailing cache window, but
    never before the market's own history begins."""
    start = (last_date - pd.Timedelta(days=days)).normalize()
    if first_date is not None and start < first_date:
        start = first_date
    return start


def ny_midnight_utc(ny_date: pd.Timestamp) -> pd.Timestamp:
    """NY calendar date → the UTC instant its NY day begins at."""
    return pd.Timestamp(ny_date).tz_localize(TZ).tz_convert("UTC")


def hourly_cutoff(ts_index: pd.DatetimeIndex,
                  days: int = HOURLY_TAIL_DAYS) -> pd.Timestamp:
    """Trim instant for trailing-hour db files."""
    return ts_index[-1] - pd.Timedelta(days=days)