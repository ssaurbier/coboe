"""Committed per-market cache — the pipeline's durable state.

What lives in git (per market data dir) and how it's loaded back:
  db_kxvix_daily.parquet   full completed-day series   (naive NY date index)
  panel_daily.parquet      full date × candidate denoised price panel
  dollars_daily.parquet    full date × candidate symmetric risk $ volume
  db_kxvix_hourly.parquet  trailing 30d hourly E/V     (UTC tz-aware index)
  panel_hourly_tail.parquet trailing 30d hourly panel  (UTC tz-aware index)
  db_vol_daily.parquet     full completed-day volume   (naive NY date index)
  db_vol_hourly.parquet    trailing 30d hourly volume  (UTC tz-aware index)
  tick_cache.parquet       raw trades, trailing 14d    (UTC tz-aware index)
  cache_meta.json          cumulative counters + seen sets
"""
from __future__ import annotations

import json

import pandas as pd

from .config import HOURLY_TAIL_DAYS, TICK_CACHE_DAYS, TZ, Market
from .outputs import CANON_TRADE_COLS


class State:
    """Loaded cache frames, all in the pipeline's generic-column form."""

    series: pd.DataFrame          # completed daily series, generic columns
    panel_daily: pd.DataFrame
    dollars_daily: pd.DataFrame
    db_hourly: pd.DataFrame       # hourly E/V/entropy_bits, UTC index
    panel_hourly_tail: pd.DataFrame  # hourly price panel, UTC index
    vol_daily: pd.DataFrame       # daily volume, naive NY date index
    vol_hourly: pd.DataFrame      # hourly volume, UTC index
    tick_cache: pd.DataFrame      # canonical trades frame, UTC index
    meta: dict


def _empty_ticks() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in CANON_TRADE_COLS})
    df["trade_id"] = df["trade_id"].astype("string")
    df["market_ticker"] = df["market_ticker"].astype("string")
    df["candidate"] = df["candidate"].astype("string")
    df["taker_side"] = df["taker_side"].astype("string")
    return df.set_index(pd.DatetimeIndex([], name="created_time", tz="UTC"))


def _ensure_utc_index(df: pd.DataFrame, name: str = "ts") -> pd.DataFrame:
    """Ensure a tz-aware UTC DatetimeIndex without ever stripping & re-localizing
    through a DST-ambiguous local timezone."""
    if df.empty and len(df.index) == 0:
        df.index = pd.DatetimeIndex([], name=name, tz="UTC")
        return df
    if df.index.tz is None:
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = name
    return df


def _ensure_naive_ny_date_index(df: pd.DataFrame, name: str = "date") -> pd.DataFrame:
    """Ensure a naive NY calendar date DatetimeIndex (matching daily series)."""
    if df.empty and len(df.index) == 0:
        df.index = pd.DatetimeIndex([], name=name)
        return df
    if df.index.tz is not None:
        df.index = df.index.tz_convert(TZ).normalize().tz_localize(None)
    else:
        df.index = pd.to_datetime(df.index).normalize()
    df.index.name = name
    return df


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
           f"{m.index_name}_RV30": "RV30", f"{m.index_name}_RV7": "RV7",
           f"{m.index_name}_T30": "T30", f"{m.index_name}_T7": "T7"}
    st.series = _ensure_naive_ny_date_index(
        pd.read_parquet(p["db_daily"]).rename(columns=inv))
    st.panel_daily = _ensure_naive_ny_date_index(pd.read_parquet(p["panel_daily"]))
    st.dollars_daily = _ensure_naive_ny_date_index(
        pd.read_parquet(p["dollars_daily"])).fillna(0.0)
    st.vol_daily = _ensure_naive_ny_date_index(pd.read_parquet(p["db_vol_daily"]))

    # Keep all hourly frames strictly in UTC to avoid November DST ambiguity
    st.db_hourly = _ensure_utc_index(
        pd.read_parquet(p["db_hourly"]).rename(columns=inv))
    st.vol_hourly = _ensure_utc_index(pd.read_parquet(p["db_vol_hourly"]))
    if p["panel_hourly_tail"].exists():
        st.panel_hourly_tail = _ensure_utc_index(
            pd.read_parquet(p["panel_hourly_tail"]))
    else:
        st.panel_hourly_tail = pd.DataFrame(
            index=pd.DatetimeIndex([], name="ts", tz="UTC"))

    if p["tick_cache"].exists():
        tc = pd.read_parquet(p["tick_cache"])
        tc = _ensure_utc_index(tc, name="created_time")
        if "taker_side" not in tc.columns:
            tc["taker_side"] = pd.Series(pd.NA, index=tc.index, dtype="string")
        st.tick_cache = tc
    else:
        st.tick_cache = _empty_ticks()

    st.meta = (json.loads(p["meta"].read_text())
               if p["meta"].exists() else {})
    if "n_trades_total" not in st.meta:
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


# ── update-window helpers ────────────────────────────────────────────────────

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
    """Trim instant for trailing-hour db files (same tz as ts_index, UTC)."""
    return ts_index[-1] - pd.Timedelta(days=days)
