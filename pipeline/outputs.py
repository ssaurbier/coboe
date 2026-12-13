"""Output building — turn a built state into the committed app-facing files.

The stats block is the legacy prep_dashboard_data.py one, parametrized by
market; kxvix.csv/db_* schemas are byte-compatible with the legacy D28VIX
outputs (same columns, same index conventions) so the app reads either.
"""
from __future__ import annotations

import json
import typing as t

import numpy as np
import pandas as pd

from . import index as ix
from .config import TZ, Market

CANON_TRADE_COLS = ["market_ticker", "candidate", "probability", "count",
                    "notional_usd", "trade_id"]


def rename_map(m: Market) -> dict[str, str]:
    """Generic series columns → the market's index-prefixed columns."""
    return {"E": f"{m.index_name}_E", "V": f"{m.index_name}_V",
            "RV30": f"{m.index_name}_RV30", "RV7": f"{m.index_name}_RV7"}


def standardize_trades(df: pd.DataFrame) -> pd.DataFrame:
    """→ canonical trades frame: tz-aware UTC `created_time` DatetimeIndex,
    columns CANON_TRADE_COLS, deduped on trade_id, time-sorted."""
    df = df.copy()
    ct = df["created_time"]
    if pd.api.types.is_datetime64_any_dtype(ct):
        df["created_time"] = (ct.dt.tz_convert("UTC") if ct.dt.tz is not None
                               else ct.dt.tz_localize("UTC"))
    else:
        df["created_time"] = pd.to_datetime(ct, utc=True, format="ISO8601")
    df = df.drop_duplicates(subset="trade_id")
    df = df.set_index("created_time").sort_index()
    keep = [c for c in CANON_TRADE_COLS if c in df.columns]
    return df[keep]


def load_legacy_trades(m: Market) -> pd.DataFrame:
    """The notebook's combined raw dump for D28VIX — same rows the parity
    reference (kxvix.csv) was built from."""
    path = m.data_dir / f"{m.event_ticker}_all_trades.csv"
    raw = pd.read_csv(path, usecols=CANON_TRADE_COLS + ["created_time"])
    return standardize_trades(raw)


# ── stats (legacy prep block, parametrized) ──────────────────────────────────

def build_stats(series: pd.DataFrame,          # generic-column daily series
                hourly_ev: pd.DataFrame,       # generic-column hourly E/V
                last_tick: pd.Timestamp,       # NY-tz last tick
                n_trades_total: int,
                n_candidates: int,
                index_name: str) -> dict:
    """Headline quote-strip stats + records + events — the legacy prep
    script's stats block, verbatim math, index name parametrized."""
    E, Eh = series["E"], hourly_ev["E"]
    last_date = E.index[-1]
    prev_date = E.index[-2]
    # OHLC for the last session, from the hourly series on that NY date
    day_mask = Eh.index.tz_convert(TZ).normalize() == last_date.tz_localize(TZ)
    day_series = Eh[day_mask]
    if day_series.empty:                        # fall back to the daily value
        day_series = pd.Series([E.iloc[-1]], index=[last_date])

    year_ago = last_date - pd.DateOffset(years=1)
    w52 = E[E.index > year_ago]

    dE = E.diff()
    biggest = dE.abs().idxmax()

    return {
        "last_date": str(last_date.date()),
        "prev_date": str(prev_date.date()),
        "last_value": round(float(E.iloc[-1]), 2),
        "prev_value": round(float(E.iloc[-1] - dE.iloc[-1]), 2),
        "change": round(float(dE.iloc[-1]), 2),
        "change_pct": round(float(dE.iloc[-1] / (E.iloc[-1] - dE.iloc[-1]) * 100), 2),
        "open": round(float(day_series.iloc[0]), 2),
        "high": round(float(day_series.max()), 2),
        "low": round(float(day_series.min()), 2),
        "w52_high": round(float(w52.max()), 2),
        "w52_low": round(float(w52.min()), 2),
        "w52_high_date": str(w52.idxmax().date()),
        "w52_low_date": str(w52.idxmin().date()),
        "all_high": round(float(E.max()), 2),
        "all_low": round(float(E.min()), 2),
        "all_high_date": str(E.idxmax().date()),
        "all_low_date": str(E.idxmin().date()),
        "last_tick": str(last_tick),
        "n_trades_total": int(n_trades_total),
        "n_candidates": int(n_candidates),
        "biggest_move_date": str(biggest.date()),
        "biggest_move": round(float(dE.loc[biggest]), 2),
        # critical-period window: ±10 days around the largest |Δ*-E| day
        "crit_start": str((biggest - pd.Timedelta(days=10)).date()),
        "crit_end": str((biggest + pd.Timedelta(days=10)).date()),
        # current sub-index readings for the readout strip
        f"{index_name}_V": round(float(series["V"].iloc[-1]), 2),
        f"{index_name}_RV30": round(float(series["RV30"].iloc[-1]), 2),
        f"{index_name}_RV7": round(float(series["RV7"].iloc[-1]), 2),
        "entropy_bits": round(float(series["entropy_bits"].iloc[-1]), 2),
        "n_priced": int(series["n_priced"].iloc[-1]),
    }


# ── writing ──────────────────────────────────────────────────────────────────

def write_outputs(m: Market, built: dict[str, t.Any]) -> None:
    """Write the full per-market state: caches + app-facing db files.

    `built` keys (generic-column frames):
      series          — full daily index series
      panel_daily, dollars_daily — full-history panels
      hourly_ev       — hourly E/V (already trimmed to the tail)
      vol_daily       — full daily volume
      vol_hourly      — hourly volume (trimmed)
      stats           — build_stats dict
      tick_cache      — raw trades frame (optional)  [update/bootstrap]
      panel_hourly_tail — hourly price panel tail (optional)
      meta            — cache metadata dict (optional)
    """
    p = m.paths
    m.data_dir.mkdir(parents=True, exist_ok=True)

    series = built["series"].rename(columns=rename_map(m))
    series.index.name = "date"
    series.to_csv(p["kxvix"])
    series.to_parquet(p["db_daily"])

    built["panel_daily"].to_parquet(p["panel_daily"])
    built["dollars_daily"].to_parquet(p["dollars_daily"])

    hourly = built["hourly_ev"].rename(
        columns={"E": f"{m.index_name}_E", "V": f"{m.index_name}_V"})
    hourly.to_parquet(p["db_hourly"])

    built["vol_daily"].to_parquet(p["db_vol_daily"])
    built["vol_hourly"].to_parquet(p["db_vol_hourly"])

    if built.get("panel_hourly_tail") is not None:
        built["panel_hourly_tail"].to_parquet(p["panel_hourly_tail"])
    if built.get("tick_cache") is not None:
        built["tick_cache"].to_parquet(p["tick_cache"])
    if built.get("meta") is not None:
        p["meta"].write_text(json.dumps(built["meta"], indent=2) + "\n")

    p["stats"].write_text(json.dumps(built["stats"], indent=2) + "\n")
    print(f"wrote outputs → {m.data_dir}  "
          f"({len(series)} days · last {series.index[-1].date()})")