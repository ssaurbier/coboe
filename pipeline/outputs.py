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
                    "notional_usd", "taker_side", "trade_id"]


def rename_map(m: Market) -> dict[str, str]:
    """Generic series columns → the market's index-prefixed columns."""
    return {"E": f"{m.index_name}_E", "V": f"{m.index_name}_V",
            "RV30": f"{m.index_name}_RV30", "RV7": f"{m.index_name}_RV7",
            "T30": f"{m.index_name}_T30", "T7": f"{m.index_name}_T7"}


def standardize_trades(df: pd.DataFrame) -> pd.DataFrame:
    """→ canonical trades frame: tz-aware UTC `created_time` DatetimeIndex,
    columns CANON_TRADE_COLS, deduped on trade_id, time-sorted. Recomputes
    symmetric minority-side risk capital notional_usd = min(p, 1-p) * count."""
    df = df.copy()
    if "created_time" in df.columns:
        ct = df["created_time"]
        if pd.api.types.is_datetime64_any_dtype(ct):
            df["created_time"] = (ct.dt.tz_convert("UTC") if ct.dt.tz is not None
                                   else ct.dt.tz_localize("UTC"))
        else:
            df["created_time"] = pd.to_datetime(ct, utc=True, format="ISO8601")
        df = df.set_index("created_time")
    else:
        idx = df.index
        if idx.tz is None:
            df.index = pd.to_datetime(idx, utc=True)
        else:
            df.index = idx.tz_convert("UTC")
        df.index.name = "created_time"

    df = df.drop_duplicates(subset="trade_id")
    df["probability"] = pd.to_numeric(df["probability"], errors="coerce")
    df["count"] = pd.to_numeric(df["count"], errors="coerce")
    df["notional_usd"] = np.minimum(df["probability"], 1.0 - df["probability"]) * df["count"]
    if "taker_side" in df.columns:
        df["taker_side"] = df["taker_side"].astype("string").str.lower()
    else:
        df["taker_side"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df = df.sort_index()
    keep = [c for c in CANON_TRADE_COLS if c in df.columns]
    return df[keep]


def load_legacy_trades(m: Market) -> pd.DataFrame:
    """Load the notebook's combined raw dump for D28VIX (including taker_side
    so microstructure-denoised closing midpoints work over full history)."""
    path = m.data_dir / f"{m.event_ticker}_all_trades.csv"
    header = pd.read_csv(path, nrows=0).columns
    want = [c for c in CANON_TRADE_COLS + ["created_time"] if c in header]
    raw = pd.read_csv(path, usecols=want)
    return standardize_trades(raw)


# ── stats (completed daily series + live intraday quote strip) ───────────────

def build_stats(series: pd.DataFrame,          # generic-column completed daily series
                hourly_ev: pd.DataFrame,       # generic-column UTC hourly E/V/entropy_bits
                last_tick: pd.Timestamp,       # NY-tz last tick
                n_trades_total: int,
                n_candidates: int,
                index_name: str,
                resolution_date: str | None = None) -> dict:
    """Headline quote-strip stats + records + events.

    `series` covers completed 24h NY calendar days; `hourly_ev` (UTC-indexed)
    extends into today's live intraday hours. When intraday hours exist past
    `last_completed`, the quote strip displays the live intraday reading
    against the prior completed daily close (with true midnight open = prev
    close); otherwise it displays the latest completed daily close vs. the
    day before."""
    E, Eh = series["E"], hourly_ev["E"]
    last_completed = E.index[-1]
    eh_ny_dates = Eh.index.tz_convert(TZ).normalize().tz_localize(None)
    live_mask = eh_ny_dates > last_completed

    if live_mask.any():
        live_date = eh_ny_dates[live_mask].max()
        day_series = Eh.loc[eh_ny_dates == live_date]
        prev_date = last_completed
        prev_val = float(E.iloc[-1])
        last_val = float(day_series.iloc[-1])
        open_val = prev_val                    # true 00:00 ET midnight carry-in open
        high_val = max(open_val, float(day_series.max()))
        low_val = min(open_val, float(day_series.min()))
        live_v = float(hourly_ev["V"].iloc[-1])
        live_bits = float(hourly_ev["entropy_bits"].iloc[-1])
        live_eff_field = float(np.exp(live_bits * np.log(2.0)))
        live_eff_cont = (float(1.0 / (1.0 - live_v / 100.0))
                         if live_v < 100.0 else float("inf"))
        live_n_priced = int(hourly_ev["n_priced"].iloc[-1]) if "n_priced" in hourly_ev.columns else int(series["n_priced"].iloc[-1])
        has_live_intraday = True
    else:
        live_date = last_completed
        prev_date = E.index[-2] if len(E) >= 2 else last_completed
        prev_val = float(E.iloc[-2]) if len(E) >= 2 else float(E.iloc[-1])
        last_val = float(E.iloc[-1])
        day_series = Eh.loc[eh_ny_dates == last_completed]
        open_val = prev_val
        if not day_series.empty:
            high_val = max(open_val, float(day_series.max()), last_val)
            low_val = min(open_val, float(day_series.min()), last_val)
        else:
            high_val = max(open_val, last_val)
            low_val = min(open_val, last_val)
        live_v = float(series["V"].iloc[-1])
        live_bits = float(series["entropy_bits"].iloc[-1])
        live_eff_field = float(series["eff_field"].iloc[-1])
        live_eff_cont = float(series["eff_contenders"].iloc[-1])
        live_n_priced = int(series["n_priced"].iloc[-1])
        has_live_intraday = False

    chg = last_val - prev_val
    chg_pct = (chg / prev_val * 100.0) if prev_val > 0 else 0.0

    year_ago = last_completed - pd.DateOffset(years=1)
    w52 = E[E.index > year_ago]

    dE = E.diff()
    biggest = dE.abs().idxmax()

    days_left = (max(int((pd.Timestamp(resolution_date).normalize() - last_completed).days), 1)
                 if resolution_date else None)
    t30_val = float(series["T30"].iloc[-1]) if "T30" in series.columns and pd.notna(series["T30"].iloc[-1]) else None
    t7_val = float(series["T7"].iloc[-1]) if "T7" in series.columns and pd.notna(series["T7"].iloc[-1]) else None
    imp_bd = (float(series["implied_bits_day"].iloc[-1])
              if "implied_bits_day" in series.columns and pd.notna(series["implied_bits_day"].iloc[-1])
              else None)
    real_bd = (float(series["realized_bits_day_30"].iloc[-1])
               if "realized_bits_day_30" in series.columns and pd.notna(series["realized_bits_day_30"].iloc[-1])
               else None)

    return {
        "last_date": str(last_completed.date()),
        "live_date": str(live_date.date()),
        "has_live_intraday": has_live_intraday,
        "prev_date": str(prev_date.date()),
        "last_value": round(last_val, 2),
        "prev_value": round(prev_val, 2),
        "change": round(chg, 2),
        "change_pct": round(chg_pct, 2),
        "open": round(open_val, 2),
        "high": round(high_val, 2),
        "low": round(low_val, 2),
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
        f"{index_name}_V": round(live_v, 2),
        f"{index_name}_RV30": round(float(series["RV30"].iloc[-1]), 2),
        f"{index_name}_RV7": round(float(series["RV7"].iloc[-1]), 2),
        f"{index_name}_T30": round(t30_val, 2) if t30_val is not None else None,
        f"{index_name}_T7": round(t7_val, 2) if t7_val is not None else None,
        "implied_bits_day": round(imp_bd, 5) if imp_bd is not None else None,
        "realized_bits_day_30": round(real_bd, 5) if real_bd is not None else None,
        "days_to_resolution": days_left,
        "entropy_bits": round(live_bits, 2),
        "eff_field": round(live_eff_field, 2),
        "eff_contenders": round(live_eff_cont, 2),
        "n_priced": live_n_priced,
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