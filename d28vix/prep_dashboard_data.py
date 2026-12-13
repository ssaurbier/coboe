"""Precompute everything the CoBOE D28VIX dashboard app needs.

Reads the model outputs saved by 2028presidential.ipynb:
  data/KXPRESNOMD-28/KXPRESNOMD-28_all_trades.csv   (3M ticks)
  data/KXPRESNOMD-28/kxvix.csv                      (daily index series)

Builds data/KXPRESNOMD-28/db_*.parquet with:
  daily   — the notebook's authoritative daily D28VIX series (renamed from KXVIX)
  hourly  — intraday (hourly) D28VIX-E and D28VIX-V, same formulas, finer sampling
  vol_*   — per-day / per-hour trade counts / contracts / dollars
  stats   — headline quote-strip stats + records + events

The index family is named D28VIX (Democratic 2028 VIX): the notebook's
KXVIX_* columns are renamed here so the politics-facing naming is consistent.

Run (from the repo root):  .venv/bin/python d28vix/prep_dashboard_data.py

LEGACY — superseded by pipeline/ (bootstrap + update produce the same
db_*.parquet / db_stats.json artifacts, parity-tested; D15). Kept because it
is the exact bridge between the notebook's outputs and the dashboard's
inputs — the pipeline ports its math verbatim.
"""
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "KXPRESNOMD-28"
TZ = "America/New_York"

# notebook name → CoBOE political-data name
RENAME = {
    "KXVIX_E": "D28VIX_E",
    "KXVIX_V": "D28VIX_V",
    "KXVIX_RV30": "D28VIX_RV30",
    "KXVIX_RV7": "D28VIX_RV7",
}


def normalized_field(panel: pd.DataFrame) -> pd.DataFrame:
    P0 = panel.fillna(0.0)                    # 0 = not yet listed
    return P0.div(P0.sum(axis=1), axis=0)     # normalized field p̂ᵢ (Σ = 1)


def entropy_index(panel: pd.DataFrame) -> pd.Series:
    """D28VIX-E from a last-price panel — same formula as notebook cell 22."""
    Pn = normalized_field(panel)
    N = panel.notna().sum(axis=1)
    pos = Pn.where(Pn > 0)
    H = -(pos * np.log(pos)).sum(axis=1)
    return (100 * H / np.log(N.where(N > 1))).clip(0, 100)


def gini_simpson_index(panel: pd.DataFrame) -> pd.Series:
    """D28VIX-V from a last-price panel — 100·(1 − Σ p̂ᵢ²)."""
    Pn = normalized_field(panel)
    return (100 * (1 - (Pn ** 2).sum(axis=1))).clip(0, 100)


def main() -> None:
    trades = pd.read_csv(
        DATA_DIR / "KXPRESNOMD-28_all_trades.csv",
        usecols=["created_time", "candidate", "probability", "count", "notional_usd"],
    )
    trades["created_time"] = pd.to_datetime(trades["created_time"], utc=True,
                                            format="ISO8601")
    trades = trades.set_index("created_time")

    # ── daily index series: notebook's own output, renamed to D28VIX ──────
    kxvix_daily = (pd.read_csv(DATA_DIR / "kxvix.csv", parse_dates=["date"])
                   .set_index("date").rename(columns=RENAME))

    # ── intraday (hourly) D28VIX-E & -V via the same cross-section math ───
    px = trades[["candidate", "probability"]]
    panel_h = px.groupby("candidate")["probability"].resample("1h").last().unstack("candidate")
    panel_h = panel_h.ffill()          # silent market stands at its last price
    panel_h.index = panel_h.index.tz_convert(TZ)
    kxvix_hourly = pd.DataFrame({
        "D28VIX_E": entropy_index(panel_h),
        "D28VIX_V": gini_simpson_index(panel_h),
    })

    # ── volume aggregates (all candidates pooled) ──────────────────────────
    v = trades
    vol_hourly = pd.DataFrame({
        "trades":   v.groupby(pd.Grouper(freq="1h")).size(),
        "contracts": v.groupby(pd.Grouper(freq="1h"))["count"].sum(),
        "dollars":  v.groupby(pd.Grouper(freq="1h"))["notional_usd"].sum(),
    })
    vol_hourly.index = vol_hourly.index.tz_convert(TZ)

    vol_daily = pd.DataFrame({
        "trades":    v.groupby(v.index.tz_convert(TZ).normalize()).size(),
        "contracts": v.groupby(v.index.tz_convert(TZ).normalize())["count"].sum(),
        "dollars":   v.groupby(v.index.tz_convert(TZ).normalize())["notional_usd"].sum(),
    })
    vol_daily.index.name = "date"
    vol_hourly.index.name = "ts"

    # ── quote-strip / records / events ────────────────────────────────────
    E = kxvix_daily["D28VIX_E"]
    Eh = kxvix_hourly["D28VIX_E"]

    last_date = E.index[-1]
    prev_date = E.index[-2]
    # OHLC for the last session, from the hourly series on that NY date
    day_mask = Eh.index.tz_convert(TZ).normalize() == last_date.tz_localize(TZ)
    day_series = Eh[day_mask]
    if day_series.empty:                      # fall back to the daily value
        day_series = pd.Series([E.iloc[-1]], index=[last_date])

    year_ago = last_date - pd.DateOffset(years=1)
    w52 = E[E.index > year_ago]

    dE = E.diff()
    biggest = dE.abs().idxmax()

    stats = {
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
        "last_tick": str(trades.index.max().tz_convert(TZ)),
        "n_trades_total": int(len(trades)),
        "n_candidates": int(trades["candidate"].nunique()),
        "biggest_move_date": str(biggest.date()),
        "biggest_move": round(float(dE.loc[biggest]), 2),
        # critical-period window: ±10 days around the largest |ΔKXVIX-E| day
        "crit_start": str((biggest - pd.Timedelta(days=10)).date()),
        "crit_end": str((biggest + pd.Timedelta(days=10)).date()),
        # current sub-index readings for the readout strip
        "D28VIX_V": round(float(kxvix_daily["D28VIX_V"].iloc[-1]), 2),
        "D28VIX_RV30": round(float(kxvix_daily["D28VIX_RV30"].iloc[-1]), 2),
        "D28VIX_RV7": round(float(kxvix_daily["D28VIX_RV7"].iloc[-1]), 2),
        "entropy_bits": round(float(kxvix_daily["entropy_bits"].iloc[-1]), 2),
        "n_priced": int(kxvix_daily["n_priced"].iloc[-1]),
    }

    # write one small parquet per frame — fast load in the app
    kxvix_daily.to_parquet(DATA_DIR / "db_kxvix_daily.parquet")
    kxvix_hourly.to_parquet(DATA_DIR / "db_kxvix_hourly.parquet")
    vol_daily.to_parquet(DATA_DIR / "db_vol_daily.parquet")
    vol_hourly.to_parquet(DATA_DIR / "db_vol_hourly.parquet")
    (DATA_DIR / "db_stats.json").write_text(pd.Series(stats).to_json(indent=2))

    print(f"stats: {stats}")
    print(f"hourly points: {len(kxvix_hourly)}   daily points: {len(kxvix_daily)}")
    # sanity: hourly close on the last day should match the notebook's daily value
    _day = Eh[day_mask]
    if not _day.empty:
        print(f"sanity: last hourly = {_day.iloc[-1]:.2f}  vs daily close = {E.iloc[-1]:.2f}")
    print("wrote db_*.parquet to", DATA_DIR)


if __name__ == "__main__":
    main()
