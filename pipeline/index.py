"""Index math — the KXVIX model, market-agnostic (PRD §4).

Formulas are verbatim from 2028presidential.ipynb cells 20/22/24/29 plus the
hourly variants from the legacy prep_dashboard_data.py; the D28VIX parity
gate in bootstrap (spec 2 §7) proves the port is the same model, not a
lookalike. Everything operates on "panels": date (or hour) × candidate
matrices of last-traded prices.

Canonical trades frame (kalshi.normalize_trades and the legacy CSV, via
outputs.standardize_trades): `created_time` is the tz-aware UTC
DatetimeIndex; columns are market_ticker, candidate, probability
(= yes_price, 0–1), count, notional_usd, trade_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TZ

TRIM = 0.005          # log-odds price clip (cell 24)


# ── normalized field + level indices (cells 20/22) ────────────────────────────

def normalized_field(panel: pd.DataFrame) -> pd.DataFrame:
    """p̂ᵢ = pᵢ/Σⱼpⱼ per day (NaN → 0 = not yet listed; a silent market still
    *stands* at its last price)."""
    P0 = panel.fillna(0.0)
    return P0.div(P0.sum(axis=1), axis=0)


def entropy_parts(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(H_nats, H_bits, N_active) of the normalized field — cell 22."""
    Pn = normalized_field(panel)
    N_active = panel.notna().sum(axis=1)
    pos = Pn.where(Pn > 0)
    H_nats = -(pos * np.log(pos)).sum(axis=1)
    return H_nats, H_nats / np.log(2), N_active


def entropy_index(panel: pd.DataFrame) -> pd.Series:
    """*-E: 100·H(p̂)/ln N — normalized Shannon entropy, 0–100."""
    H_nats, _, N_active = entropy_parts(panel)
    return (100 * H_nats / np.log(N_active.where(N_active > 1))).clip(0, 100)


def gini_simpson_index(panel: pd.DataFrame) -> pd.Series:
    """*-V: 100·(1 − Σ p̂ᵢ²) — variance still priced in, 0–100."""
    Pn = normalized_field(panel)
    return (100 * (1 - (Pn ** 2).sum(axis=1))).clip(0, 100)


# ── realized volatility (cell 24) ────────────────────────────────────────────

def rv_series(panel: pd.DataFrame, dollars: pd.DataFrame
              ) -> tuple[pd.Series, pd.Series]:
    """(*-RV30, *-RV7): dollar-volume-weighted pooled σ of daily Δ log-odds,
    annualized ×√365."""
    _pc = panel.clip(TRIM, 1 - TRIM)
    X = np.log(_pc / (1 - _pc))                  # ln(YES price / NO price)
    R = X.diff()                                # daily Δ log-odds

    sig30 = R.rolling(30, min_periods=10).std() * np.sqrt(365.0)
    sig7 = R.rolling(7, min_periods=4).std() * np.sqrt(365.0)

    def pooled_rv(sig: pd.DataFrame, win: int = 30) -> pd.Series:
        """√(Σ wᵢσᵢ²) with wᵢ = trailing win-day dollar-volume shares.
        NOTE (parity): the notebook pools BOTH RV readings over the default
        30-day dollar-volume weights — only the σ windows differ (30d/7d)."""
        dv = dollars.rolling(win, min_periods=1).sum()
        ok = sig.notna() & (dv > 0)
        w = dv.where(ok)
        w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        out = np.sqrt((w * sig.fillna(0.0) ** 2).sum(axis=1))
        return out.where(ok.any(axis=1))

    return pooled_rv(sig30), pooled_rv(sig7)


# ── daily cross-section → panels (cell 20) ───────────────────────────────────

def daily_long(trades: pd.DataFrame) -> pd.DataFrame:
    """Per (candidate, NY day): closing print + volume. `trades` must be
    time-sorted (standardize_trades does) ⇒ groupby .last() = closing price."""
    t = trades[["candidate", "probability", "count", "notional_usd"]].assign(
        date=trades.index.tz_convert(TZ).normalize().tz_localize(None),
        pxq=trades["probability"] * trades["count"],
    )
    g = t.groupby(["candidate", "date"])
    daily = pd.DataFrame({
        "last_px":   g["probability"].last(),
        "contracts": g["count"].sum(),
        "dollars":   g["notional_usd"].sum(),
        "trades":    g.size(),
    })
    daily["vwap"] = g["pxq"].sum() / daily["contracts"]
    return daily


def _calendar(px_index: pd.DatetimeIndex,
              start: pd.Timestamp | None, end: pd.Timestamp | None
              ) -> pd.DatetimeIndex:
    a = start if start is not None else px_index.min()
    b = end if end is not None else px_index.max()
    return pd.date_range(a, b, freq="D", name="date")


def panels_from_daily(daily: pd.DataFrame,
                      start: pd.Timestamp | None = None,
                      end: pd.Timestamp | None = None,
                      seed_prices: pd.Series | None = None
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide matrices on a continuous daily calendar: `panel` = ffilled last
    prices (NaN before a candidate's first trade), `dollars` = per-day $
    volume (NaN → 0).

    `seed_prices` (candidate → price as of just before `start`) carries
    pre-window prices in, so a window rebuild reproduces full-history ffill
    exactly (spec 3 §3) — the same values a single-pass full-history build
    would produce.
    """
    px = daily["last_px"].unstack("candidate")
    dl = daily["dollars"].unstack("candidate")
    dates = _calendar(px.index, start, end)

    if seed_prices is not None:
        # carry-in row one day before the window: reindex to a continuous
        # calendar that includes it, ffill, then keep only the window rows
        seed_idx = pd.DatetimeIndex([dates[0] - pd.Timedelta(days=1)], name="date")
        seed = pd.DataFrame([seed_prices.to_dict()], index=seed_idx)
        cols = px.columns.union(seed.columns)
        px = pd.concat([seed.reindex(columns=cols).astype(float),
                        px.reindex(columns=cols).astype(float)]).sort_index()
        px = px.reindex(px.index.union(dates)).ffill().loc[dates]
    else:
        px = px.reindex(dates).ffill()

    dollars = dl.reindex(dates).fillna(0.0)
    return px, dollars


def daily_series(panel: pd.DataFrame, dollars: pd.DataFrame) -> pd.DataFrame:
    """The full kxvix daily frame (generic column names; outputs renames to
    the market's index name): E, V, RV30, RV7, entropy_bits, n_priced,
    field_sum_raw."""
    E = entropy_index(panel)
    V = gini_simpson_index(panel)
    RV30, RV7 = rv_series(panel, dollars)
    H_nats, H_bits, N_active = entropy_parts(panel)
    return pd.DataFrame({
        "E": E, "V": V, "RV30": RV30, "RV7": RV7,
        "entropy_bits": H_bits, "n_priced": N_active,
        "field_sum_raw": panel.sum(axis=1),
    })


# ── hourly intraday series (legacy prep_dashboard_data.py) ──────────────────

def hourly_panel(trades: pd.DataFrame,
                 seed_prices: pd.Series | None = None) -> pd.DataFrame:
    """Hour × candidate last-price panel (a silent market stands at its last
    price): 1h resample per candidate → unstack → ffill → NY tz. `seed_prices`
    carries pre-window prices in, prepended one hour before the first bucket
    so ffills are exact."""
    px = trades[["candidate", "probability"]]
    panel_h = px.groupby("candidate")["probability"].resample("1h").last()
    panel_h = panel_h.unstack("candidate")
    panel_h = panel_h.ffill()

    if seed_prices is not None:
        seed_idx = pd.DatetimeIndex([panel_h.index[0] - pd.Timedelta(hours=1)])
        seed = pd.DataFrame([seed_prices.to_dict()], index=seed_idx)
        cols = panel_h.columns.union(seed.columns)
        panel_h = pd.concat([seed.reindex(columns=cols).astype(float),
                             panel_h.reindex(columns=cols).astype(float)])
        panel_h = panel_h.sort_index().ffill().drop(index=seed_idx)

    panel_h.index = panel_h.index.tz_convert(TZ)
    panel_h.index.name = "ts"
    return panel_h


def hourly_e_v(panel_h: pd.DataFrame) -> pd.DataFrame:
    """Hourly *-E and *-V — same cross-section math as the daily series."""
    return pd.DataFrame({"E": entropy_index(panel_h),
                         "V": gini_simpson_index(panel_h)})


# ── pooled volume aggregates (legacy prep) ───────────────────────────────────

def vol_frames(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(vol_daily, vol_hourly): trades / contracts / dollars pooled across all
    candidate contracts, per NY day and per hour."""
    v = trades
    vol_hourly = pd.DataFrame({
        "trades":    v.groupby(pd.Grouper(freq="1h")).size(),
        "contracts": v.groupby(pd.Grouper(freq="1h"))["count"].sum(),
        "dollars":   v.groupby(pd.Grouper(freq="1h"))["notional_usd"].sum(),
    })
    vol_hourly.index = vol_hourly.index.tz_convert(TZ)
    vol_hourly.index.name = "ts"

    ny_day = v.index.tz_convert(TZ).normalize()
    vol_daily = pd.DataFrame({
        "trades":    v.groupby(ny_day).size(),
        "contracts": v.groupby(ny_day)["count"].sum(),
        "dollars":   v.groupby(ny_day)["notional_usd"].sum(),
    })
    vol_daily.index.name = "date"
    return vol_daily, vol_hourly