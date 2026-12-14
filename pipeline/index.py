"""Index math — the CoBOE political volatility model, market-agnostic.

Everything operates on "panels": date (or UTC hour) × candidate matrices of
microstructure-denoised closing probabilities, mapped onto a closed probability
simplex via Power devigging (when Σpᵢ > 1) and explicit residual unlisted mass
(when Σpᵢ < 1):

  *-E     100·(1 − exp(−H(p̂))) = 100·(1 − 1/¹D)    N-invariant Shannon dispersion
  *-V     100·(1 − Σ p̂ᵢ²)      = 100·(1 − 1/²D)    Gini-Simpson / L2 martingale budget
  *-RV30  √(EWMA₃₀(d_FR²)·365)                      30d Fisher-Rao simplex velocity
  *-RV7   √(EWMA₇(d_FR²)·365)                       7d Fisher-Rao simplex velocity

Canonical trades frame (kalshi.normalize_trades and outputs.standardize_trades):
`created_time` is a tz-aware UTC DatetimeIndex; columns are market_ticker,
candidate, probability (= yes_price, 0–1), count, notional_usd (symmetric
minority-side risk capital: min(p, 1-p)·count), taker_side, trade_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TZ

OTHER_COL = "__other__"
CLOSE_WINDOW_HOURS = 1          # closing window for bid-ask midpoint / VWAP


# ── closed-simplex normalization (Power devigging + explicit unlisted mass) ──

def _power_devig_row(p_pos: np.ndarray, tol: float = 1e-12,
                     max_iter: int = 60) -> tuple[np.ndarray, float]:
    """Solve Σ pᵢ^γ = 1 for γ > 1 when Σ pᵢ > 1 via safeguarded Newton-Raphson.
    Returns (p_pos**γ, γ)."""
    # Edge case: exact settlement (one or more candidates priced at ≥ 1.0)
    if np.any(p_pos >= 1.0):
        out = np.zeros_like(p_pos)
        hi_mask = p_pos >= 1.0
        out[hi_mask] = 1.0 / float(hi_mask.sum())
        return out, float("inf")

    ln_p = np.log(p_pos)
    lo = 1.0
    hi = 2.0
    while float(np.sum(np.exp(hi * ln_p))) > 1.0 and hi < 1e6:
        lo = hi
        hi *= 2.0

    g = 0.5 * (lo + hi)
    for _ in range(max_iter):
        w = np.exp(g * ln_p)
        f_val = float(np.sum(w)) - 1.0
        if abs(f_val) <= tol:
            break
        if f_val > 0.0:
            lo = g
        else:
            hi = g
        df_val = float(np.sum(w * ln_p))
        if df_val < 0.0:
            g_new = g - f_val / df_val
        else:
            g_new = 0.5 * (lo + hi)
        if not (lo < g_new < hi):
            g_new = 0.5 * (lo + hi)
        g = g_new
        if hi - lo <= tol * max(1.0, g):
            break

    w = np.exp(g * ln_p)
    w = w / float(np.sum(w))          # enforce exact 1.0 sum to machine precision
    return w, g


def normalized_field_with_meta(panel: pd.DataFrame
                               ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Map raw candidate probabilities onto a closed probability simplex:
      - Inactive / settled-NO entries (NaN or ≤ 0) → 0.
      - Overround (S = Σ pᵢ > 1): Power devigging p̂ᵢ = pᵢ^γ with Σ p̂ᵢ = 1,
        preferentially trimming longshot-concentrated overround; __other__ = 0.
      - Underround (0 < S < 1): keep listed probabilities intact (p̂ᵢ = pᵢ) and
        carry explicit unlisted residual mass __other__ = 1 − S.

    Returns (Pn_closed, devig_gamma, other_mass).
    """
    vals = panel.to_numpy(dtype=float, copy=False)
    P = np.where(np.isfinite(vals) & (vals > 0.0), np.minimum(vals, 1.0), 0.0)
    n_rows, n_cols = P.shape

    Pn = np.full((n_rows, n_cols + 1), np.nan, dtype=float)
    gammas = np.full(n_rows, np.nan, dtype=float)
    other = np.full(n_rows, np.nan, dtype=float)

    row_sums = P.sum(axis=1)
    for i in range(n_rows):
        s = float(row_sums[i])
        if s <= 0.0:
            continue
        row = P[i]
        if s > 1.0 + 1e-12:
            pos = row > 0.0
            devigged, g = _power_devig_row(row[pos])
            out = np.zeros(n_cols + 1, dtype=float)
            out[:n_cols][pos] = devigged
            Pn[i] = out
            gammas[i] = g
            other[i] = 0.0
        elif s < 1.0 - 1e-12:
            out = np.zeros(n_cols + 1, dtype=float)
            out[:n_cols] = row
            out[n_cols] = 1.0 - s
            Pn[i] = out
            gammas[i] = 1.0
            other[i] = 1.0 - s
        else:
            out = np.zeros(n_cols + 1, dtype=float)
            out[:n_cols] = row / s
            Pn[i] = out
            gammas[i] = 1.0
            other[i] = 0.0

    cols = list(panel.columns) + [OTHER_COL]
    Pn_df = pd.DataFrame(Pn, index=panel.index, columns=cols)
    gamma_s = pd.Series(gammas, index=panel.index, name="devig_gamma")
    other_s = pd.Series(other, index=panel.index, name="other_mass")
    return Pn_df, gamma_s, other_s


def normalized_field(panel: pd.DataFrame) -> pd.DataFrame:
    """Closed simplex p̂ (candidates + explicit __other__ residual)."""
    Pn, _, _ = normalized_field_with_meta(panel)
    return Pn


# ── level indices (Bregman / Hill-number framework) ──────────────────────────

def _level_parts(panel: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute closed simplex once and derive all level uncertainty metrics."""
    Pn, gamma_s, other_s = normalized_field_with_meta(panel)
    N_active = (panel > 0).sum(axis=1)
    valid = N_active > 0

    pos = Pn.where(Pn > 0.0)
    H_nats = -(pos * np.log(pos)).sum(axis=1).where(valid)
    H_bits = H_nats / np.log(2.0)

    E = (100.0 * (1.0 - np.exp(-H_nats))).where(valid).clip(0.0, 100.0)
    hhi = (Pn ** 2).sum(axis=1).where(valid)
    V = (100.0 * (1.0 - hhi)).where(valid).clip(0.0, 100.0)

    eff_field = np.exp(H_nats)                              # ¹D = 2^(H_bits)
    eff_contenders = (1.0 / hhi.replace(0.0, np.nan))       # ²D = 1 / Σ p̂ᵢ²

    return {
        "Pn": Pn,
        "H_nats": H_nats,
        "H_bits": H_bits,
        "N_active": N_active,
        "E": E,
        "V": V,
        "eff_field": eff_field,
        "eff_contenders": eff_contenders,
        "devig_gamma": gamma_s,
        "other_mass": other_s,
    }


def entropy_parts(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(H_nats, H_bits, N_active) of the closed simplex."""
    parts = _level_parts(panel)
    return parts["H_nats"], parts["H_bits"], parts["N_active"]


def entropy_index(panel: pd.DataFrame) -> pd.Series:
    """*-E: 100·(1 − exp(−H(p̂))) = 100·(1 − 1/¹D), N-invariant, 0–100."""
    return _level_parts(panel)["E"]


def gini_simpson_index(panel: pd.DataFrame) -> pd.Series:
    """*-V: 100·(1 − Σ p̂ᵢ²) = 100·(1 − 1/²D), L2 martingale budget, 0–100."""
    return _level_parts(panel)["V"]


# ── realized volatility: Fisher-Rao simplex geodesic velocity (EWMA) ─────────

def fisher_rao_steps(Pn: pd.DataFrame) -> pd.Series:
    """Daily Fisher-Rao geodesic step d_t = 2·arccos(Σ √(p̂_{i,t}·p̂_{i,t−1}))
    in radians on the closed simplex."""
    valid = Pn.notna().any(axis=1)
    pair_ok = valid & valid.shift(1, fill_value=False)
    sqrt_p = np.sqrt(Pn.fillna(0.0).clip(lower=0.0))
    bc = (sqrt_p * sqrt_p.shift(1)).sum(axis=1).clip(0.0, 1.0)
    d = 2.0 * np.arccos(bc)
    return d.where(pair_ok)


def rv_series(panel: pd.DataFrame, dollars: pd.DataFrame | None = None,
              Pn: pd.DataFrame | None = None
              ) -> tuple[pd.Series, pd.Series]:
    """(*-RV30, *-RV7): annualized zero-mean EWMA RMS of daily Fisher-Rao
    geodesic steps on the closed probability simplex (radians / √year)."""
    if Pn is None:
        Pn = normalized_field(panel)
    d_fr = fisher_rao_steps(Pn)
    d2 = d_fr ** 2
    rv30 = np.sqrt(d2.ewm(span=30, adjust=True, min_periods=10).mean() * 365.0)
    rv7 = np.sqrt(d2.ewm(span=7, adjust=True, min_periods=4).mean() * 365.0)
    return rv30, rv7


# ── Information Tempo: realized vs. implied KL information pace ──────────────

def jsd_bits_steps(Pn: pd.DataFrame) -> pd.Series:
    """Daily Jensen-Shannon divergence JSD_bits(p̂_t, p̂_{t−1}) in bits on the
    closed simplex. Bounded in [0, 1] bit and always finite even when new
    candidates enter from 0; locally 4·JSD_bits ≈ D_KL_bits(p̂_t || p̂_{t−1})."""
    valid = Pn.notna().any(axis=1).to_numpy()
    P = Pn.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    out = np.full(len(P), np.nan, dtype=float)
    if len(P) < 2:
        return pd.Series(out, index=Pn.index, name="jsd_bits")

    p = P[1:]
    q = P[:-1]
    pair_ok = valid[1:] & valid[:-1]
    m = 0.5 * (p + q)

    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where((p > 0.0) & (m > 0.0), p * np.log2(p / m), 0.0).sum(axis=1)
        t2 = np.where((q > 0.0) & (m > 0.0), q * np.log2(q / m), 0.0).sum(axis=1)
    jsd = np.clip(0.5 * (t1 + t2), 0.0, 1.0)
    out[1:] = np.where(pair_ok, jsd, np.nan)
    return pd.Series(out, index=Pn.index, name="jsd_bits")


def tempo_series(panel: pd.DataFrame,
                 resolution_date: str | pd.Timestamp | None,
                 Pn: pd.DataFrame | None = None,
                 H_bits: pd.Series | None = None
                 ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """(*-T30, *-T7, implied_bits_day, realized_bits_day_30):

    Compares realized EWMA belief-updating pace λ_real,k = EWMA_k(4·JSD_bits)
    (in bits/day, asymptotically matched to daily D_KL_bits) against the
    steady-state martingale pace required to resolve remaining uncertainty by
    contract resolution: λ_imp = H_bits(p̂_t) / max((T − t)_days, 1).

    Dimensionless ratio T_k = λ_real,k / λ_imp (× implied pace):
      1.0× = resolving uncertainty right on schedule;
      >1.0× = faster-than-implied repricing / excess belief churn;
      <1.0× = coiled / calmer than remaining uncertainty implies.
    """
    if Pn is None or H_bits is None:
        parts = _level_parts(panel)
        Pn = parts["Pn"]
        H_bits = parts["H_bits"]

    if resolution_date is None:
        nan_s = pd.Series(np.nan, index=panel.index)
        return nan_s, nan_s, nan_s, nan_s

    res_ts = pd.Timestamp(resolution_date).normalize()
    days_left = pd.Series(
        (res_ts - panel.index).days, index=panel.index, dtype=float
    ).clip(lower=1.0)

    lam_imp = H_bits / days_left
    kl_daily = 4.0 * jsd_bits_steps(Pn)            # KL-equivalent bits/day
    lam_real_30 = kl_daily.ewm(span=30, adjust=True, min_periods=10).mean()
    lam_real_7 = kl_daily.ewm(span=7, adjust=True, min_periods=4).mean()

    denom = lam_imp.where(lam_imp > 1e-12)
    t30 = lam_real_30 / denom
    t7 = lam_real_7 / denom
    return t30, t7, lam_imp, lam_real_30


# ── microstructure-denoised closing price aggregation ────────────────────────

def _denoised_bucket_price(df: pd.DataFrame,
                           group_cols: list[str]) -> pd.Series:
    """For each group (already restricted to the desired closing window),
    compute the side-balanced bid-ask midpoint when both YES-taker (ask) and
    NO-taker (bid) prints exist with a valid non-crossed spread; otherwise fall
    back to window VWAP (and last_px if count sums to 0)."""
    g = df.groupby(group_cols, sort=False)
    last_px = g["probability"].last()
    denom = g["count"].sum().replace(0.0, np.nan)
    vwap = (g["pxq"].sum() / denom).fillna(last_px)

    if "taker_side" not in df.columns:
        return vwap

    yes_df = df.loc[df["taker_side"] == "yes"]
    no_df = df.loc[df["taker_side"] == "no"]
    if yes_df.empty or no_df.empty:
        return vwap

    last_yes = yes_df.groupby(group_cols, sort=False)["probability"].last().reindex(last_px.index)
    last_no = no_df.groupby(group_cols, sort=False)["probability"].last().reindex(last_px.index)

    spread = last_yes - last_no
    max_spread = np.maximum(0.05, 0.5 * last_px)
    valid_mid = (last_yes.notna() & last_no.notna()
                 & (spread >= 0.0) & (spread <= max_spread))
    return vwap.where(~valid_mid, 0.5 * (last_yes + last_no))


def last_completed_ny_date(last_tick_utc: pd.Timestamp,
                           now_utc: pd.Timestamp | None = None) -> pd.Timestamp:
    """Latest completed 24h NY calendar day (naive midnight Timestamp).

    Excludes today's incomplete partial NY day when data extends into today
    (so daily bars and daily RV never mix a 7h overnight session with full 24h
    days), while never fabricating future days past an offline historical dump.
    """
    tick_ny = last_tick_utc.tz_convert(TZ).normalize().tz_localize(None)
    if now_utc is None:
        now_utc = pd.Timestamp.now(tz="UTC")
    now_ny = now_utc.tz_convert(TZ).normalize().tz_localize(None)
    if tick_ny < now_ny:
        return tick_ny
    return tick_ny - pd.Timedelta(days=1)


# ── daily cross-section → panels ─────────────────────────────────────────────

def daily_long(trades: pd.DataFrame) -> pd.DataFrame:
    """Per (candidate, NY day): microstructure-denoised closing price + volume.
    `trades` must be time-sorted (standardize_trades does)."""
    if trades.empty:
        idx = pd.MultiIndex.from_arrays(
            [pd.Index([], name="candidate"), pd.DatetimeIndex([], name="date")])
        return pd.DataFrame(
            columns=["last_px", "contracts", "dollars", "trades", "vwap"],
            index=idx, dtype=float)
    cols = ["candidate", "probability", "count", "notional_usd"]
    if "taker_side" in trades.columns:
        cols.append("taker_side")
    t = trades[cols].assign(
        date=trades.index.tz_convert(TZ).normalize().tz_localize(None),
        pxq=trades["probability"] * trades["count"],
        ts=trades.index,
    )
    g = t.groupby(["candidate", "date"], sort=True)
    contracts = g["count"].sum()
    daily = pd.DataFrame({
        "contracts": contracts,
        "dollars":   g["notional_usd"].sum(),
        "trades":    g.size(),
        "vwap":      g["pxq"].sum() / contracts.replace(0.0, np.nan),
    })

    # Closing window: final CLOSE_WINDOW_HOURS before each candidate's last
    # trade of that NY day — eliminates bid-ask bounce without lagging late news
    # or averaging stale pre-shock quotes during sharp crashes.
    last_ts = g["ts"].transform("max")
    cw = t.loc[t["ts"] >= last_ts - pd.Timedelta(hours=CLOSE_WINDOW_HOURS)]
    close_px = _denoised_bucket_price(cw, ["candidate", "date"]).reindex(daily.index)
    daily.insert(0, "last_px", close_px)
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
    """Wide matrices on a continuous daily calendar: `panel` = ffilled denoised
    closing prices (NaN before a candidate's first trade), `dollars` = per-day
    symmetric risk-weighted $ volume (0.0 on zero-trade days, zero NaNs).

    `seed_prices` (candidate → price as of just before `start`) carries
    pre-window prices in, so a window rebuild reproduces full-history ffill
    exactly.
    """
    px = daily["last_px"].unstack("candidate")
    dl = daily["dollars"].unstack("candidate")
    dates = _calendar(px.index, start, end)

    if seed_prices is not None:
        seed_idx = pd.DatetimeIndex([dates[0] - pd.Timedelta(days=1)], name="date")
        seed = pd.DataFrame([seed_prices.to_dict()], index=seed_idx)
        cols = px.columns.union(seed.columns)
        px = pd.concat([seed.reindex(columns=cols).astype(float),
                        px.reindex(columns=cols).astype(float)]).sort_index()
        px = px.reindex(px.index.union(dates)).ffill().loc[dates]
        dollars = dl.reindex(index=dates, columns=cols).fillna(0.0)
    else:
        px = px.reindex(dates).ffill()
        dollars = dl.reindex(index=dates, columns=px.columns).fillna(0.0)

    return px, dollars


def daily_series(panel: pd.DataFrame,
                 dollars: pd.DataFrame | None = None,
                 resolution_date: str | pd.Timestamp | None = None
                 ) -> pd.DataFrame:
    """Full daily index frame (generic column names; outputs renames to the
    market's index name)."""
    parts = _level_parts(panel)
    RV30, RV7 = rv_series(panel, dollars, Pn=parts["Pn"])
    T30, T7, lam_imp, lam_real_30 = tempo_series(
        panel, resolution_date=resolution_date,
        Pn=parts["Pn"], H_bits=parts["H_bits"])
    raw_pos = panel.where(panel > 0.0)
    return pd.DataFrame({
        "E": parts["E"],
        "V": parts["V"],
        "RV30": RV30,
        "RV7": RV7,
        "T30": T30,
        "T7": T7,
        "entropy_bits": parts["H_bits"],
        "eff_field": parts["eff_field"],
        "eff_contenders": parts["eff_contenders"],
        "n_priced": parts["N_active"],
        "field_sum_raw": raw_pos.sum(axis=1),
        "other_mass": parts["other_mass"],
        "devig_gamma": parts["devig_gamma"],
        "implied_bits_day": lam_imp,
        "realized_bits_day_30": lam_real_30,
    })


# ── hourly intraday series (UTC internally — zero DST ambiguity) ─────────────

def hourly_panel(trades: pd.DataFrame,
                 seed_prices: pd.Series | None = None,
                 start_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    """UTC hour × candidate denoised price panel on a continuous 1h UTC grid
    (a silent market stands at its last price). `seed_prices` carries pre-window
    prices in, prepended one hour before the first bucket so ffills are exact."""
    cols = ["candidate", "probability", "count"]
    if "taker_side" in trades.columns:
        cols.append("taker_side")
    t = trades[cols].assign(
        ts=trades.index.floor("1h"),
        pxq=trades["probability"] * trades["count"],
    )
    px_h = _denoised_bucket_price(t, ["candidate", "ts"]).unstack("candidate")

    first_hr = start_utc.floor("1h") if start_utc is not None else px_h.index.min()
    last_hr = px_h.index.max()
    grid = pd.date_range(first_hr, last_hr, freq="1h", tz="UTC", name="ts")

    if seed_prices is not None:
        seed_idx = pd.DatetimeIndex([grid[0] - pd.Timedelta(hours=1)], name="ts")
        seed = pd.DataFrame([seed_prices.to_dict()], index=seed_idx)
        all_cols = px_h.columns.union(seed.columns)
        combined = pd.concat([seed.reindex(columns=all_cols).astype(float),
                              px_h.reindex(columns=all_cols).astype(float)]).sort_index()
        panel_h = combined.reindex(seed_idx.union(grid)).ffill().loc[grid]
    else:
        panel_h = px_h.reindex(grid).ffill()

    panel_h.index.name = "ts"
    return panel_h


def hourly_e_v(panel_h: pd.DataFrame) -> pd.DataFrame:
    """Hourly *-E, *-V, entropy_bits, and n_priced — same closed-simplex math
    as the daily series (UTC index)."""
    parts = _level_parts(panel_h)
    return pd.DataFrame({
        "E": parts["E"],
        "V": parts["V"],
        "entropy_bits": parts["H_bits"],
        "n_priced": parts["N_active"],
    })


# ── pooled volume aggregates ─────────────────────────────────────────────────

def vol_frames(trades: pd.DataFrame,
               daily_dates: pd.DatetimeIndex | None = None,
               hourly_index: pd.DatetimeIndex | None = None
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(vol_daily, vol_hourly): trades / contracts / symmetric risk dollars
    pooled across all candidate contracts.

    `vol_daily` uses a naive NY calendar DatetimeIndex reindexed onto
    `daily_dates` (completed days, 0 on quiet days).
    `vol_hourly` uses a UTC DatetimeIndex reindexed onto `hourly_index` when
    provided (zero DST ambiguity).
    """
    v = trades
    hr_key = v.index.floor("1h")
    vol_hourly = pd.DataFrame({
        "trades":    v.groupby(hr_key).size(),
        "contracts": v.groupby(hr_key)["count"].sum(),
        "dollars":   v.groupby(hr_key)["notional_usd"].sum(),
    })
    if hourly_index is not None:
        vol_hourly = vol_hourly.reindex(hourly_index).fillna(0.0)
        vol_hourly["trades"] = vol_hourly["trades"].astype("int64")
    vol_hourly.index.name = "ts"

    ny_day = v.index.tz_convert(TZ).normalize().tz_localize(None)
    vol_daily = pd.DataFrame({
        "trades":    v.groupby(ny_day).size(),
        "contracts": v.groupby(ny_day)["count"].sum(),
        "dollars":   v.groupby(ny_day)["notional_usd"].sum(),
    })
    if daily_dates is not None:
        vol_daily = vol_daily.reindex(daily_dates).fillna(0.0)
        vol_daily["trades"] = vol_daily["trades"].astype("int64")
    vol_daily.index.name = "date"
    return vol_daily, vol_hourly
