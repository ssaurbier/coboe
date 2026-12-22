"""Vance–Rubio Standoff (VRS) — the joint distribution of two "will run" decisions.

Kalshi lists one direct contract per candidate's 2028 run decision
(KX2028RRUN-28: "announces a presidential campaign to contest the Republican
nomination before Jan 1, 2028"). The contracts are explicitly NOT mutually
exclusive, so each YES price is that candidate's marginal P(run) and there is
nothing to devig — but no "both run" contract exists, and the marginals alone
only bound the joint (Fréchet–Hoeffding). This module supplies the missing
dependence parameter from the markets' own history, with no external data:

  * Martingale product rule. With M_t = P(A|F_t) and N_t = P(B|F_t) the price
    martingales of the two YES contracts,
        P(A∩B | F_t) = M_t·N_t + E[ Σ_{s>t} ΔM_s·ΔN_s | F_t ],
    i.e. the joint is the product of the marginals plus the expected future
    quadratic covariation of the two price paths. Dependence is therefore read
    off the realized co-movement of the two prices (the same Bregman/martingale
    identity behind E, V and T in index.py).
  * Tetrachoric (latent-Gaussian) dependence. On the probit scale z_t =
    Φ⁻¹(M_t) a diffuse-information price is homoskedastic, so the Pearson
    correlation ρ̂ of the daily innovations Δz is the correlation of the two
    decisions' latent propensities — the tetrachoric correlation of the 2×2
    outcome table. The joint is then the Gaussian copula
        P(A∩B) = Φ₂(Φ⁻¹(M), Φ⁻¹(N); ρ̂)                   (Owen's integral form)
    which matches the marginals exactly and nests independence (ρ = 0) and
    both Fréchet bounds (ρ = ±1).
  * Uncertainty. A seeded circular block bootstrap on the paired daily
    innovations gives ρ̂'s interval (thin-market closes are stale ~half the
    days and bounce, so blocks, not i.i.d. resampling); the four outcome
    intervals are the corner search over that interval and each marginal's
    quote (± half the closing bid–ask spread).
  * Robustness. Horizon (5/21-day), Newey–West long-run (5/10-day bandwidth,
    which undoes the bid–ask-bounce attenuation), window (180d), scale
    (probit/price), day-set (all/both-traded), plus a field-level estimate:
    the mean pairwise dependence across every liquid "will run" contract in
    the event, which shows whether the Vance–Rubio pair is typical of how the
    market prices run decisions generally.

  .venv/bin/python -m pipeline.standoff              # incremental refresh + rebuild
  .venv/bin/python -m pipeline.standoff --offline    # rebuild from the committed cache
  .venv/bin/python -m pipeline.standoff --bootstrap  # full-history re-pull
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import index as ix
from . import kalshi, outputs
from .config import (STANDOFF_PAIR, STANDOFF_PATHS, STANDOFF_RESOLUTION_DATE,
                     STANDOFF_EVENT, TZ, run_candidate)

OUTCOMES = ("both", "a_only", "b_only", "neither")

PROBIT_CLIP = 0.01                 # latent-scale floor/ceiling at the tick extremes
CONF = 0.90                        # confidence of every published interval
Z_CRIT = 1.6448536269514722        # two-sided 90%
BOOT_B, BOOT_L, BOOT_SEED = 2000, 10, 20280101   # resamples, block length (days), seed
FIELD_BOOT_B = 1000
RHO_MIN_DAYS = 180                 # joint history required before ρ̂ is published
HAC_BANDWIDTHS = (5, 10)           # Newey–West bandwidths in the robustness table
FIELD_MIN_TRADED = 60              # traded days before a contract joins the field
FIELD_MIN_PAIR = 60                # paired innovations before a field pair counts
FIELD_PRICE_BAND = (0.10, 0.92)    # "live" contracts: expanding median price inside
SENS_GRID = 161                    # points on ρ ∈ [−1, 1] for the sensitivity curve
HALF_TICK = 0.005                  # floor on the quote half-spread (1¢ ticks)
QUOTE_LOOKBACK = 8                 # days back for the most recent closing quote


# ── Gaussian tools (numpy-only: scipy is deliberately not a dependency) ──────

def _horner(coeffs: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x)
    for c in coeffs:
        y = y * x + c
    return y


def norm_cdf(x) -> np.ndarray:
    """Standard normal CDF."""
    x = np.asarray(x, dtype=float)
    return np.fromiter((0.5 * math.erfc(-v / math.sqrt(2.0)) for v in x.ravel()),
                       dtype=float, count=x.size).reshape(x.shape)


def norm_ppf(p) -> np.ndarray:
    """Standard normal inverse CDF — AS241 PPND16 (|err| ≲ 1e-15)."""
    p = np.asarray(p, dtype=float)
    q = p - 0.5
    out = np.empty_like(q)
    center = np.abs(q) <= 0.425
    r = 0.180625 - q[center] * q[center]
    out[center] = q[center] * _horner((
        2509.0809287301226727, 33430.575583588128105, 67265.770927008700853,
        45921.953931549871457, 13731.693765509461125, 1971.5909503065514427,
        133.14166789178437745, 3.387132872796366608), r) / _horner((
        5226.495278852545925, 28729.085735721942674, 39307.89580009271061,
        21213.794301586595867, 5394.1960214247511077, 687.1870074920579083,
        42.313330701600911252, 1.0), r)
    qt = q[~center]
    rr = np.sqrt(-np.log(np.where(qt < 0, p[~center], 1.0 - p[~center])))
    v = np.empty_like(rr)
    near = rr <= 5.0
    r1 = rr[near] - 1.6
    v[near] = _horner((
        7.7454501427834140764e-4, 0.0227238449892691845833, 0.24178072517745061177,
        1.27045825245236838258, 3.64784832476320460504, 5.7694972214606914055,
        4.6303378461565452959, 1.42343711074968357734), r1) / _horner((
        1.05075007164441684324e-9, 5.475938084995344946e-4, 0.0151986665636164571966,
        0.14810397642748007459, 0.68976733498510000455, 1.6763848301838038494,
        2.05319162663775882187, 1.0), r1)
    r2 = rr[~near] - 5.0
    v[~near] = _horner((
        2.01033439929228813265e-7, 2.71155556874348757815e-5, 0.0012426609473880784386,
        0.026532189526576123093, 0.29656057182850489123, 1.7848265399172913358,
        5.4637849111641143699, 6.6579046435011037772), r2) / _horner((
        2.04426310338993978564e-15, 1.4215117583164458887e-7, 1.8463183175100546818e-5,
        7.868691311456132591e-4, 0.0148753612908506148525, 0.13692988092273580531,
        0.59983220655588793769, 1.0), r2)
    out[~center] = np.where(qt < 0, -v, v)
    return out


_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def bvn_cdf(a, b, rho) -> np.ndarray:
    """Bivariate standard normal CDF Φ₂(a, b; ρ) via Owen's integral form

        Φ₂(a,b;ρ) = Φ(a)Φ(b) + (1/2π) ∫₀^{arcsin ρ} exp(−(a² − 2ab·sin t + b²)/(2cos²t)) dt

    (64-node Gauss–Legendre; the integrand is smooth in t = arcsin ρ) with the
    closed forms at ρ = ±1. Identities verified by selfcheck: Φ₂(a,b;0) =
    Φ(a)Φ(b), Φ₂(0,0;ρ) = 1/4 + arcsin(ρ)/2π, Φ₂(a,b;ρ) + Φ₂(a,−b;−ρ) = Φ(a)."""
    a, b, rho = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (a, b, rho))
    rho = np.clip(rho, -1.0, 1.0)
    a, b, rho = np.broadcast_arrays(a, b, rho)
    shape = a.shape
    a, b, rho = a.ravel()[:, None], b.ravel()[:, None], rho.ravel()[:, None]
    theta = np.arcsin(rho)
    t = 0.5 * theta * (_GL_X + 1.0)
    w = 0.5 * theta * _GL_W
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = np.exp(-(a * a - 2.0 * a * b * np.sin(t) + b * b) / (2.0 * np.cos(t) ** 2))
    e = np.where(np.isfinite(e), e, 0.0)
    out = norm_cdf(a) * norm_cdf(b) + (e * w).sum(axis=1, keepdims=True) / (2.0 * np.pi)
    out = np.where(rho >= 1.0 - 1e-9, norm_cdf(np.minimum(a, b)), out)
    out = np.where(rho <= -1.0 + 1e-9, np.maximum(norm_cdf(a) + norm_cdf(b) - 1.0, 0.0), out)
    return out.reshape(shape)


def bvn_pdf(a, b, rho) -> np.ndarray:
    """Bivariate standard normal density φ₂(a, b; ρ) = ∂Φ₂/∂ρ — the number of
    probability points P(A∩B) moves per unit of dependence."""
    a, b, rho = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (a, b, rho)))
    r2 = 1.0 - rho * rho
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(-(a * a - 2.0 * rho * a * b + b * b) / (2.0 * r2)) / (2.0 * np.pi * np.sqrt(r2))


# ── the 2×2 joint ────────────────────────────────────────────────────────────

def joint_table(p_a, p_b, rho) -> dict[str, np.ndarray]:
    """Joint probabilities of two binary events under a Gaussian (tetrachoric)
    copula: latent propensities (Z_A, Z_B) ~ N(0, [[1, ρ], [ρ, 1]]) with
    A = {Z_A > Φ⁻¹(1 − p_a)} and B likewise. p_a = P(A) and p_b = P(B) are
    matched exactly; ρ = 0 is independence and ρ = ±1 the two Fréchet bounds.
    Returns {both, a_only, b_only, neither}, broadcast to the inputs' shape and
    NaN wherever an input is NaN."""
    p_a = np.clip(np.asarray(p_a, dtype=float), PROBIT_CLIP, 1.0 - PROBIT_CLIP)
    p_b = np.clip(np.asarray(p_b, dtype=float), PROBIT_CLIP, 1.0 - PROBIT_CLIP)
    rho = np.clip(np.asarray(rho, dtype=float), -1.0, 1.0)
    p_a, p_b, rho = np.broadcast_arrays(p_a, p_b, rho)
    ok = np.isfinite(p_a) & np.isfinite(p_b) & np.isfinite(rho)
    both = bvn_cdf(norm_ppf(p_a), norm_ppf(p_b), np.nan_to_num(rho)).reshape(p_a.shape)
    both = np.where(ok, both, np.nan)
    return {"both": both, "a_only": p_a - both, "b_only": p_b - both,
            "neither": 1.0 - p_a - p_b + both}


def frechet_both(p_a, p_b) -> tuple[np.ndarray, np.ndarray]:
    """Fréchet–Hoeffding identification interval for P(A∩B) from the marginals
    alone: max(0, P(A)+P(B)−1) ≤ P(A∩B) ≤ min(P(A), P(B))."""
    p_a, p_b = np.broadcast_arrays(np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float))
    return np.maximum(0.0, p_a + p_b - 1.0), np.minimum(p_a, p_b)


def mutual_information_bits(table: dict[str, np.ndarray], p_a, p_b) -> np.ndarray:
    """I(A;B) in bits of the 2×2 joint — the expected log-likelihood ratio one
    decision's outcome provides about the other (0 iff independent)."""
    p_a, p_b = np.broadcast_arrays(np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float))
    marg = {"both": p_a * p_b, "a_only": p_a * (1.0 - p_b),
            "b_only": (1.0 - p_a) * p_b, "neither": (1.0 - p_a) * (1.0 - p_b)}
    out = np.zeros_like(p_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in OUTCOMES:
            p, m = table[k], marg[k]
            term = np.where(p > 1e-15, p * np.log2(p / np.where(m > 0, m, np.nan)), 0.0)
            out = out + np.where(np.isfinite(term), term, 0.0)
    return np.where(np.isfinite(out), out, np.nan)


# ── estimation ───────────────────────────────────────────────────────────────

def _probit(p) -> np.ndarray:
    return norm_ppf(np.clip(np.asarray(p, dtype=float), PROBIT_CLIP, 1.0 - PROBIT_CLIP))


def pearson(x, y) -> tuple[float, int]:
    """Pearson correlation over the paired finite observations; (nan, n)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return float("nan"), n
    x, y = x - x.mean(), y - y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return (float((x * y).sum()) / den if den > 0.0 else float("nan")), n


def expanding_corr(x, y, min_periods: int) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-window Pearson correlation through every position (no
    look-ahead); NaN until `min_periods` paired finite observations exist.
    Returns (rho_t, n_t)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    xf, yf = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    n = np.cumsum(ok)
    sx, sy = np.cumsum(xf), np.cumsum(yf)
    sxx, syy, sxy = np.cumsum(xf * xf), np.cumsum(yf * yf), np.cumsum(xf * yf)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / n
        var = (sxx - sx * sx / n) * (syy - sy * sy / n)
        r = np.where(var > 0, cov / np.sqrt(var), np.nan)
    return np.where(n >= min_periods, r, np.nan), n


def longrun_corr(x, y, bandwidth: int) -> float:
    """Two-sided Bartlett (Newey–West) long-run correlation of two innovation
    series — the dependence of the cumulative paths. Thin-market closes carry
    bid–ask bounce (negative autocorrelation) that inflates daily variances
    and attenuates a contemporaneous-only correlation; the long-run estimator
    removes that. bandwidth = 0 is the plain Pearson correlation."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < bandwidth + 3:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()

    def lr(u: np.ndarray, v: np.ndarray) -> float:
        s = float((u * v).sum())
        for k in range(1, bandwidth + 1):
            s += (1.0 - k / (bandwidth + 1)) * (float((u[:-k] * v[k:]).sum())
                                                + float((u[k:] * v[:-k]).sum()))
        return s

    den = lr(x, x) * lr(y, y)
    return lr(x, y) / math.sqrt(den) if den > 0.0 else float("nan")


def _circular_block_index(n: int, B: int, L: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb, 1))
    return ((starts + np.arange(L)[None, None, :]) % n).reshape(B, -1)[:, :n]


def block_bootstrap_corr(x, y, B: int = BOOT_B, L: int = BOOT_L,
                         seed: int = BOOT_SEED) -> np.ndarray:
    """Circular moving-block bootstrap of the paired innovations' Pearson
    correlation. Blocks keep runs of stale (untraded) days and the bounce of
    consecutive closes intact; the fixed seed makes the interval
    byte-reproducible."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    idx = _circular_block_index(len(x), B, L, seed)
    xb, yb = x[idx], y[idx]
    xb, yb = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xb * xb).sum(axis=1) * (yb * yb).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (xb * yb).sum(axis=1) / den, np.nan)


def masked_corr(X: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise Pearson correlations of the columns of X (rows = days; NaN =
    untraded or not yet listed), each pair over the rows where both are
    finite. Returns (corr, n_pairs); corr is NaN where n_pairs < min_n."""
    X = np.asarray(X, dtype=float)
    M = np.isfinite(X).astype(float)
    Z = np.where(M > 0, X, 0.0)
    n = M.T @ M
    sx, sy = Z.T @ M, M.T @ Z
    sxx, syy = (Z * Z).T @ M, M.T @ (Z * Z)
    sxy = Z.T @ Z
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / n
        var = (sxx - sx * sx / n) * (syy - sy * sy / n)
        r = np.where(var > 0, cov / np.sqrt(var), np.nan)
    return np.where(n >= min_n, r, np.nan), n


# ── data: the event's full trade history ─────────────────────────────────────

def list_run_markets() -> pd.DataFrame:
    """Every contract in the run event: ticker, candidate, open_time, status,
    title, rule, close_time (fresh listing each call, so newly listed
    candidates and rule edits are picked up)."""
    ms = kalshi.paginate("/markets", {"event_ticker": STANDOFF_EVENT}, key="markets")
    df = pd.DataFrame(ms)
    if df.empty:
        raise SystemExit(f"{STANDOFF_EVENT}: no markets listed")
    opt = lambda col: df[col] if col in df.columns else pd.Series(pd.NA, index=df.index)
    return pd.DataFrame({
        "ticker": df["ticker"].astype(str),
        "candidate": [run_candidate(r) for r in df.to_dict("records")],
        "open_time": opt("open_time"), "status": opt("status"),
        "title": opt("title"), "rule": opt("rules_primary"), "close_time": opt("close_time"),
    }).sort_values("ticker").reset_index(drop=True)


def write_meta(markets: pd.DataFrame) -> dict:
    """Commit the contract's own words — title, settlement rule (with the
    candidate's name cut out as `{candidate}`), close time — alongside its
    trades, so the app never paraphrases from memory."""
    a = markets.set_index("ticker").loc[STANDOFF_PAIR["a"]]
    rule = str(a["rule"]).replace(str(a["candidate"]), "{candidate}")
    meta = {"event_ticker": STANDOFF_EVENT, "title": str(a["title"]),
            "rule_template": rule, "close_time": str(a["close_time"]),
            "n_markets": int(len(markets))}
    STANDOFF_PATHS["meta"].parent.mkdir(parents=True, exist_ok=True)
    STANDOFF_PATHS["meta"].write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_meta() -> dict:
    if not STANDOFF_PATHS["meta"].exists():
        return {}
    try:
        return json.loads(STANDOFF_PATHS["meta"].read_text())
    except ValueError:
        return {}


def load_cache() -> pd.DataFrame | None:
    """Committed full-history trades (canonical schema), or None."""
    if not STANDOFF_PATHS["tick_cache"].exists():
        return None
    tc = pd.read_parquet(STANDOFF_PATHS["tick_cache"])
    if tc.empty:
        return None
    return outputs.standardize_trades(tc)


def refresh_ticks(cache: pd.DataFrame | None, full: bool = False) -> pd.DataFrame:
    """Merge the committed cache with an incremental pull of every listed
    contract (tickers new to the cache get their full history). A ticker whose
    pull fails keeps its cached trades; the pair's own absence is fatal."""
    markets = list_run_markets()
    write_meta(markets)
    recs = markets.to_dict("records")
    have: dict[str, pd.Timestamp] = {}
    if cache is not None and not cache.empty:
        have = cache.index.to_series().groupby(cache["market_ticker"]).max().to_dict()
    cand = {r["ticker"]: r["candidate"] for r in recs}

    def one(rec: dict) -> pd.DataFrame | None:
        tkr = rec["ticker"]
        try:
            if full or tkr not in have:
                df = kalshi.get_all_trades(tkr, open_time=rec.get("open_time"),
                                           window_days=10)
            else:
                min_ts = int((have[tkr] - pd.Timedelta(days=3)).timestamp())
                df = kalshi.get_trades_since(tkr, min_ts, window_days=10)
        except Exception as e:                              # noqa: BLE001
            print(f"    !! {tkr} pull failed ({type(e).__name__}: {e}) — "
                  f"{'keeping cache' if tkr in have else 'skipped'}")
            return None
        if df.empty:
            return None
        df = outputs.standardize_trades(df)
        df["candidate"] = cand[tkr]
        print(f"    {tkr:<22} {cand[tkr]:<26} +{len(df):>6,} trades")
        return df

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = [f for f in pool.map(one, recs) if f is not None and not f.empty]

    parts = ([cache] if cache is not None and not cache.empty else []) + frames
    if not parts:
        raise SystemExit(f"{STANDOFF_EVENT}: no trades available (API down and no cache)")
    ticks = pd.concat(parts)
    ticks = ticks.drop_duplicates(subset="trade_id")
    for tkr in STANDOFF_PAIR.values():
        if tkr not in set(ticks["market_ticker"]):
            raise SystemExit(f"{STANDOFF_EVENT}: no trades for {tkr}")
    return ticks.sort_values("trade_id").sort_index(kind="stable")


def closing_quotes(trades: pd.DataFrame) -> pd.DataFrame:
    """Per (candidate, NY day): the closing window's last YES-taker print (the
    ask) and last NO-taker print (the bid) — the two prints whose midpoint is
    the denoised close of index.daily_long — kept non-crossed and no wider
    than the same cap. NaN where only one side printed in the window."""
    t = trades[["candidate", "probability", "taker_side"]].assign(
        date=trades.index.tz_convert(TZ).normalize().tz_localize(None),
        ts=trades.index)
    last_ts = t.groupby(["candidate", "date"], sort=True)["ts"].transform("max")
    cw = t.loc[t["ts"] >= last_ts - pd.Timedelta(hours=ix.CLOSE_WINDOW_HOURS)]
    ask = cw.loc[cw["taker_side"] == "yes"].groupby(["candidate", "date"])["probability"].last()
    bid = cw.loc[cw["taker_side"] == "no"].groupby(["candidate", "date"])["probability"].last()
    q = pd.DataFrame({"bid": bid, "ask": ask})
    spread = q["ask"] - q["bid"]
    valid = (q["bid"].notna() & q["ask"].notna() & (spread >= 0.0)
             & (spread <= np.maximum(0.05, 0.5 * q["bid"])))
    return q.where(valid, np.nan)


# ── the build ────────────────────────────────────────────────────────────────

def build_standoff(ticks: pd.DataFrame, now_utc: pd.Timestamp | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Full-history trades of the run event → (daily frame, field pairs,
    sensitivity grid, stats). Every row is rebuilt from scratch: the whole
    history is ~20k trades, so there is no window logic to drift — the outputs
    are a pure function of the committed tick cache, bar the calendar: the
    NY day still running at build time is excluded (a day later it counts as
    complete). `now_utc` pins that clock for reproducible rebuilds."""
    a_tkr, b_tkr = STANDOFF_PAIR["a"], STANDOFF_PAIR["b"]
    a_name = str(ticks.loc[ticks["market_ticker"] == a_tkr, "candidate"].iloc[-1])
    b_name = str(ticks.loc[ticks["market_ticker"] == b_tkr, "candidate"].iloc[-1])

    last_completed = ix.last_completed_ny_date(ticks.index[-1], now_utc)
    tick_days = ticks.index.tz_convert(TZ).normalize().tz_localize(None)
    done = ticks.loc[tick_days <= last_completed]
    if done.empty:
        raise SystemExit(f"{STANDOFF_EVENT}: no completed-day trades")

    dl = ix.daily_long(done)
    panel, dollars = ix.panels_from_daily(dl, end=last_completed)
    if a_name not in panel.columns or b_name not in panel.columns:
        raise SystemExit(f"{STANDOFF_EVENT}: {a_name!r}/{b_name!r} missing from the panel")
    traded = dl["last_px"].unstack("candidate").reindex(index=panel.index,
                                                        columns=panel.columns).notna()
    quotes = closing_quotes(done)

    # ── marginals: raw denoised closes, never devigged (independent binaries) ──
    p_a, p_b = panel[a_name], panel[b_name]
    joint = p_a.notna() & p_b.notna()
    first = joint.idxmax() if joint.any() else None
    if first is None or int(joint.sum()) < RHO_MIN_DAYS:
        raise SystemExit(f"{STANDOFF_EVENT}: fewer than {RHO_MIN_DAYS} joint days")
    p_a, p_b = p_a.loc[first:], p_b.loc[first:]
    dates = p_a.index
    z_a, z_b = _probit(p_a.to_numpy()), _probit(p_b.to_numpy())
    dz_a, dz_b = np.concatenate([[np.nan], np.diff(z_a)]), np.concatenate([[np.nan], np.diff(z_b)])
    dp_a, dp_b = p_a.diff().to_numpy(), p_b.diff().to_numpy()

    # ── realized dependence: the pair ─────────────────────────────────────────
    rho_t, n_t = expanding_corr(dz_a, dz_b, min_periods=RHO_MIN_DAYS)
    rho, n_rho = pearson(dz_a, dz_b)
    boot = block_bootstrap_corr(dz_a[1:], dz_b[1:])           # drop the leading NaN row
    alpha = 1.0 - CONF
    rho_lo = float(np.nanquantile(boot, alpha / 2))
    rho_hi = float(np.nanquantile(boot, 1 - alpha / 2))
    rho_se = float(np.nanstd(boot, ddof=1))
    # Headline dependence is rounded once, here: everything published (joint,
    # intervals, sensitivity grid, robustness table) derives from these four
    # decimals, so every published number reproduces from the others.
    rho, rho_lo, rho_hi = round(rho, 4), round(rho_lo, 4), round(rho_hi, 4)
    # observations the bootstrap SE is worth: thin-market closes mean-revert,
    # so the block estimate is *more* precise than i.i.d. theory suggests
    n_eff = ((1.0 - rho * rho) / rho_se) ** 2 if rho_se > 0.0 else float(n_rho)

    # Expanding Fisher-z band, scaling the bootstrap precision by history length
    with np.errstate(divide="ignore", invalid="ignore"):
        se_z = 1.0 / np.sqrt(np.maximum(n_eff * n_t / max(n_rho, 1) - 3.0, 1.0))
        band_lo = np.tanh(np.arctanh(rho_t) - Z_CRIT * se_z)
        band_hi = np.tanh(np.arctanh(rho_t) + Z_CRIT * se_z)

    # ── field-level dependence: every live contract in the event ──────────────
    dZ = panel.map(_probit).diff()
    cum_traded, exp_med = traded.cumsum(), panel.expanding().median()

    def field_members(i: int) -> list[str]:
        """Contracts in the field as of row i: traded on ≥ FIELD_MIN_TRADED days
        so far and with an expanding median price inside FIELD_PRICE_BAND (a
        decision the market still treats as open, like the pair's own)."""
        live = ((cum_traded.iloc[i] >= FIELD_MIN_TRADED)
                & exp_med.iloc[i].between(*FIELD_PRICE_BAND))
        return [c for c in panel.columns if bool(live.get(c, False))]

    field_t = np.full(len(panel), np.nan)
    members: list[str] = []
    for i in range(len(panel)):
        if i < FIELD_MIN_PAIR or panel.index[i] < first:
            continue
        cols = field_members(i)
        if len(cols) < 3:
            continue
        C, _ = masked_corr(dZ.iloc[:i + 1][cols].to_numpy(), FIELD_MIN_PAIR)
        iu = np.triu_indices(len(cols), 1)
        vals = C[iu][np.isfinite(C[iu])]
        if len(vals) >= 3:
            field_t[i] = float(vals.mean())
            members = cols
    field = pd.Series(field_t, index=panel.index)

    pairs = pd.DataFrame(columns=["a", "b", "rho", "n"])
    field_boot = np.array([])
    if members:
        C, N = masked_corr(dZ.loc[first:][members].to_numpy(), FIELD_MIN_PAIR)
        iu = np.triu_indices(len(members), 1)
        keep = np.isfinite(C[iu]) & (N[iu] >= FIELD_MIN_PAIR)
        pairs = pd.DataFrame({
            "a": [members[i] for i in iu[0][keep]],
            "b": [members[j] for j in iu[1][keep]],
            "rho": C[iu][keep], "n": N[iu][keep].astype(int),
        }).sort_values("rho").reset_index(drop=True)
        Xf = dZ.loc[first:][members].to_numpy()
        fm = []
        for idx in _circular_block_index(len(Xf), FIELD_BOOT_B, BOOT_L, BOOT_SEED + 1):
            Cb, _ = masked_corr(Xf[idx], FIELD_MIN_PAIR)
            v = Cb[iu][keep]
            v = v[np.isfinite(v)]
            if len(v):
                fm.append(v.mean())
        field_boot = np.array(fm)

    # ── joint series, bounds and benchmarks (completed days) ──────────────────
    jt = joint_table(p_a.to_numpy(), p_b.to_numpy(), rho_t)
    lo_t = joint_table(p_a.to_numpy(), p_b.to_numpy(), band_lo)
    hi_t = joint_table(p_a.to_numpy(), p_b.to_numpy(), band_hi)
    f_lo, f_hi = frechet_both(p_a.to_numpy(), p_b.to_numpy())

    q_bid, q_ask = quotes["bid"].unstack("candidate"), quotes["ask"].unstack("candidate")
    empty = pd.Series(dtype=float)
    daily = pd.DataFrame({
        "p_a": p_a.to_numpy(), "p_b": p_b.to_numpy(),
        "a_bid": q_bid.get(a_name, empty).reindex(dates).to_numpy(),
        "a_ask": q_ask.get(a_name, empty).reindex(dates).to_numpy(),
        "b_bid": q_bid.get(b_name, empty).reindex(dates).to_numpy(),
        "b_ask": q_ask.get(b_name, empty).reindex(dates).to_numpy(),
        "a_traded": traded[a_name].loc[dates].to_numpy().astype("int8"),
        "b_traded": traded[b_name].loc[dates].to_numpy().astype("int8"),
        "vol_dollars": dollars[[a_name, b_name]].sum(axis=1).loc[dates].to_numpy(),
        "dz_a": dz_a, "dz_b": dz_b,
        "rho": rho_t, "rho_n": n_t, "rho_lo": band_lo, "rho_hi": band_hi,
        "field_rho": field.loc[dates].to_numpy(),
    }, index=dates)
    for k in OUTCOMES:
        daily[k] = jt[k]
        # a_only / b_only fall as ρ rises, so their band endpoints swap
        daily[f"{k}_lo"] = np.minimum(lo_t[k], hi_t[k])
        daily[f"{k}_hi"] = np.maximum(lo_t[k], hi_t[k])
    daily["both_indep"] = p_a.to_numpy() * p_b.to_numpy()
    daily["both_frechet_lo"], daily["both_frechet_hi"] = f_lo, f_hi
    daily["mi_bits"] = mutual_information_bits(jt, p_a.to_numpy(), p_b.to_numpy())
    daily.index.name = "date"

    # ── live reading: the partial NY day's closing-window quote, if any ───────
    live = ticks.loc[tick_days > last_completed]
    has_live = False
    live_p, live_bid, live_ask = {}, {}, {}
    if not live.empty:
        dl_live = ix.daily_long(live)
        q_live = closing_quotes(live)
        for nm in (a_name, b_name):
            try:
                live_p[nm] = float(dl_live.xs(nm, level="candidate")["last_px"].iloc[-1])
                row = q_live.xs(nm, level="candidate")[["bid", "ask"]].iloc[-1]
                live_bid[nm], live_ask[nm] = float(row["bid"]), float(row["ask"])
            except (KeyError, IndexError):
                pass
        has_live = a_name in live_p and b_name in live_p
    live_date = tick_days[-1] if has_live else None

    def quote_range(col: str, name: str, price: float) -> tuple[float, float]:
        """price ± half the spread of the most recent closing quote (live
        first, else within QUOTE_LOOKBACK days), floored at half a tick."""
        if has_live and np.isfinite(live_bid.get(name, np.nan)) and np.isfinite(live_ask.get(name, np.nan)):
            half = 0.5 * (live_ask[name] - live_bid[name])
        else:
            q = daily[[f"{col}_bid", f"{col}_ask"]].dropna().iloc[-QUOTE_LOOKBACK:]
            half = 0.5 * float((q[f"{col}_ask"] - q[f"{col}_bid"]).iloc[-1]) if len(q) else 0.0
        half = max(half, HALF_TICK)
        lo, hi = max(price - half, 0.0), min(price + half, 1.0)
        return round(lo, 4), round(hi, 4)

    # ── headline: live through the latest tick, else the last completed close ─
    last = daily.iloc[-1]
    M = round(live_p.get(a_name, float(last["p_a"])) if has_live else float(last["p_a"]), 4)
    Nn = round(live_p.get(b_name, float(last["p_b"])) if has_live else float(last["p_b"]), 4)
    a_rng, b_rng = quote_range("a", a_name, M), quote_range("b", b_name, Nn)

    head = joint_table(M, Nn, rho)
    # corner search: every combination of each marginal's quote and ρ̂'s interval
    # end-points (each outcome is monotone in all three arguments)
    corners = joint_table(
        np.array([a_rng[0], a_rng[0], a_rng[1], a_rng[1]] * 2),
        np.array([b_rng[0], b_rng[1], b_rng[0], b_rng[1]] * 2),
        np.array([rho_lo] * 4 + [rho_hi] * 4))
    indep = joint_table(M, Nn, 0.0)
    fM = frechet_both(M, Nn)

    def _rng(k: str) -> tuple[float, float]:
        """Interval of outcome k across the corner search, always containing
        the point estimate."""
        lo, hi = float(np.nanmin(corners[k])), float(np.nanmax(corners[k]))
        return min(lo, float(head[k])), max(hi, float(head[k]))

    prev = {k: (float(daily[k].iloc[-2]) if len(daily) > 1 else float("nan")) for k in OUTCOMES}
    outcomes = {}
    for k in OUTCOMES:
        lo, hi = _rng(k)
        base = float(last[k]) if has_live else prev[k]      # last close (live) / prior close
        outcomes[k] = {"p": float(head[k]), "lo": lo, "hi": hi,
                       "close": float(last[k]), "prev": prev[k],
                       "change": float(head[k]) - base, "indep": float(indep[k])}

    # ── robustness: the same joint under other dependence estimates ───────────
    both_tr = traded[a_name].loc[dates].to_numpy()[1:] & traded[b_name].loc[dates].to_numpy()[1:]
    dz5 = (pd.Series(z_a).diff(5).dropna().to_numpy(), pd.Series(z_b).diff(5).dropna().to_numpy())
    dz21 = (pd.Series(z_a).diff(21).dropna().to_numpy(), pd.Series(z_b).diff(21).dropna().to_numpy())
    in_pair = (((pairs["a"] == a_name) & (pairs["b"] == b_name))
               | ((pairs["a"] == b_name) & (pairs["b"] == a_name))) if len(pairs) \
        else pd.Series(dtype=bool)
    pair_field = float(pairs.loc[in_pair, "rho"].iloc[0]) if in_pair.any() else float("nan")
    field_now = float(field.iloc[-1])
    alts = [("headline · daily probit innovations, full joint history", rho)]
    alts += [(f"long-run Newey–West, {L}-day bandwidth (bounce-robust)", longrun_corr(dz_a, dz_b, L))
             for L in HAC_BANDWIDTHS]
    alts += [
        ("both-traded days only (synchronized prints)", pearson(dz_a[1:][both_tr], dz_b[1:][both_tr])[0]),
        ("price scale (¢) instead of probit scale", pearson(dp_a, dp_b)[0]),
        ("5-day innovations, overlapping", pearson(*dz5)[0]),
        ("21-day innovations, overlapping", pearson(*dz21)[0]),
        ("trailing 180 days", pearson(dz_a[-180:], dz_b[-180:])[0]),
        ("field mean · every live contract in the event", field_now),
        ("pair ∙ field blend (50/50)", 0.5 * rho + 0.5 * field_now),
    ]
    robustness = [{"label": lab, "rho": _f(r, 4),
                   "p_both": _f(float(joint_table(M, Nn, round(r, 4))["both"]), 4) if np.isfinite(r) else None}
                  for lab, r in alts]

    # ── sensitivity grid: the four outcomes as functions of ρ at today's marginals ──
    grid = np.linspace(-1.0, 1.0, SENS_GRID)
    sens = joint_table(np.full(SENS_GRID, M), np.full(SENS_GRID, Nn), grid)
    sens_df = pd.DataFrame({"rho": grid, **{k: sens[k] for k in OUTCOMES}})

    cond = {"b_given_a": float(head["both"] / M), "b_given_not_a": float(head["b_only"] / (1.0 - M)),
            "a_given_b": float(head["both"] / Nn), "a_given_not_b": float(head["a_only"] / (1.0 - Nn))}
    pq = (float(head["both"]) * float(head["neither"])) / max(float(head["a_only"]) * float(head["b_only"]), 1e-300)
    year_ago = dates[-1] - pd.DateOffset(years=1)
    both_series = daily["both"].dropna()
    w52 = both_series.loc[both_series.index > year_ago]

    field_stats: dict = {}
    if len(pairs):
        pr = pairs["rho"].to_numpy()
        field_stats = {
            "n_pairs": int(len(pairs)), "n_members": int(len(members)),
            "mean": _f(float(pr.mean()), 4), "median": _f(float(np.median(pr)), 4),
            "lo": _f(float(np.nanquantile(field_boot, alpha / 2)), 4) if len(field_boot) else None,
            "hi": _f(float(np.nanquantile(field_boot, 1 - alpha / 2)), 4) if len(field_boot) else None,
            "q10": _f(float(np.nanquantile(pr, 0.10)), 4), "q90": _f(float(np.nanquantile(pr, 0.90)), 4),
            "min": _f(float(pr.min()), 4), "max": _f(float(pr.max()), 4),
            "pair_rho": _f(pair_field, 4), "pair_in_field": bool(np.isfinite(pair_field)),
            "pair_pct_rank": _f(100.0 * float((pr < pair_field).mean()), 1) if np.isfinite(pair_field) else None,
        }

    def _side(tkr: str, name: str, col: str, price: float, rng: tuple[float, float]) -> dict:
        s = daily[f"p_{col}"]
        prev_px = float(s.iloc[-2]) if len(s) > 1 else float("nan")
        return {"ticker": tkr, "name": name,
                "p": _f(price, 4), "close": _f(float(last[f"p_{col}"]), 4),
                "prev": _f(prev_px, 4),
                "change": _f(price - (float(last[f"p_{col}"]) if has_live else prev_px), 4),
                "bid": _f(rng[0], 4), "ask": _f(rng[1], 4),
                "n_traded_days": int(traded[name].sum()),
                "n_trades": int((ticks["market_ticker"] == tkr).sum()),
                "w52_high": _f(float(s.loc[s.index > year_ago].max()), 4),
                "w52_low": _f(float(s.loc[s.index > year_ago].min()), 4)}

    meta = load_meta()
    stats = {
        "event_ticker": STANDOFF_EVENT,
        "event_title": meta.get("title"),
        "rule": meta.get("rule_template"),
        "close_time": meta.get("close_time"),
        "resolution_date": STANDOFF_RESOLUTION_DATE,
        "days_to_deadline": int((pd.Timestamp(STANDOFF_RESOLUTION_DATE) - dates[-1]).days),
        "last_date": str(dates[-1].date()),
        "prev_date": str(dates[-2].date()) if len(dates) > 1 else None,
        "first_date": str(dates[0].date()),
        "has_live_intraday": bool(has_live),
        "live_date": str(live_date.date()) if has_live else None,
        "last_tick": str(ticks.index[-1].tz_convert(TZ)),
        "n_days": int(len(daily)), "n_joint_days": int(n_rho),
        "n_both_traded": int((daily["a_traded"] & daily["b_traded"]).sum()),
        "conf": CONF,
        "a": _side(a_tkr, a_name, "a", M, a_rng), "b": _side(b_tkr, b_name, "b", Nn, b_rng),
        "rho": _f(rho, 4), "rho_se": _f(rho_se, 4), "rho_lo": _f(rho_lo, 4),
        "rho_hi": _f(rho_hi, 4), "rho_n": int(n_rho), "rho_n_eff": _f(n_eff, 1),
        "rho_boot": {"B": BOOT_B, "L": BOOT_L, "seed": BOOT_SEED},
        "dp_both_per_rho": _f(float(bvn_pdf(norm_ppf(M), norm_ppf(Nn), rho)), 4),
        "outcomes": {k: {kk: _f(vv, 6) for kk, vv in outcomes[k].items()} for k in OUTCOMES},
        "frechet": {"both_lo": _f(float(fM[0]), 4), "both_hi": _f(float(fM[1]), 4)},
        "cond": {k: _f(v, 4) for k, v in cond.items()},
        "mi_bits": _f(mutual_information_bits({k: np.array(float(head[k])) for k in OUTCOMES},
                                              np.array(M), np.array(Nn))[()], 5),
        "yule_q": _f(float((math.sqrt(pq) - 1.0) / (math.sqrt(pq) + 1.0)), 4),
        "field": field_stats,
        "robustness": robustness,
        "w52": {"both_high": _f(float(w52.max()), 4), "both_low": _f(float(w52.min()), 4),
                "both_high_date": str(w52.idxmax().date()), "both_low_date": str(w52.idxmin().date())},
        "all_time": {"both_high": _f(float(both_series.max()), 4), "both_low": _f(float(both_series.min()), 4)},
        "params": {"probit_clip": PROBIT_CLIP, "rho_min_days": RHO_MIN_DAYS,
                   "hac_bandwidths": list(HAC_BANDWIDTHS),
                   "field_min_traded": FIELD_MIN_TRADED, "field_min_pair": FIELD_MIN_PAIR,
                   "field_price_band": list(FIELD_PRICE_BAND)},
    }
    if len(pairs):
        pairs.insert(0, "date", dates[-1])
    return daily, pairs, sens_df, stats


def _f(x, nd: int = 4):
    """JSON-safe float (None for NaN/inf)."""
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def build_and_write(full: bool = False, offline: bool = False) -> bool:
    """Refresh the event's trades (unless offline), rebuild, and persist the
    committed tick cache + app-facing outputs. Returns False if not buildable."""
    cache = load_cache()
    ticks = cache if offline else refresh_ticks(cache, full=full)
    if ticks is None or ticks.empty:
        return False
    daily, pairs, sens, stats = build_standoff(ticks)
    STANDOFF_PATHS["tick_cache"].parent.mkdir(parents=True, exist_ok=True)
    ticks.to_parquet(STANDOFF_PATHS["tick_cache"])
    daily.to_parquet(STANDOFF_PATHS["daily"])
    daily.to_csv(STANDOFF_PATHS["csv"])
    pairs.to_parquet(STANDOFF_PATHS["field"])
    sens.to_parquet(STANDOFF_PATHS["sens"])
    STANDOFF_PATHS["stats"].write_text(json.dumps(stats, indent=2) + "\n")
    o = stats["outcomes"]
    print(f"wrote standoff outputs → {STANDOFF_PATHS['daily'].parent}  "
          f"({len(ticks):,} trades · {len(daily)} days · last {stats['last_date']}"
          f"{'' if not stats['has_live_intraday'] else ' · live ' + stats['live_date']})\n"
          f"  P({stats['a']['name']} runs)={stats['a']['p']:.3f}  P({stats['b']['name']} runs)={stats['b']['p']:.3f}"
          f"  ρ={stats['rho']:+.3f} [{stats['rho_lo']:+.3f}, {stats['rho_hi']:+.3f}]\n"
          f"  both={o['both']['p']:.4f}  {stats['a']['name']} only={o['a_only']['p']:.4f}  "
          f"{stats['b']['name']} only={o['b_only']['p']:.4f}  neither={o['neither']['p']:.4f}"
          f"   (independence: both={o['both']['indep']:.4f} · Fréchet [{stats['frechet']['both_lo']:.3f}, "
          f"{stats['frechet']['both_hi']:.3f}])")
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="build the Vance–Rubio Standoff (VRS) joint distribution")
    ap.add_argument("--offline", action="store_true",
                    help="rebuild from the committed tick cache, no network")
    ap.add_argument("--bootstrap", action="store_true",
                    help="re-pull every contract's full history, ignoring the cache")
    args = ap.parse_args(argv)
    if not build_and_write(full=args.bootstrap, offline=args.offline):
        raise SystemExit("standoff build requires trades (run without --offline first)")


if __name__ == "__main__":
    main()
