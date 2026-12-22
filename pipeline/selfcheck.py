"""Pipeline self-checks: sanity, mathematical invariants, DST safety,
and a network-backed idempotency check of the daily update.

  .venv/bin/python -m pipeline.selfcheck                          # sanity, all
  .venv/bin/python -m pipeline.selfcheck --idempotency --market d28vix

Covers every market, the cross-market (X28) outputs, and the Vance–Rubio
Standoff (VRS) outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from . import cache
from .config import (CANDIDATE_PATHS, CROSSMARKET_PATHS, MARKETS, REPO_ROOT,
                     STANDOFF_PATHS, TZ, Market)
from .update import update

CHECKED_FILES = ["kxvix", "panel_daily", "dollars_daily", "tick_cache",
                 "db_daily", "db_hourly", "db_vol_daily", "db_vol_hourly",
                 "stats", "meta", "panel_hourly_tail"]


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tracked(path) -> bool:
    """Is the file tracked by git? True when git can't say (not a repo)."""
    try:
        r = subprocess.run(["git", "ls-files", "--error-unmatch", "--",
                            str(path)], cwd=REPO_ROOT, capture_output=True)
    except OSError:
        return True
    return r.returncode != 1       # 1 is git's one definitive "not in the index"


def dst_fallback_check() -> list[str]:
    """Synthetic test verifying UTC hourly storage & splice survive a November
    America/New_York DST fall-back (duplicate 01:00 local wall-clock hour)
    without AmbiguousTimeError."""
    problems: list[str] = []
    try:
        idx_a = pd.date_range("2026-10-31 00:00", "2026-11-02 04:00",
                              freq="1h", tz="UTC")
        idx_b = pd.date_range("2026-11-01 04:00", "2026-11-03 00:00",
                              freq="1h", tz="UTC")
        win_ts = pd.Timestamp("2026-11-01 04:00", tz="UTC")
        fa = pd.DataFrame({"E": np.linspace(70, 72, len(idx_a))}, index=idx_a)
        fb = pd.DataFrame({"E": np.linspace(72, 74, len(idx_b))}, index=idx_b)
        fa = cache._ensure_utc_index(fa)
        fb = cache._ensure_utc_index(fb)
        spliced = pd.concat([fa.loc[fa.index < win_ts], fb]).sort_index()
        if not spliced.index.is_unique or not spliced.index.is_monotonic_increasing:
            problems.append("DST check: spliced UTC index not unique/monotonic")
        # Convert to NY display without re-localizing back
        ny_disp = spliced.index.tz_convert(TZ)
        if len(ny_disp) != len(spliced):
            problems.append("DST check: NY tz_convert changed row count")
    except Exception as e:
        problems.append(f"DST fall-back check FAILED: {type(e).__name__}: {e}")
    return problems


def sanity(m: Market) -> list[str]:
    """Value-range / continuity / invariant / consistency checks on committed cache."""
    p = m.paths
    problems: list[str] = []
    missing = [k for k in ["panel_daily", "dollars_daily", "db_daily", "db_hourly",
                           "db_vol_daily", "db_vol_hourly", "panel_hourly_tail",
                           "stats", "tick_cache"]
               if not p[k].exists()]
    if missing:
        return [f"missing cache files: {missing}"]

    series = pd.read_parquet(p["db_daily"])
    dollars_daily = pd.read_parquet(p["dollars_daily"])
    vol_daily = pd.read_parquet(p["db_vol_daily"])
    hourly = pd.read_parquet(p["db_hourly"])
    vol_hourly = pd.read_parquet(p["db_vol_hourly"])
    pht = pd.read_parquet(p["panel_hourly_tail"])
    ticks = pd.read_parquet(p["tick_cache"])
    stats = json.loads(p["stats"].read_text())

    n = m.index_name
    E, V = series[f"{n}_E"], series[f"{n}_V"]
    RV30, RV7 = series[f"{n}_RV30"], series[f"{n}_RV7"]
    H_bits = series["entropy_bits"]

    # 1. Calendar continuity & 1-to-1 daily volume alignment
    if series.index.tz is not None:
        problems.append("daily index must be naive NY calendar dates")
    if not E.index.is_monotonic_increasing:
        problems.append("daily index not sorted")
    gaps = E.index.to_series().diff().dropna()
    if len(gaps) and (gaps != pd.Timedelta(days=1)).any():
        problems.append(f"daily calendar gaps ({int((gaps != pd.Timedelta(days=1)).sum())} days)")
    if vol_daily.index.tz is not None:
        problems.append("db_vol_daily index must be naive NY calendar dates")
    if not vol_daily.index.equals(series.index):
        problems.append(f"db_vol_daily calendar mismatch (len {len(vol_daily)} vs {len(series)})")

    # 2. Zero NaNs in dollars_daily
    n_dl_nans = int(dollars_daily.isna().to_numpy().sum())
    if n_dl_nans > 0:
        problems.append(f"dollars_daily has {n_dl_nans} NaN cells")

    # 3. Value ranges & strict mathematical invariants
    if not E.dropna().between(0.0, 100.0).all():
        problems.append("E out of [0, 100]")
    if not V.dropna().between(0.0, 100.0).all():
        problems.append("V out of [0, 100]")
    if ((V - E).dropna() > 1e-9).any():
        problems.append("Jensen invariant violated: V > E")
    expected_E = 100.0 * (1.0 - np.exp(-H_bits * np.log(2.0)))
    if not np.allclose(E.dropna().to_numpy(), expected_E.dropna().to_numpy(),
                       rtol=1e-9, atol=1e-9):
        problems.append("E != 100*(1 - exp(-H_nats))")
    if (RV30.dropna() < 0).any() or (RV7.dropna() < 0).any():
        problems.append("negative RV30 or RV7")
    for tcol in (f"{n}_T30", f"{n}_T7"):
        if tcol not in series.columns:
            problems.append(f"missing {tcol} column")
        elif (series[tcol].dropna() < 0).any():
            problems.append(f"negative {tcol}")
    if "other_mass" in series.columns and not series["other_mass"].dropna().between(0.0, 1.0).all():
        problems.append("other_mass out of [0, 1]")
    if len(E) < 30:
        problems.append(f"series suspiciously short ({len(E)} days)")

    # 4. Completed-day cutoff: daily series must not include today's incomplete NY day
    today_ny = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    if E.index[-1] >= today_ny:
        problems.append(f"daily series includes incomplete today ({E.index[-1].date()})")

    # 5. UTC hourly alignment & continuity (DST-safe)
    for label, frame in (("db_hourly", hourly), ("db_vol_hourly", vol_hourly),
                         ("panel_hourly_tail", pht)):
        if frame.empty:
            problems.append(f"{label} empty")
            continue
        if frame.index.tz is None or str(frame.index.tz) != "UTC":
            problems.append(f"{label} index tz is {frame.index.tz}, expected UTC")
        if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            problems.append(f"{label} index not strictly monotonic unique")
        h_gaps = frame.index.to_series().diff().dropna()
        if len(h_gaps) and (h_gaps != pd.Timedelta(hours=1)).any():
            problems.append(f"{label} has {int((h_gaps != pd.Timedelta(hours=1)).sum())} non-1h gaps")

    if not hourly.empty and not vol_hourly.empty and not hourly.index.equals(vol_hourly.index):
        problems.append(f"db_hourly vs db_vol_hourly index mismatch ({len(hourly)} vs {len(vol_hourly)})")
    if not hourly.empty and not pht.empty and not hourly.index.equals(pht.index):
        problems.append(f"db_hourly vs panel_hourly_tail index mismatch ({len(hourly)} vs {len(pht)})")

    # 6. Stats consistency with completed daily + live hourly series
    if stats["last_date"] != str(E.index[-1].date()):
        problems.append(f"stats last_date {stats['last_date']} != daily last {E.index[-1].date()}")
    if stats.get("has_live_intraday"):
        expected_last = round(float(hourly[f"{n}_E"].dropna().iloc[-1]), 2)
        if stats["last_value"] != expected_last:
            problems.append(f"stats live last_value {stats['last_value']} != hourly last {expected_last}")
        if stats["prev_value"] != round(float(E.dropna().iloc[-1]), 2):
            problems.append("stats prev_value != last completed daily close")
    else:
        if stats["last_value"] != round(float(E.dropna().iloc[-1]), 2):
            problems.append("stats last_value != daily close")
    if not (stats["low"] - 1e-9 <= stats["last_value"] <= stats["high"] + 1e-9):
        problems.append(f"stats last_value {stats['last_value']} outside [low={stats['low']}, high={stats['high']}]")
    if not (stats["low"] - 1e-9 <= stats["open"] <= stats["high"] + 1e-9):
        problems.append(f"stats open {stats['open']} outside [low={stats['low']}, high={stats['high']}]")
    if stats.get("n_trades_total", 0) <= 0:
        problems.append("stats n_trades_total missing")

    # 7. Freshness
    age = (today_ny - E.index[-1]).days
    if age > 3:
        problems.append(f"stale: last_date {E.index[-1].date()} is {age}d old")

    # 8. Tick cache checks
    if ticks.empty:
        problems.append("tick cache empty")
    else:
        if "taker_side" not in ticks.columns:
            problems.append("tick cache missing taker_side column")
        tick_day = ticks.index[-1].tz_convert(TZ).normalize().tz_localize(None)
        if tick_day < E.index[-1]:
            problems.append("tick cache does not reach the series last completed day")
        if stats["n_trades_total"] < len(ticks):
            problems.append(f"trade counter reset: n_trades_total "
                            f"{stats['n_trades_total']:,} < {len(ticks):,} trades "
                            f"in the tick cache")

    # 9. Git tracking check
    untracked = [k for k in CHECKED_FILES
                 if p[k].exists() and not _tracked(p[k])]
    if untracked:
        problems.append(f"cache files not tracked by git: {untracked}")

    return problems


def crossmarket_sanity() -> list[str]:
    """Verify cross-market decomposition & electability invariants."""
    problems: list[str] = []
    missing = [k for k, path in CROSSMARKET_PATHS.items() if not path.exists()]
    if missing:
        return [f"missing cross-market files: {missing}"]
    df = pd.read_parquet(CROSSMARKET_PATHS["daily"])
    stats = json.loads(CROSSMARKET_PATHS["stats"].read_text())
    if df.empty:
        return ["cross-market daily frame empty"]
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        problems.append("cross-market index not strictly monotonic unique")
    # Exact chain-rule identity: H_total == H_bloc + H_within
    err = (df["H_total"] - (df["H_bloc"] + df["H_within"])).abs().max()
    if err > 1e-9:
        problems.append(f"chain-rule identity violated: max |err| = {err:.2e}")
    if not df["H_2party"].dropna().between(0.0, 1.0 + 1e-9).all():
        problems.append("H_2party out of [0, 1] bit")
    for col in ("elect_kl_comb", "elect_kl_dem", "elect_kl_rep"):
        if (df[col].dropna() < -1e-12).any():
            problems.append(f"negative {col}")
    if stats["last_date"] != str(df.index[-1].date()):
        problems.append("cross-market stats last_date != daily last")
    untracked = [k for k, path in CROSSMARKET_PATHS.items()
                 if path.exists() and not _tracked(path)]
    if untracked:
        problems.append(f"cross-market files not tracked by git: {untracked}")
    return problems


def standoff_sanity() -> list[str]:
    """Vance–Rubio Standoff (VRS): numeric identities of the Gaussian tools,
    2×2 bookkeeping, Fréchet envelope, panel/quote consistency, stats↔daily
    agreement, freshness, determinism and git tracking."""
    from statistics import NormalDist                 # stdlib reference

    from . import standoff as so
    problems: list[str] = []
    missing = [k for k in ("daily", "stats", "field", "sens", "tick_cache")
               if not STANDOFF_PATHS[k].exists()]
    if missing:
        return [f"missing standoff files: {missing}"]

    # 1. Gaussian tools vs the stdlib reference and exact identities
    nd = NormalDist()                                 # scalar-only API
    cdf = np.vectorize(nd.cdf)
    g = np.linspace(-6.0, 6.0, 241)
    if np.max(np.abs(so.norm_cdf(g) - cdf(g))) > 1e-14:
        problems.append("norm_cdf != statistics.NormalDist.cdf (1e-14)")
    u = np.linspace(1e-12, 1 - 1e-12, 241)
    if np.max(np.abs(so.norm_ppf(u) - np.vectorize(nd.inv_cdf)(u))) > 1e-12:
        problems.append("norm_ppf != statistics.NormalDist.inv_cdf (1e-12)")
    ab = np.linspace(-3.5, 3.5, 15)
    A, B = np.meshgrid(ab, ab, indexing="ij")
    rhos = np.linspace(-0.999, 0.999, 31)
    fa, fb = cdf(A), cdf(B)
    checks = {
        "Φ₂(a,b;0) ≠ Φ(a)Φ(b)": float(np.max(np.abs(so.bvn_cdf(A, B, 0.0) - fa * fb))),
        "Φ₂(0,0;ρ) ≠ 1/4 + asin(ρ)/2π": float(np.max(np.abs(
            so.bvn_cdf(np.zeros_like(rhos), np.zeros_like(rhos), rhos)
            - (0.25 + np.arcsin(rhos) / (2 * np.pi))))),
        "Φ₂(a,b;ρ) + Φ₂(a,−b;−ρ) ≠ Φ(a)": float(np.max(np.abs(
            so.bvn_cdf(A[..., None], B[..., None], rhos[None, None, :])
            + so.bvn_cdf(A[..., None], -B[..., None], -rhos[None, None, :]) - fa[..., None]))),
        "Φ₂(a,b;1) ≠ Φ(min(a,b))": float(np.max(np.abs(so.bvn_cdf(A, B, 1.0) - np.minimum(fa, fb)))),
        "Φ₂(a,b;−1) ≠ max(Φ(a)+Φ(b)−1, 0)": float(np.max(np.abs(
            so.bvn_cdf(A, B, -1.0) - np.maximum(fa + fb - 1.0, 0.0)))),
    }
    for name, err in checks.items():
        if not np.isfinite(err) or err > 1e-12:
            problems.append(f"{name} (max err {err:.1e})")

    # 2. Daily frame: calendar, envelope, bookkeeping
    df = pd.read_parquet(STANDOFF_PATHS["daily"])
    sens = pd.read_parquet(STANDOFF_PATHS["sens"])
    pairs = pd.read_parquet(STANDOFF_PATHS["field"])
    stats = json.loads(STANDOFF_PATHS["stats"].read_text())
    if df.empty:
        return ["standoff daily frame empty"]
    if df.index.tz is not None:
        problems.append("standoff daily index must be naive NY calendar dates")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        problems.append("standoff daily index not strictly monotonic unique")
    gaps = df.index.to_series().diff().dropna()
    if len(gaps) and (gaps != pd.Timedelta(days=1)).any():
        problems.append("standoff daily calendar has gaps")
    today_ny = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    if df.index[-1] >= today_ny:
        problems.append(f"standoff daily includes incomplete today ({df.index[-1].date()})")
    if (today_ny - df.index[-1]).days > 3:
        problems.append(f"standoff stale: last_date {df.index[-1].date()}")

    ok = df["both"].notna()
    tot = df.loc[ok, list(so.OUTCOMES)].sum(axis=1)
    if float((tot - 1.0).abs().max()) > 1e-9:
        problems.append("standoff outcomes do not sum to 1")
    if float((df.loc[ok, "a_only"] - (df.loc[ok, "p_a"] - df.loc[ok, "both"])).abs().max()) > 1e-12:
        problems.append("a_only ≠ p_a − both")
    if float((df.loc[ok, "b_only"] - (df.loc[ok, "p_b"] - df.loc[ok, "both"])).abs().max()) > 1e-12:
        problems.append("b_only ≠ p_b − both")
    if (df.loc[ok, list(so.OUTCOMES)] < -1e-12).any().any() or (df.loc[ok, list(so.OUTCOMES)] > 1 + 1e-12).any().any():
        problems.append("standoff outcome outside [0, 1]")
    outside = ((df.loc[ok, "both"] < df.loc[ok, "both_frechet_lo"] - 1e-9)
               | (df.loc[ok, "both"] > df.loc[ok, "both_frechet_hi"] + 1e-9))
    if outside.any():
        problems.append("P(both) outside its Fréchet–Hoeffding envelope")
    if float((df.loc[ok, "both_frechet_lo"] - np.maximum(0.0, df.loc[ok, "p_a"] + df.loc[ok, "p_b"] - 1.0)).abs().max()) > 1e-12:
        problems.append("Fréchet lower bound mismatch")
    if float((df.loc[ok, "both_indep"] - df.loc[ok, "p_a"] * df.loc[ok, "p_b"]).abs().max()) > 1e-12:
        problems.append("both_indep ≠ p_a·p_b")
    if df["rho"].dropna().between(-1.0, 1.0).all() is False:
        problems.append("rho outside [−1, 1]")
    bad_band = ((df["rho"] < df["rho_lo"] - 1e-12) | (df["rho"] > df["rho_hi"] + 1e-12)).dropna()
    if bad_band.any():
        problems.append("rho outside its own band")
    for k in so.OUTCOMES:
        bad = ((df[k] < df[f"{k}_lo"] - 1e-12) | (df[k] > df[f"{k}_hi"] + 1e-12)).dropna()
        if bad.any():
            problems.append(f"{k} outside [lo, hi]")
    if (df["mi_bits"].dropna() < -1e-12).any():
        problems.append("negative mutual information")

    # 3. Quotes agree with the denoised close (mid = (bid+ask)/2 on quoted days)
    for col in ("a", "b"):
        q = df.dropna(subset=[f"{col}_bid", f"{col}_ask"])
        if len(q):
            err = float(((q[f"{col}_bid"] + q[f"{col}_ask"]) / 2.0 - q[f"p_{col}"]).abs().max())
            if err > 1e-9:
                problems.append(f"{col}: close ≠ midpoint of closing quote (max err {err:.1e})")
        if (df[f"p_{col}"].dropna() < 0).any() or (df[f"p_{col}"].dropna() > 1).any():
            problems.append(f"{col} marginal outside [0, 1]")

    # 4. Sensitivity grid: monotone, endpoints = Fréchet bounds, ρ=0 = independence
    if not (np.all(np.diff(sens["both"]) >= -1e-12) and np.all(np.diff(sens["neither"]) >= -1e-12)
            and np.all(np.diff(sens["a_only"]) <= 1e-12) and np.all(np.diff(sens["b_only"]) <= 1e-12)):
        problems.append("sensitivity grid not monotone in ρ")
    M, N = stats["a"]["p"], stats["b"]["p"]
    if abs(float(sens["both"].iloc[0]) - max(0.0, M + N - 1.0)) > 1e-9 or abs(float(sens["both"].iloc[-1]) - min(M, N)) > 1e-9:
        problems.append("sensitivity endpoints ≠ Fréchet bounds")
    mid = sens.iloc[(sens["rho"].abs()).idxmin()]
    if abs(float(mid["both"]) - M * N) > 1e-9:
        problems.append("sensitivity at ρ=0 ≠ independence")

    # 5. Stats ↔ daily ↔ cache (stats are published to 4 dp for marginals/ρ and
    #    6 dp for outcomes, so every headline number reproduces from the others)
    if stats["last_date"] != str(df.index[-1].date()):
        problems.append("standoff stats last_date != daily last")
    jt = so.joint_table(np.array(M), np.array(N), np.array(stats["rho"]))
    indep = so.joint_table(M, N, 0.0)
    for k in so.OUTCOMES:
        if abs(float(jt[k]) - stats["outcomes"][k]["p"]) > 1e-5:
            problems.append(f"stats {k} ≠ joint_table(marginals, rho)")
        o = stats["outcomes"][k]
        if not (o["lo"] - 1e-12 <= o["p"] <= o["hi"] + 1e-12):
            problems.append(f"stats {k} outside its interval")
        if abs(o["close"] - float(df[k].iloc[-1])) > 1e-5:
            problems.append(f"stats {k} close != daily last {k}")
        if abs(o["indep"] - float(indep[k])) > 1e-5:
            problems.append(f"stats {k} indep benchmark mismatch")
    if abs(sum(stats["outcomes"][k]["p"] for k in so.OUTCOMES) - 1.0) > 1e-5:
        problems.append("stats outcomes do not sum to 1")
    if not (stats["rho_lo"] <= stats["rho"] <= stats["rho_hi"]):
        problems.append("stats rho outside its own interval")
    f = stats["field"]
    if f.get("pair_in_field") and abs(f["pair_rho"] - stats["rho"]) > 1e-4:
        problems.append("field pair rho != headline rho")
    if len(pairs) != f.get("n_pairs", 0):
        problems.append("field pairs frame length != stats n_pairs")
    if len(pairs) and not pairs["rho"].between(-1.0, 1.0).all():
        problems.append("field pair rho outside [−1, 1]")

    # 6. Determinism: the build is a pure function of the committed tick cache
    #    plus the build's calendar day (the NY day still running at refresh
    #    time is excluded; a day later that same day counts as complete), so
    #    rebuild as of both states and require the refresh's own one to match
    ticks = so.load_cache()
    if ticks is None or ticks.empty:
        problems.append("standoff tick cache empty")
    else:
        last = pd.Timestamp(stats["last_tick"])
        rebuilds = [so.build_standoff(ticks, now_utc=now)[3]
                    for now in (last, last + pd.Timedelta(days=1))]
        again = so.build_standoff(ticks, now_utc=last)[3]
        if json.dumps(rebuilds[0], sort_keys=True) != json.dumps(again, sort_keys=True):
            problems.append("standoff build not deterministic (two rebuilds differ)")
        s1 = next((s for s in rebuilds if s["last_date"] == stats["last_date"]), None)
        if s1 is None:
            problems.append(f"stats last_date {stats['last_date']} matches no rebuild "
                            f"({' / '.join(s['last_date'] for s in rebuilds)})")
            s1 = rebuilds[0]
        if s1["rho"] != stats["rho"]:
            problems.append(f"stats rho {stats['rho']} != rebuild from cache {s1['rho']}")
        if abs(s1["outcomes"]["both"]["close"] - stats["outcomes"]["both"]["close"]) > 1e-9:
            problems.append("stats differ from rebuild from the committed cache")

    # 7. Git tracking
    untracked = [k for k, path in STANDOFF_PATHS.items()
                 if path.exists() and not _tracked(path)]
    if untracked:
        problems.append(f"standoff files not tracked by git: {untracked}")
    return problems


def candidate_sanity() -> list[str]:
    """Verify the Candidate Entropy (CE) invariants (D20)."""
    from . import candidate as ce

    problems: list[str] = []
    missing = [k for k, path in CANDIDATE_PATHS.items() if not path.exists()]
    if missing:
        return [f"missing candidate files: {missing}"]
    daily = pd.read_parquet(CANDIDATE_PATHS["daily"])
    share = pd.read_parquet(CANDIDATE_PATHS["share"])
    rho = pd.read_parquet(CANDIDATE_PATHS["rho"])
    dep = pd.read_parquet(CANDIDATE_PATHS["dep"])
    one = pd.read_parquet(CANDIDATE_PATHS["one"])
    stats = json.loads(CANDIDATE_PATHS["stats"].read_text())
    if daily.empty:
        return ["candidate daily table empty"]

    # 1. Exact identity: bits to the presidency = bits to the nomination + bits
    #    to the general given it, wherever the conditional odds are published —
    #    and only above the liquidity floor, inside [0, 1]
    pub = daily["q"].notna()
    err = (daily["bits_pres"] - daily["bits_nom"] - daily["bits_gn"])[pub].abs().max()
    if not pub.any() or err > 1e-5:
        problems.append(f"bit identity violated: max |err| {err:.1e} over {int(pub.sum())} rows")
    if (daily.loc[pub, "p_nom"] < ce.Q_MIN_P).any():
        problems.append("P(pres | nom) published below the liquidity floor")
    if not daily.loc[pub, "q"].between(0.0, 1.0).all():
        problems.append("P(pres | nom) outside [0, 1]")

    # 2. The entropy each candidate carries adds up to the published race
    #    entropy, on every day
    for race, key in (("D", "d28vix"), ("R", "r28vix"), ("G", "g28vix")):
        cols = [c for c in share.columns if c.startswith(f"{race}|")]
        H = pd.read_parquet(MARKETS[key].paths["db_daily"])["entropy_bits"]
        both = pd.concat([share[cols].sum(axis=1), H], axis=1).dropna()
        err = float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max()) if len(both) else float("nan")
        if not len(both) or err > 1e-5:
            problems.append(f"{race} carried shares != entropy_bits (max |err| {err:.1e})")

    # 3. Every dependence estimate is a correlation inside its interval
    r = rho[[c for c in rho.columns if not c.endswith("|n")]].astype("float32")
    if len(r) and (r.abs() > 1.0 + 1e-6).to_numpy().any():
        problems.append("pair rho outside [−1, 1]")
    for col in ("a_on_b", "b_on_a"):                # a candidate's unique share of another's moves
        v = dep[col].dropna()
        if len(v) and not v.between(0.0, 1.0 + 1e-9).all():
            problems.append(f"dep {col} outside [0, 1]")
    for col in ("rho", "lo", "hi", "rho_partial"):
        v = dep[col].dropna()
        if len(v) and not v.between(-1.0 - 1e-6, 1.0 + 1e-6).all():
            problems.append(f"dep {col} outside [−1, 1]")
    fin = dep.dropna(subset=["rho", "lo", "hi"])
    if len(fin) and ((fin["lo"] > fin["rho"] + 1e-9) | (fin["rho"] > fin["hi"] + 1e-9)).any():
        problems.append("a dep interval does not bracket its estimate")
    r2 = one["r2"].dropna()
    if len(r2) and not r2.between(0.0, 1.0 + 1e-9).all():
        problems.append("R² outside [0, 1]")

    # 4. The summary agrees with the tables
    if stats["last_date"] != str(daily.index[-1].date()):
        problems.append("candidate stats last_date != daily last")
    board = pd.DataFrame(stats["board"]).set_index("candidate")
    snap = daily.loc[daily.index[-1]].set_index("candidate")
    err = (board["p_pres"].astype(float)
           - snap.loc[board.index, "p_pres"].astype(float)).abs().max()
    if err > 1e-5:
        problems.append(f"board p_pres != daily snapshot (max |err| {err:.1e})")

    # 5. Determinism: a pure function of the committed panels, and not stale
    o1, o2 = ce.build_candidate(), ce.build_candidate()
    if o1 is None or o2 is None:
        problems.append("candidate build returned None")
    else:
        same = (json.dumps(o1["stats"], sort_keys=True) == json.dumps(o2["stats"], sort_keys=True)
                and all(o1[k].equals(o2[k]) for k in ("daily", "share", "rho", "dep", "one")))
        if not same:
            problems.append("candidate build not deterministic (two rebuilds differ)")
        fresh = o1["stats"]
        if (fresh["last_date"] != stats["last_date"]
                or any(fresh["races"][r]["H"] != stats["races"][r]["H"] for r in fresh["races"])):
            problems.append(f"committed outputs stale: built {stats['last_date']}, "
                            f"panels now end {fresh['last_date']}")

    # 6. Git tracking
    untracked = [k for k, path in CANDIDATE_PATHS.items()
                 if path.exists() and not _tracked(path)]
    if untracked:
        problems.append(f"candidate files not tracked by git: {untracked}")
    return problems


def idempotency(m: Market) -> list[str]:
    """update() twice; the second run must produce byte-identical outputs
    unless new trades landed mid-check."""
    problems: list[str] = []
    print(f"── idempotency {m.key}: update → snapshot → update → compare")
    update(m)                                        # first refresh
    before = {k: _sha(m.paths[k]) for k in CHECKED_FILES if m.paths[k].exists()}
    ticks_a = pd.read_parquet(m.paths["tick_cache"])
    update(m)                                        # second refresh, same inputs?
    after = {k: _sha(m.paths[k]) for k in CHECKED_FILES if m.paths[k].exists()}
    ticks_b = pd.read_parquet(m.paths["tick_cache"])

    if before.get("tick_cache") == after.get("tick_cache"):
        diffs = [k for k in before if before[k] != after.get(k)]
        if diffs:
            problems.append(f"NOT byte-stable with identical ticks: {diffs}")
        else:
            print(f"✓ {m.key}: {len(before)} files byte-identical across runs")
    else:
        problems.append(
            f"indeterminate: {len(ticks_b) - len(ticks_a):,} new trades landed "
            f"during the check — rerun when the market is quiet")
    return problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="CoBOE pipeline self-checks")
    ap.add_argument("--market", choices=sorted(MARKETS))
    ap.add_argument("--idempotency", action="store_true",
                    help="run the network-backed idempotency check")
    args = ap.parse_args(argv)

    keys = ([args.market] if args.market
            else [k for k in MARKETS if MARKETS[k].paths["panel_daily"].exists()])
    if not keys:
        raise SystemExit("no bootstrapped markets to check")

    bad = {}
    if not args.idempotency:
        dst_probs = dst_fallback_check()
        print(("✓ " if not dst_probs else "✗ ") + "DST fall-back UTC splice check")
        for prob in dst_probs:
            print(f"    - {prob}")
        if dst_probs:
            bad["dst"] = dst_probs

    for k in keys:
        problems = (idempotency(MARKETS[k]) if args.idempotency
                    else sanity(MARKETS[k]))
        print(("✓ " if not problems else "✗ ") + k + ("" if args.idempotency else " sanity"))
        for prob in problems:
            print(f"    - {prob}")
        if problems:
            bad[k] = problems
    if not args.idempotency and not args.market:
        cm_probs = crossmarket_sanity()
        print(("✓ " if not cm_probs else "✗ ") + "cross-market sanity")
        for prob in cm_probs:
            print(f"    - {prob}")
        if cm_probs:
            bad["crossmarket"] = cm_probs
        so_probs = standoff_sanity()
        print(("✓ " if not so_probs else "✗ ") + "standoff sanity")
        for prob in so_probs:
            print(f"    - {prob}")
        if so_probs:
            bad["standoff"] = so_probs
        ce_probs = candidate_sanity()
        print(("✓ " if not ce_probs else "✗ ") + "candidate sanity")
        for prob in ce_probs:
            print(f"    - {prob}")
        if ce_probs:
            bad["candidate"] = ce_probs
    if bad:
        raise SystemExit(f"selfcheck problems: {list(bad)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
