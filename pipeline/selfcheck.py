"""Pipeline self-checks: sanity, mathematical invariants, DST safety,
and a network-backed idempotency check of the daily update.

  .venv/bin/python -m pipeline.selfcheck                          # sanity, all
  .venv/bin/python -m pipeline.selfcheck --idempotency --market d28vix
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from . import cache
from .config import CROSSMARKET_PATHS, MARKETS, REPO_ROOT, TZ, Market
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
    if bad:
        raise SystemExit(f"selfcheck problems: {list(bad)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
