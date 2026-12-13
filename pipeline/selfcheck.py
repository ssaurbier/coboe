"""Pipeline self-checks (spec 2 §7): sanity over the committed caches,
plus a network-backed idempotency check of the daily update.

  .venv/bin/python -m pipeline.selfcheck                          # sanity, all
  .venv/bin/python -m pipeline.selfcheck --idempotency --market d28vix

The D28VIX parity test (fresh rebuild vs the notebook's legacy outputs)
runs automatically inside bootstrap as a write-blocking gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from . import cache
from .config import MARKETS, REPO_ROOT, TZ, Market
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


def sanity(m: Market) -> list[str]:
    """Value-range / continuity / consistency checks on the committed cache."""
    p = m.paths
    problems: list[str] = []
    missing = [k for k in ["panel_daily", "db_daily", "db_hourly", "db_vol_daily",
                          "db_vol_hourly", "stats", "tick_cache"]
               if not p[k].exists()]
    if missing:
        return [f"missing cache files: {missing}"]

    series = pd.read_parquet(p["db_daily"])
    E, V = series[f"{m.index_name}_E"], series[f"{m.index_name}_V"]
    RV = series[f"{m.index_name}_RV30"]
    n = m.index_name

    # calendar continuity
    if not E.index.is_monotonic_increasing:
        problems.append("daily index not sorted")
    gaps = E.index.to_series().diff().dropna()
    if len(gaps) and (gaps != pd.Timedelta(days=1)).any():
        problems.append(f"daily calendar gaps ({int((gaps != pd.Timedelta(days=1)).sum())} days)")

    # value ranges (NaN allowed only at the head of RV)
    if not E.dropna().between(0, 100).all():
        problems.append("E out of [0, 100]")
    if not V.dropna().between(0, 100).all():
        problems.append("V out of [0, 100]")
    if (RV.dropna() < 0).any():
        problems.append("negative RV30")
    if len(E) < 30:
        problems.append(f"series suspiciously short ({len(E)} days)")

    # stats ↔ series consistency
    stats = json.loads(p["stats"].read_text())
    if stats["last_value"] != round(float(E.dropna().iloc[-1]), 2):
        problems.append("stats last_value != daily close")
    if stats["n_priced"] != int(series["n_priced"].iloc[-1]):
        problems.append("stats n_priced != series n_priced")
    if stats["last_date"] != str(E.index[-1].date()):
        problems.append("stats last_date != series last date")
    if stats.get("n_trades_total", 0) <= 0:
        problems.append("stats n_trades_total missing")

    # hourly: non-empty, tz-aware, and the last session closes near the daily
    hourly = pd.read_parquet(p["db_hourly"])
    if hourly.empty:
        problems.append("hourly series empty")
    else:
        if hourly.index.tz is None:
            problems.append("hourly index not tz-aware")
        last_day = pd.Timestamp(stats["last_date"]).tz_localize(TZ)
        day_mask = hourly.index.tz_convert(TZ).normalize() == last_day
        day = hourly.loc[day_mask]
        if not day.empty:
            diff = abs(float(day[f"{n}_E"].iloc[-1]) - float(E.dropna().iloc[-1]))
            if diff > 1.5:
                problems.append(f"hourly close vs daily close differ by {diff:.2f}")
        elif pd.Timestamp.now(tz=TZ).date() == last_day.date():
            problems.append("hourly has no rows for the last session")

    # freshness
    age = (pd.Timestamp.now(tz=TZ).date() - E.index[-1].date()).days
    if age > 3:
        problems.append(f"stale: last_date {E.index[-1].date()} is {age}d old")

    # tick cache reaches the last day
    ticks = pd.read_parquet(p["tick_cache"])
    if ticks.empty:
        problems.append("tick cache empty")
    else:
        tick_day = ticks.index[-1].tz_convert(TZ).normalize().tz_localize(None)
        if tick_day < E.index[-1] - pd.Timedelta(days=1):
            problems.append("tick cache does not reach the series last day")

    # the cumulative trade count can never sit below the trades still in the
    # window cache — a count below it was reset (cache_meta.json went missing)
    if stats["n_trades_total"] < len(ticks):
        problems.append(f"trade counter reset: n_trades_total "
                        f"{stats['n_trades_total']:,} < {len(ticks):,} trades "
                        f"in the tick cache")

    # every cache file must be tracked by git — a fresh clone (the GitHub
    # Actions runner) has only what is committed
    untracked = [k for k in CHECKED_FILES
                 if p[k].exists() and not _tracked(p[k])]
    if untracked:
        problems.append(f"cache files not tracked by git (absent on a fresh "
                        f"clone): {untracked}")

    return problems


def idempotency(m: Market) -> list[str]:
    """update() twice; the second run must produce byte-identical outputs
    unless new trades landed mid-check (in which case: indeterminate, rerun)."""
    problems: list[str] = []
    print(f"── idempotency {m.key}: update → snapshot → update → compare")
    update(m)                                        # first refresh
    before = {k: _sha(m.paths[k]) for k in CHECKED_FILES if m.paths[k].exists()}
    ticks_a = pd.read_parquet(m.paths["tick_cache"])
    update(m)                                        # second refresh, same inputs?
    after = {k: _sha(m.paths[k]) for k in CHECKED_FILES if m.paths[k].exists()}
    ticks_b = pd.read_parquet(m.paths["tick_cache"])

    if before.get("tick_cache") == after.get("tick_cache"):
        # no new trades landed between runs → every file must be byte-equal
        diffs = [k for k in before if before[k] != after.get(k)]
        if diffs:
            problems.append(f"NOT byte-stable with identical ticks: {diffs}")
        else:
            print(f"✓ {m.key}: {len(before)} files byte-identical across runs")
    else:
        # the world moved under the check (new trades landed) — honest verdict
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
    for k in keys:
        problems = (idempotency(MARKETS[k]) if args.idempotency
                    else sanity(MARKETS[k]))
        print(("✓ " if not problems else "✗ ") + k + ("" if args.idempotency else " sanity"))
        for prob in problems:
            print(f"    - {prob}")
        if problems:
            bad[k] = problems
    if bad:
        raise SystemExit(f"selfcheck problems: {list(bad)}")
    print("all checks passed")


if __name__ == "__main__":
    main()