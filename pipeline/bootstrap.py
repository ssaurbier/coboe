"""Full-history bootstrap for one market (spec 2 §5).

  .venv/bin/python -m pipeline.bootstrap --market d28vix    # local raw, no network
  .venv/bin/python -m pipeline.bootstrap --market r28vix     # full API pull (~10–40 min)
  .venv/bin/python -m pipeline.bootstrap --market g28vix [--force]

D28VIX bootstraps from the notebook's own raw dump
(`<EVENT>_all_trades.csv` — the exact rows the parity reference was built
from) and passes a parity gate against the legacy `kxvix.csv` /
`db_stats.json` before overwriting anything: the shared pipeline is provably
the same model (decision tree D3). R28VIX / G28VIX pull from the API with
resumable per-market checkpoints under `raw/` — safe to kill and re-run.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import cache, kalshi
from . import index as ix
from . import outputs
from .config import HOURLY_TAIL_DAYS, MARKETS, TZ, TICK_CACHE_DAYS, Market


# ── raw acquisition ──────────────────────────────────────────────────────────

def pull_event_trades(m: Market, force: bool = False) -> pd.DataFrame:
    """Full-history pull for every market under the event, threaded, with
    per-market checkpoints under raw/ (skip already-pulled tickers)."""
    m.raw_dir.mkdir(parents=True, exist_ok=True)
    markets = kalshi.list_event_markets(m.event_ticker)
    markets.to_json(m.raw_dir / "markets.json", orient="records", indent=2)
    print(f"{m.event_ticker}: {len(markets)} markets listed — pulling full history")

    cand = {r["ticker"]: m.candidate_of(r) for r in markets.to_dict("records")}
    open_map = {r["ticker"]: r.get("open_time") for r in markets.to_dict("records")}
    tickers = list(markets["ticker"])

    def one(tkr: str) -> None:
        ck = m.raw_dir / f"{tkr}.parquet"
        if ck.exists() and not force:
            return
        try:
            df = kalshi.get_all_trades(tkr, open_time=open_map.get(tkr),
                                       window_days=m.window_days)
        except Exception as e:                     # checkpoint not written →
            print(f"    !! {tkr} failed: {type(e).__name__}: {e} — "
                  f"re-run bootstrap to resume this market")
            return                                 # next run retries it
        df["candidate"] = cand[tkr]
        df.to_parquet(ck)
        print(f"    {tkr:<22} {len(df):>10,} trades")

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(one, tickers))

    missing = [t for t in tickers if not (m.raw_dir / f"{t}.parquet").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} markets still unpulled — "
                         f"re-run to resume: {missing[:5]}{'…' if len(missing) > 5 else ''}")

    frames = [pd.read_parquet(m.raw_dir / f"{t}.parquet") for t in tickers]
    trades = outputs.standardize_trades(pd.concat(frames))
    trades.to_parquet(m.paths["all_trades_local"])
    print(f"TOTAL {len(trades):,} trades · {trades['candidate'].nunique()} candidates"
          f" · {kalshi.rate_report()}")
    return trades


# ── state building (the model, full history) ────────────────────────────────

def build_state(m: Market, trades: pd.DataFrame) -> dict:
    """Run the whole model on full-history trades → the write_outputs dict."""
    daily = ix.daily_long(trades)
    panel_daily, dollars_daily = ix.panels_from_daily(daily)
    series = ix.daily_series(panel_daily, dollars_daily)

    panel_h = ix.hourly_panel(trades)                 # full-history hourly panel
    hourly_ev = ix.hourly_e_v(panel_h)
    vol_daily, vol_hourly = ix.vol_frames(trades)

    # trims: hourly db files keep only the trailing tail (D9 — the app only
    # asks for ≤6 days; 30 gives missed-run margin)
    cut = cache.hourly_cutoff(hourly_ev.index)
    hourly_ev = hourly_ev.loc[hourly_ev.index >= cut]
    panel_hourly_tail = panel_h.loc[panel_h.index >= cut]
    vol_hourly = vol_hourly.loc[vol_hourly.index >= cut]

    # tick cache: trailing window of raw trades (D8)
    win_start = cache.window_start_date(series.index[-1], first_date=series.index[0])
    tick_cache = trades.loc[trades.index >= cache.ny_midnight_utc(win_start)]

    stats = outputs.build_stats(
        series, hourly_ev,
        last_tick=trades.index[-1].tz_convert(TZ),
        n_trades_total=len(trades),
        n_candidates=int(trades["candidate"].nunique()),
        index_name=m.index_name)

    meta = {
        "n_trades_total": int(len(trades)),
        "candidates_seen": sorted(trades["candidate"].unique()),
        "traded_tickers": sorted(trades["market_ticker"].unique()),
        "tick_cache_days": TICK_CACHE_DAYS,
        "hourly_tail_days": HOURLY_TAIL_DAYS,
        "bootstrapped_at": str(pd.Timestamp.now(tz="UTC")),
    }
    return {"series": series, "panel_daily": panel_daily,
            "dollars_daily": dollars_daily, "hourly_ev": hourly_ev,
            "vol_daily": vol_daily, "vol_hourly": vol_hourly,
            "panel_hourly_tail": panel_hourly_tail, "tick_cache": tick_cache,
            "stats": stats, "meta": meta}


# ── D28VIX parity gate (spec 2 §7) ───────────────────────────────────────────

def parity_gate(m: Market, state: dict) -> None:
    """Compare a freshly rebuilt D28VIX against the legacy notebook outputs
    BEFORE write_outputs overwrites them. Raises SystemExit on any mismatch;
    passing this is the proof that the shared pipeline is the same model."""
    legacy_csv = m.data_dir / "kxvix.csv"
    legacy_stats = m.data_dir / "db_stats.json"
    if not legacy_csv.exists():
        return                                          # nothing to compare
    legacy = pd.read_csv(legacy_csv, parse_dates=["date"]).set_index("date")
    if "KXVIX_E" not in legacy.columns:
        return           # not the legacy notebook artifact (our own re-run) —
                         # parity was proven on the first bootstrap; nothing to gate
    legacy = legacy.rename(columns={"KXVIX_E": "E", "KXVIX_V": "V",
                                    "KXVIX_RV30": "RV30", "KXVIX_RV7": "RV7"})
    new = state["series"]
    if not new.index.equals(legacy.index):
        raise SystemExit(
            f"parity FAIL: daily calendars differ — "
            f"new {new.index[0].date()}..{new.index[-1].date()} vs "
            f"legacy {legacy.index[0].date()}..{legacy.index[-1].date()}")

    worst = 0.0
    for col in ["E", "V", "RV30", "RV7", "entropy_bits", "field_sum_raw"]:
        a = legacy[col].to_numpy(dtype=float)
        b = new[col].to_numpy(dtype=float)
        nan_mismatch = np.isnan(a) != np.isnan(b)
        if nan_mismatch.any():
            i = int(np.flatnonzero(nan_mismatch)[0])
            raise SystemExit(f"parity FAIL on {col} row {i} "
                             f"({legacy.index[i].date()}): NaN patterns differ")
        # tolerance, not bitwise: the notebook ran on a different pandas
        # build — last-bit (1-ULP) rounding differences are the same number
        bad = ~np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise SystemExit(f"parity FAIL on {col} row {i} "
                             f"({legacy.index[i].date()}): legacy {a[i]!r} vs new {b[i]!r}")
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    if not np.array_equal(legacy["n_priced"].to_numpy(), new["n_priced"].to_numpy()):
        raise SystemExit("parity FAIL on n_priced")
    print(f"parity ✓ kxvix.csv — worst |diff| {worst:.2e} across "
          f"{len(legacy)} days × 7 series")

    if legacy_stats.exists():
        old, new = json.loads(legacy_stats.read_text()), state["stats"]
        diffs = {k: (old[k], new[k]) for k in old
                 if k in new and not _same(old[k], new[k])}
        if diffs:
            raise SystemExit(f"parity FAIL on db_stats.json: {diffs}")
        print(f"parity ✓ db_stats.json — all {len(old)} keys match")


def _same(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


# ── summary (cell 29, parametrized) ───────────────────────────────────────────

def print_summary(m: Market, state: dict) -> None:
    s, st = state["series"], state["stats"]
    n = m.index_name
    last_row = state["panel_daily"].iloc[-1]
    leader = last_row.idxmax()
    p_lead = float((last_row / last_row.sum())[leader])
    print(f"════════ {n} — {m.event_title} ═════════")
    print(f"  as of {st['last_date']}   ({st['n_trades_total']:,} trades, "
          f"{st['n_candidates']} candidates)")
    print(f"  {n}-E    priced-in uncertainty ....... {st['last_value']:5.1f} / 100"
          f"   ({st['entropy_bits']:.2f} bits)")
    print(f"  {n}-V    variance still on the table .. {st[f'{n}_V']:5.1f} / 100")
    print(f"  {n}-RV30 repricing speed (30d) ........ {st[f'{n}_RV30']:5.2f}")
    print(f"  {n}-RV7  fast reading ................. {st[f'{n}_RV7']:5.2f}")
    print(f"  frontrunner: {leader}  p̂ = {p_lead:.2f}"
          f"   ·  {st['n_priced']} candidates priced")


# ── cli ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="full-history bootstrap for one CoBOE market")
    ap.add_argument("--market", required=True, choices=sorted(MARKETS))
    ap.add_argument("--force", action="store_true",
                    help="re-pull raw checkpoints even if present")
    args = ap.parse_args(argv)
    m = MARKETS[args.market]

    local_csv = m.data_dir / f"{m.event_ticker}_all_trades.csv"
    if local_csv.exists():
        print(f"{m.key}: using the notebook's local raw dump ({local_csv.name})")
        trades = outputs.load_legacy_trades(m)
    else:
        trades = pull_event_trades(m, force=args.force)

    state = build_state(m, trades)
    parity_gate(m, state)                              # raises before writing
    outputs.write_outputs(m, state)
    print_summary(m, state)


if __name__ == "__main__":
    main()