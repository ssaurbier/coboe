"""Full-history bootstrap for one market.

  .venv/bin/python -m pipeline.bootstrap --market d28vix    # local raw, no network
  .venv/bin/python -m pipeline.bootstrap --market r28vix    # local raw/*.parquet or API pull
  .venv/bin/python -m pipeline.bootstrap --market g28vix [--force]

Rebuilds the full-history caches and dashboard outputs from local raw files
when present (unless --force is passed, which re-pulls from the Kalshi API
with resumable per-market checkpoints under raw/).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import cache, kalshi
from . import index as ix
from . import outputs
from .config import HOURLY_TAIL_DAYS, MARKETS, TZ, TICK_CACHE_DAYS, Market


# ── raw acquisition ──────────────────────────────────────────────────────────

def load_local_raw_checkpoints(m: Market) -> pd.DataFrame | None:
    """Load full-history trades from local raw/*.parquet checkpoints if present."""
    if not m.raw_dir.exists():
        return None
    ckpts = sorted(m.raw_dir.glob("*.parquet"))
    if not ckpts:
        return None
    frames = [pd.read_parquet(p) for p in ckpts]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None
    trades = outputs.standardize_trades(pd.concat(frames, ignore_index=True))
    trades.to_parquet(m.paths["all_trades_local"])
    print(f"{m.key}: loaded {len(trades):,} trades from {len(ckpts)} local raw checkpoints")
    return trades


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
    frames = [f for f in frames if not f.empty]
    trades = outputs.standardize_trades(pd.concat(frames, ignore_index=True))
    trades.to_parquet(m.paths["all_trades_local"])
    print(f"TOTAL {len(trades):,} trades · {trades['candidate'].nunique()} candidates"
          f" · {kalshi.rate_report()}")
    return trades


# ── state building (the model, full history) ────────────────────────────────

def build_state(m: Market, trades: pd.DataFrame) -> dict:
    """Run the whole model on full-history trades → the write_outputs dict."""
    last_completed = ix.last_completed_ny_date(trades.index[-1])
    tick_ny_dates = trades.index.tz_convert(TZ).normalize().tz_localize(None)
    trades_completed = trades.loc[tick_ny_dates <= last_completed]

    daily = ix.daily_long(trades_completed)
    panel_daily, dollars_daily = ix.panels_from_daily(daily, end=last_completed)
    series = ix.daily_series(panel_daily, dollars_daily,
                             resolution_date=m.resolution_date)

    # Full-history UTC hourly panel (extends live through last tick)
    panel_h = ix.hourly_panel(trades)
    hourly_ev = ix.hourly_e_v(panel_h)
    vol_daily, vol_hourly = ix.vol_frames(
        trades, daily_dates=panel_daily.index, hourly_index=panel_h.index)

    # Trim hourly db files to trailing 30d in UTC
    cut = cache.hourly_cutoff(hourly_ev.index)
    hourly_ev = hourly_ev.loc[hourly_ev.index >= cut]
    panel_hourly_tail = panel_h.loc[panel_h.index >= cut]
    vol_hourly = vol_hourly.loc[vol_hourly.index >= cut]

    # Tick cache: trailing window of raw trades (UTC)
    win_start = cache.window_start_date(series.index[-1], first_date=series.index[0])
    tick_cache = trades.loc[trades.index >= cache.ny_midnight_utc(win_start)]

    stats = outputs.build_stats(
        series, hourly_ev,
        last_tick=trades.index[-1].tz_convert(TZ),
        n_trades_total=len(trades),
        n_candidates=int(trades["candidate"].nunique()),
        index_name=m.index_name,
        resolution_date=m.resolution_date)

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


# ── invariant gate ───────────────────────────────────────────────────────────

def check_invariants(m: Market, state: dict) -> None:
    """Verify mathematical invariants before writing outputs."""
    s = state["series"]
    E, V = s["E"], s["V"]
    H_bits = s["entropy_bits"]
    dl = state["dollars_daily"]

    if dl.isna().any().any():
        raise SystemExit(f"invariant FAIL ({m.key}): NaNs in dollars_daily")
    if not E.dropna().between(0.0, 100.0).all():
        raise SystemExit(f"invariant FAIL ({m.key}): E out of [0, 100]")
    if not V.dropna().between(0.0, 100.0).all():
        raise SystemExit(f"invariant FAIL ({m.key}): V out of [0, 100]")
    if ((V - E).dropna() > 1e-9).any():
        raise SystemExit(f"invariant FAIL ({m.key}): V > E violated (Jensen inequality)")
    expected_E = 100.0 * (1.0 - np.exp(-H_bits * np.log(2.0)))
    if not np.allclose(E.dropna().to_numpy(), expected_E.dropna().to_numpy(),
                       rtol=1e-12, atol=1e-12):
        raise SystemExit(f"invariant FAIL ({m.key}): E != 100*(1 - exp(-H))")
    if not state["vol_daily"].index.equals(s.index):
        raise SystemExit(f"invariant FAIL ({m.key}): vol_daily calendar != daily series")


# ── summary ──────────────────────────────────────────────────────────────────

def print_summary(m: Market, state: dict) -> None:
    st = state["stats"]
    n = m.index_name
    last_row = state["panel_daily"].iloc[-1]
    Pn_last = ix.normalized_field(state["panel_daily"].iloc[[-1]]).iloc[0]
    named = Pn_last.drop(labels=[ix.OTHER_COL], errors="ignore")
    leader = named.idxmax()
    p_lead = float(named[leader])
    other_m = float(Pn_last.get(ix.OTHER_COL, 0.0))
    print(f"════════ {n} — {m.event_title} ═════════")
    print(f"  completed daily through {st['last_date']} · live quote {st['live_date']}"
          f"  ({st['n_trades_total']:,} trades, {st['n_candidates']} candidates)")
    print(f"  {n}-E    Shannon dispersion ......... {st['last_value']:5.2f} / 100"
          f"   ({st['entropy_bits']:.2f} bits · ¹D = {st['eff_field']:.1f})")
    print(f"  {n}-V    Gini-Simpson (L2 budget) ... {st[f'{n}_V']:5.2f} / 100"
          f"   (²D = {st['eff_contenders']:.1f})")
    print(f"  {n}-RV30 Fisher-Rao velocity (30d) .. {st[f'{n}_RV30']:5.2f} rad/√yr"
          f"   (T30 = {st[f'{n}_T30']:.2f}× pace)")
    print(f"  {n}-RV7  Fisher-Rao velocity (7d) ... {st[f'{n}_RV7']:5.2f} rad/√yr"
          f"   (T7  = {st[f'{n}_T7']:.2f}× pace)")
    print(f"  frontrunner: {leader}  p̂ = {p_lead:.3f}  ·  unlisted residual = {other_m:.3f}"
          f"  ·  {st['n_priced']} candidates priced")


# ── cli ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="full-history bootstrap for one CoBOE market")
    ap.add_argument("--market", required=True, choices=sorted(MARKETS))
    ap.add_argument("--force", action="store_true",
                    help="re-pull raw checkpoints from API even if present locally")
    args = ap.parse_args(argv)
    m = MARKETS[args.market]

    local_csv = m.data_dir / f"{m.event_ticker}_all_trades.csv"
    if not args.force and local_csv.exists():
        print(f"{m.key}: using local raw CSV ({local_csv.name})")
        trades = outputs.load_legacy_trades(m)
    elif not args.force and (local_raw := load_local_raw_checkpoints(m)) is not None:
        trades = local_raw
    else:
        trades = pull_event_trades(m, force=args.force)

    state = build_state(m, trades)
    check_invariants(m, state)
    outputs.write_outputs(m, state)
    print_summary(m, state)


if __name__ == "__main__":
    main()
