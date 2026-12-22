"""Incremental daily refresh — the cron entry point.

Pulls trailing-window trades for one market (or --all) from the Kalshi API,
merges them with the committed tick cache, deterministically rebuilds every
completed daily row and UTC hourly row inside the window, and rewrites caches
+ app outputs. All hourly state stays strictly in UTC (zero DST ambiguity);
daily series stop at the last completed 24h NY calendar day while hourly
series and the quote strip stay live through the latest tick. The run then
rebuilds the cross-market (X28) and Vance–Rubio Standoff (VRS) outputs.

  .venv/bin/python -m pipeline.update                  # all markets, now
  .venv/bin/python -m pipeline.update --market d28vix
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import cache, candidate, crossmarket, kalshi, standoff
from . import index as ix
from . import outputs
from .config import HOURLY_TAIL_DAYS, MARKETS, TZ, Market


def _traded_before(st: cache.State, markets: pd.DataFrame, m: Market) -> set[str]:
    """Tickers that already have history in the committed cache, so a trailing
    pull is all they need."""
    priced = set(st.panel_daily.columns)
    return (set(st.meta.get("traded_tickers", []))
            | {r["ticker"] for r in markets.to_dict("records")
               if m.candidate_of(r) in priced})


def _pull_window(m: Market, markets: pd.DataFrame, min_ts: int,
                 traded_before: set[str]) -> pd.DataFrame:
    """Trailing-window trades for every listed market, threaded. Newly
    discovered tickers (not in `traded_before`) get their FULL history."""
    recs = markets.to_dict("records")
    cand = {r["ticker"]: m.candidate_of(r) for r in recs}
    open_map = {r["ticker"]: r.get("open_time") for r in recs}
    tickers = list(markets["ticker"])

    def one(tkr: str) -> pd.DataFrame:
        if tkr in traded_before:
            df = kalshi.get_trades_since(tkr, min_ts, window_days=m.window_days)
        else:
            df = kalshi.get_all_trades(tkr, open_time=open_map.get(tkr),
                                       window_days=m.window_days)
        if df.empty:
            return df
        df = df.copy()
        df["candidate"] = cand[tkr]
        df = outputs.standardize_trades(df)     # → created_time as UTC index
        print(f"    {tkr:<22} +{len(df):>8,} trades")
        return df

    frames = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for df in pool.map(one, tickers):
            if not df.empty:
                frames.append(df)
    return pd.concat(frames) if frames else kalshi._empty_canonical()


def _fold_early_new_trades(pre_panel: pd.DataFrame,
                           pre_dollars: pd.DataFrame,
                           pre_vol_daily: pd.DataFrame,
                           early_new: pd.DataFrame,
                           win_start: pd.Timestamp
                           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fold trades from newly discovered tickers that predate `win_start` into
    the frozen pre-window daily state rather than silently dropping them."""
    if early_new.empty:
        return pre_panel, pre_dollars, pre_vol_daily

    early_end = win_start - pd.Timedelta(days=1)
    early_daily = ix.daily_long(early_new)
    if early_daily.empty:
        return pre_panel, pre_dollars, pre_vol_daily

    first_early = early_daily.index.get_level_values("date").min()
    early_start = (min(pre_panel.index[0], first_early)
                   if not pre_panel.empty else first_early)
    ep, ed = ix.panels_from_daily(early_daily, start=early_start, end=early_end)
    dates = ep.index

    # Merge price columns (new tickers get full pre-window ffill; existing stay intact)
    all_cols = pre_panel.columns.union(ep.columns)
    merged_panel = pre_panel.reindex(index=dates, columns=all_cols)
    for col in ep.columns:
        merged_panel[col] = merged_panel[col].combine_first(ep[col])

    # Add symmetric risk-weighted dollar volume, filling missing entries with 0.0
    merged_dollars = pre_dollars.reindex(index=dates, columns=all_cols, fill_value=0.0).fillna(0.0)
    merged_dollars = merged_dollars.add(ed.reindex(index=dates, columns=all_cols, fill_value=0.0), fill_value=0.0)

    # Fold pooled daily volume counts
    early_vol, _ = ix.vol_frames(early_new, daily_dates=dates)
    merged_vol = pre_vol_daily.reindex(dates, fill_value=0.0).fillna(0.0)
    merged_vol = merged_vol.add(early_vol, fill_value=0.0)
    merged_vol["trades"] = merged_vol["trades"].astype("int64")
    return merged_panel, merged_dollars, merged_vol


def update(m: Market) -> bool:
    """Refresh one market from the API. Returns True if outputs changed."""
    st = cache.load_state(m)                          # bootstrapped state required
    last_date = st.series.index[-1]
    win_start = cache.window_start_date(last_date, first_date=st.series.index[0])
    win_ts = cache.ny_midnight_utc(win_start)         # UTC instant of NY midnight
    min_ts = int(win_ts.timestamp())

    markets = kalshi.list_event_markets(m.event_ticker)
    traded_before = _traded_before(st, markets, m)
    pulled = _pull_window(m, markets, min_ts, traded_before)

    # Preserve pre-window history for newly discovered tickers before slicing
    if not pulled.empty and "market_ticker" in pulled.columns:
        early_new = pulled.loc[(~pulled["market_ticker"].isin(traded_before))
                               & (pulled.index < win_ts)]
    else:
        early_new = kalshi._empty_canonical()

    merged = pd.concat([st.tick_cache, pulled])
    merged = merged.drop_duplicates(subset="trade_id").sort_index()
    ticks = merged.loc[merged.index >= win_ts]        # trailing 14d tick cache
    if ticks.empty:
        print(f"{m.key}: no trades in the window — nothing to do")
        return False

    # Re-standardize merged ticks so symmetric notional_usd / taker_side are uniform
    ticks = outputs.standardize_trades(ticks)

    # Counters (monotonic: trades are never deleted, only added)
    old_ids = set(st.tick_cache["trade_id"])
    new_ids = (set(ticks["trade_id"]) | set(early_new["trade_id"])) - old_ids
    n_new = len(new_ids)
    n_total = int(st.meta.get("n_trades_total", 0)) + n_new
    candidates_seen = sorted(set(st.meta.get("candidates_seen", []))
                             | set(st.panel_daily.columns)
                             | set(ticks["candidate"])
                             | set(early_new["candidate"]))
    traded_tickers = sorted(traded_before
                            | set(ticks["market_ticker"])
                            | set(early_new["market_ticker"]))

    # Pre-window frozen daily state (plus any pre-window history of new tickers)
    pre_panel = st.panel_daily.loc[st.panel_daily.index < win_start]
    pre_dollars = st.dollars_daily.loc[st.dollars_daily.index < win_start].fillna(0.0)
    pre_vol_daily = st.vol_daily.loc[st.vol_daily.index < win_start]
    pre_panel, pre_dollars, pre_vol_daily = _fold_early_new_trades(
        pre_panel, pre_dollars, pre_vol_daily, early_new, win_start)

    # Daily panels stop at the latest COMPLETED 24h NY calendar day
    last_completed = ix.last_completed_ny_date(ticks.index[-1])
    seed_date = win_start - pd.Timedelta(days=1)
    seed_prices = (pre_panel.loc[seed_date]
                   if seed_date in pre_panel.index else None)

    tick_ny_dates = ticks.index.tz_convert(TZ).normalize().tz_localize(None)
    ticks_completed = ticks.loc[tick_ny_dates <= last_completed]

    if last_completed >= win_start:
        daily_win = ix.daily_long(ticks_completed)
        panel_win, dollars_win = ix.panels_from_daily(
            daily_win, start=win_start, end=last_completed,
            seed_prices=seed_prices)
        panel_daily = pd.concat([pre_panel, panel_win]).sort_index()
        dollars_daily = pd.concat([pre_dollars, dollars_win]).sort_index().fillna(0.0)
        win_dates = panel_win.index
    else:
        panel_daily = pre_panel.sort_index()
        dollars_daily = pre_dollars.sort_index().fillna(0.0)
        win_dates = pd.DatetimeIndex([], name="date")

    series = ix.daily_series(panel_daily, dollars_daily,
                             resolution_date=m.resolution_date)

    # Hourly frames stay strictly in UTC (zero November DST ambiguity!) and
    # extend live through the latest tick (including today's intraday hours).
    panel_h_win = ix.hourly_panel(ticks, seed_prices=seed_prices, start_utc=win_ts)
    hourly_ev_win = ix.hourly_e_v(panel_h_win)
    vol_daily_win, vol_hourly_win = ix.vol_frames(
        ticks, daily_dates=win_dates, hourly_index=panel_h_win.index)

    hourly_ev = pd.concat(
        [st.db_hourly.loc[st.db_hourly.index < win_ts], hourly_ev_win]
    ).sort_index()
    cut = cache.hourly_cutoff(hourly_ev.index)
    hourly_ev = hourly_ev.loc[hourly_ev.index >= cut]

    vol_hourly = pd.concat(
        [st.vol_hourly.loc[st.vol_hourly.index < win_ts], vol_hourly_win]
    ).sort_index()
    vol_hourly = vol_hourly.loc[vol_hourly.index >= cut]

    if not st.panel_hourly_tail.empty:
        panel_hourly_tail = pd.concat(
            [st.panel_hourly_tail.loc[st.panel_hourly_tail.index < win_ts],
             panel_h_win]
        ).sort_index()
    else:
        panel_hourly_tail = panel_h_win
    panel_hourly_tail = panel_hourly_tail.loc[panel_hourly_tail.index >= cut]

    # Daily pooled volume: naive NY calendar dates aligned 1-to-1 with panel_daily
    vol_daily = pd.concat([pre_vol_daily, vol_daily_win]).sort_index()
    vol_daily = vol_daily.reindex(panel_daily.index).fillna(0.0)
    vol_daily["trades"] = vol_daily["trades"].astype("int64")

    stats = outputs.build_stats(
        series, hourly_ev,
        last_tick=ticks.index[-1].tz_convert(TZ),
        n_trades_total=n_total,
        n_candidates=len(candidates_seen),
        index_name=m.index_name,
        resolution_date=m.resolution_date)

    meta = {"n_trades_total": n_total,
            "candidates_seen": candidates_seen,
            "traded_tickers": traded_tickers,
            "tick_cache_days": st.meta.get("tick_cache_days"),
            "hourly_tail_days": st.meta.get("hourly_tail_days", HOURLY_TAIL_DAYS),
            "bootstrapped_at": st.meta.get("bootstrapped_at")}

    outputs.write_outputs(m, {"series": series, "panel_daily": panel_daily,
                              "dollars_daily": dollars_daily,
                              "hourly_ev": hourly_ev, "vol_daily": vol_daily,
                              "vol_hourly": vol_hourly,
                              "panel_hourly_tail": panel_hourly_tail,
                              "tick_cache": ticks, "stats": stats, "meta": meta})
    print(f"{m.key}: {n_new:,} new trades ({n_total:,} total) → daily through "
          f"{stats['last_date']} · live {m.index_name}-E {stats['last_value']:.2f}")
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="incremental daily refresh for CoBOE markets")
    ap.add_argument("--market", choices=sorted(MARKETS))
    ap.add_argument("--all", action="store_true",
                    help="update every bootstrapped market (the default)")
    args = ap.parse_args(argv)

    if args.market:
        keys = [args.market]
    else:                                          # default/--all: bootstrapped
        keys = [k for k in MARKETS
                if MARKETS[k].paths["panel_daily"].exists()]
    if not keys:
        raise SystemExit("no bootstrapped markets — run bootstrap first")

    failed = []
    for k in keys:
        try:
            update(MARKETS[k])
        except SystemExit as e:
            print(f"{k}: {e}")
            failed.append(k)
        except Exception as e:                     # noqa: BLE001 — one market's
            print(f"{k}: FAILED {type(e).__name__}: {e}")  # failure must not sink
            failed.append(k)                        # the others' fresh outputs
        print()
    if failed and len(failed) == len(keys):        # everything broke → real signal
        raise SystemExit(f"all markets failed: {failed}")
    if failed:
        print(f"⚠ completed with failures (their data not refreshed): {failed}")
    # Refresh cross-market decomposition & electability divergence whenever all 3 exist
    try:
        crossmarket.build_and_write()
    except Exception as e:                          # noqa: BLE001
        print(f"crossmarket: FAILED {type(e).__name__}: {e}")
    # Refresh the Vance–Rubio Standoff joint (its own event; independent of the 3)
    try:
        standoff.build_and_write()
    except Exception as e:                          # noqa: BLE001
        print(f"standoff: FAILED {type(e).__name__}: {e}")
    # Refresh the per-candidate bits & co-movement (the same three panels)
    try:
        candidate.build_and_write()
    except Exception as e:                          # noqa: BLE001
        print(f"candidate: FAILED {type(e).__name__}: {e}")
    print(f"done · {kalshi.rate_report()}")


if __name__ == "__main__":
    main()
