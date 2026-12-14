"""Kalshi v2 API client — public market data, rate-limit-aware.

Lifted from 2028presidential.ipynb (cells 4/10) with two changes (D3/D4):

- mega-book windowing is generalized: any trade chain that hits the 400-page
  guard is re-split (10d → 1d → 6h windows) from that market's open time —
  not a hardcoded WINDOWED_MARKETS dict;
- credentials are optional (environment via pipeline.config): everything the
  pipeline needs is public market data, and the anonymous IP bucket suffices
  (the notebook pulled ~3M rows this way).

Rate model (discovered by the notebook's probe cell): 600-token bucket,
200 tokens/s refill, /markets/trades costs 50 tokens (~4 req/s sustained),
/historical/trades costs 10 (~20 req/s). This client mirrors that bucket
client-side so it rides the limit instead of tripping it.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
import typing as t

import numpy as np
import pandas as pd
import requests

from . import config

TOKEN_CAPACITY = 600.0
REFILL_TPS = 200.0
DEFAULT_COST = 10.0
BACKOFF_BASE, BACKOFF_CAP = 0.5, 20.0

TRADE_ENDPOINTS = ("/markets/trades", "/historical/trades")
PAGE_CAP = 400          # pages per chain before windowed re-split kicks in

SESSION = requests.Session()

_PATH_COST = {"/markets/trades": 50.0, "/historical/trades": 10.0}
_tb_lock = threading.Lock()
_tb = {"tokens": TOKEN_CAPACITY, "ts": time.monotonic()}
_stats_lock = threading.Lock()
RATE_STATS = {"requests": 0, "throttled": 0}


def _reserve(cost: float) -> None:
    """Sleep until `cost` tokens exist, then deduct — a thread-safe mirror of
    Kalshi's own bucket."""
    while True:
        with _tb_lock:
            now = time.monotonic()
            _tb["tokens"] = min(TOKEN_CAPACITY,
                                _tb["tokens"] + (now - _tb["ts"]) * REFILL_TPS)
            _tb["ts"] = now
            if _tb["tokens"] >= cost:
                _tb["tokens"] -= cost
                return
            wait = (cost - _tb["tokens"]) / REFILL_TPS
        time.sleep(max(wait, 0.02))


def _learn_cost(path: str, r: requests.Response) -> None:
    c = r.headers.get("X-Ratelimit-Cost")
    if c:
        try:
            _PATH_COST[path] = float(c)
        except ValueError:
            pass
    rem = r.headers.get("X-Ratelimit-Remaining")
    if rem:
        try:
            with _tb_lock:
                _tb["tokens"] = min(_tb["tokens"], float(rem))
        except ValueError:
            pass


def _rate_headers(r: requests.Response) -> dict[str, str]:
    return {k: v for k, v in r.headers.items()
            if k.lower().startswith(("x-ratelimit", "retry-after"))}


def _reset_delay(rh: dict[str, str]) -> float | None:
    raw = rh.get("X-Ratelimit-Reset") or rh.get("Retry-After")
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    if v > 1e12:                       # epoch ms
        v /= 1000.0
    if v < 1e4:                         # countdown seconds
        return v + 0.05 if 0 < v < 90 else None
    d = v - time.time()                 # epoch seconds
    return d + 0.05 if 0 < d < 90 else None


def _sign(message: str) -> str:
    """RSA-PSS/SHA-256 (Kalshi's algorithm for RSA keys) — only used when
    credentials are configured."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

    key = serialization.load_pem_private_key(config.PRIVATE_KEY_PEM.encode(),
                                             password=None)
    data = message.encode()
    if isinstance(key, ed25519.Ed25519PrivateKey):
        sig = key.sign(data)                       # RFC 8032, no pre-hash
    elif isinstance(key, rsa.RSAPrivateKey):
        sig = key.sign(
            data,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                         salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
    else:
        raise TypeError(f"unsupported private key type: {type(key).__name__}")
    import base64
    return base64.b64encode(sig).decode()


def api_get(path: str, params: dict | None = None,
            max_retries: int = 15) -> dict:
    """GET against Kalshi v2: token-bucket pacing + header-driven backoff.

    429/5xx → sleep X-Ratelimit-Reset (short countdown) or an exponential
    curve (0.5·attempt^1.6, capped 20s), then retry; raises on final failure.
    Credentials in config ⇒ every call is signed (account-tier bucket).
    """
    headers = {"Accept": "application/json"}
    have_key = bool(config.API_KEY_ID) and "PRIVATE KEY" in config.PRIVATE_KEY_PEM
    if have_key:
        ts = str(int(time.time() * 1000))           # ms — required
        headers.update({
            "KALSHI-ACCESS-KEY": config.API_KEY_ID,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": _sign(f"{ts}GET{path}"),  # path only, no query
        })

    attempt = 0
    while True:
        _reserve(_PATH_COST.get(path, DEFAULT_COST))
        r = SESSION.get(f"{config.API_BASE}{path}", params=params,
                        headers=headers, timeout=30)
        _learn_cost(path, r)
        with _stats_lock:
            RATE_STATS["requests"] += 1

        if r.status_code in (429, 500, 502, 503, 504):
            attempt += 1
            if attempt > max_retries:
                r.raise_for_status()
            rh = _rate_headers(r)
            delay = _reset_delay(rh)
            if delay is None:
                delay = min(BACKOFF_BASE * attempt ** 1.6, BACKOFF_CAP)
            if r.status_code == 429:
                with _stats_lock:
                    RATE_STATS["throttled"] += 1
            time.sleep(delay)
            continue

        r.raise_for_status()
        return r.json()


def paginate(path: str, params: dict, key: str) -> list[dict]:
    """Walk a cursor-paginated list endpoint and return every row."""
    rows, cursor = [], None
    while True:
        p = {**params, "limit": 200}
        if cursor:
            p["cursor"] = cursor
        body = api_get(path, p)
        rows.extend(body.get(key) or [])
        cursor = body.get("cursor") or None
        if not cursor:
            return rows


def list_event_markets(event_ticker: str) -> pd.DataFrame:
    """Every market under an event, one row each (fresh listing each call —
    catches candidates listed after the last cache build)."""
    ms = paginate("/markets", {"event_ticker": event_ticker}, key="markets")
    df = pd.DataFrame(ms)
    keep = [c for c in ["ticker", "title", "no_sub_title", "status", "open_time",
                        "created_time", "last_price_dollars", "volume_fp"]
           if c in df.columns]
    return df[keep].sort_values("ticker").reset_index(drop=True)


def _pull_chain(path: str, ticker: str,
                 min_ts: int | None = None, max_ts: int | None = None
                 ) -> tuple[list[dict], bool]:
    """Walk one cursor chain; returns (rows, hit_cap)."""
    rows, seen_cursors, seen_ids, pages = [], set(), set(), 0
    cursor, hit_cap = None, False
    while True:
        p = {"ticker": ticker, "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        if min_ts is not None:
            p["min_ts"] = min_ts
        if max_ts is not None:
            p["max_ts"] = max_ts
        body = api_get(path, p)
        page = body.get("trades") or []
        rows.extend(page)
        pages += 1
        new_ids = {x.get("trade_id") for x in page} - seen_ids
        seen_ids |= {x.get("trade_id") for x in page}
        cursor = body.get("cursor") or None
        if not cursor or cursor in seen_cursors or not page or not new_ids:
            break                                    # natural end of the chain
        if pages >= PAGE_CAP:
            hit_cap = True                           # more data past the guard
            break
        seen_cursors.add(cursor)
    return rows, hit_cap


def _splits(a: int, b: int, days: float) -> list[tuple[int, int]]:
    out, t0, step = [], a, int(days * 86400)
    while t0 < b:
        t1 = min(t0 + step, b)
        out.append((t0, t1))
        t0 = t1
    return out


def _pull_window(ticker: str, a: int, b: int) -> tuple[list[dict], bool]:
    rows, capped = [], False
    for path in TRADE_ENDPOINTS:
        r, cap = _pull_chain(path, ticker, a, b)
        rows.extend(r)
        capped = capped or cap
    return rows, capped


def _epoch(s: str) -> int:
    return int(dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())


def _pull_windowed(ticker: str, t_start: int, t_end: int,
                   window_days: int = 10) -> list[dict]:
    """Adaptive parallel time-window re-pull when a single cursor chain hits
    PAGE_CAP: walks down a splitting ladder (window_days → 3d → 1d → 6h)."""
    from concurrent.futures import ThreadPoolExecutor

    span_days = max((t_end - t_start) / 86400.0, 0.01)
    candidates = [window_days, 3, 1, 0.25]
    # Keep strictly decreasing steps that actually partition the span
    ladder: list[float] = []
    for step in candidates:
        if step < span_days and (not ladder or step < ladder[-1]):
            ladder.append(step)
    if not ladder:
        ladder = [0.25]

    todo = _splits(t_start, t_end, ladder[0])
    i, wrows = 0, []
    while todo and i < len(ladder):
        before, still_capped = len(wrows), []
        with ThreadPoolExecutor(max_workers=10) as pool:
            pairs = list(zip(todo, pool.map(lambda w: _pull_window(ticker, *w), todo)))
        for (a, b), (r, cap) in pairs:
            wrows.extend(r)
            if cap:
                still_capped.append((a, b))
        print(f"      {ticker} pass @{ladder[i]}d: {len(todo)} spans, "
              f"+{len(wrows) - before:,} rows, {len(still_capped)} capped")
        i += 1
        if still_capped and i < len(ladder):
            todo = [s for span in still_capped for s in _splits(*span, ladder[i])]
        else:
            if still_capped:
                print(f"      !! {ticker} spans still capped at {ladder[-1]}d — may be truncated")
            todo = []
    return wrows


def get_all_trades(ticker: str, open_time: str | None = None,
                   window_days: int = 10) -> pd.DataFrame:
    """Every trade for one market: both endpoints, deduped on trade_id,
    normalized, oldest → newest. A chain that hits the page cap is re-pulled
    as parallel time windows with adaptive re-splitting (10d → 3d → 1d → 6h)."""
    rows = []
    capped_any = False
    for path in TRADE_ENDPOINTS:
        r, capped = _pull_chain(path, ticker)
        rows.extend(r)
        capped_any = capped_any or capped

    if capped_any and open_time:                     # mega-book → windowed re-pull
        now_ts = int(time.time())
        t_start = min(_epoch(open_time), now_ts)
        rows.extend(_pull_windowed(ticker, t_start, now_ts, window_days=window_days))

    df = pd.DataFrame(rows)
    return normalize_trades(df) if not df.empty else df


def get_trades_since(ticker: str, min_ts: int,
                     window_days: int = 10) -> pd.DataFrame:
    """Both endpoints for one market since `min_ts` (epoch s) — the daily
    update path. Falls back to adaptive time-window splitting if a high-volume
    window hits PAGE_CAP instead of silently truncating."""
    rows = []
    capped_any = False
    for path in TRADE_ENDPOINTS:
        r, capped = _pull_chain(path, ticker, min_ts=min_ts)
        rows.extend(r)
        capped_any = capped_any or capped

    if capped_any:
        now_ts = int(time.time())
        if min_ts < now_ts:
            print(f"      {ticker} incremental pull hit PAGE_CAP — re-splitting window")
            rows.extend(_pull_windowed(ticker, min_ts, now_ts, window_days=window_days))

    df = pd.DataFrame(rows)
    return normalize_trades(df) if not df.empty else df


def _empty_canonical() -> pd.DataFrame:
    """Empty frame with the canonical schema (markets that never traded)."""
    df = pd.DataFrame(columns=["trade_id", "market_ticker", "yes_price",
                               "count", "notional_usd", "probability",
                               "taker_side"])
    return df.set_index(pd.DatetimeIndex([], name="created_time", tz="UTC"))


def normalize_trades(df: pd.DataFrame) -> pd.DataFrame:
    """API rows → canonical schema: trade_id, created_time (UTC),
    market_ticker, yes_price (0–1), count, notional_usd (symmetric minority-
    side risk capital: min(p, 1-p)·count), probability, taker_side."""
    df = df.drop_duplicates(subset="trade_id").copy()
    df["created_time"] = pd.to_datetime(df["created_time"], utc=True,
                                        format="ISO8601")
    for src, dst in (("count_fp", "count"),
                     ("yes_price_dollars", "yes_price")):
        if src in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce")
    df["market_ticker"] = df["ticker"]
    df["probability"] = df["yes_price"]
    df["notional_usd"] = np.minimum(df["yes_price"], 1.0 - df["yes_price"]) * df["count"]
    if "taker_side" in df.columns:
        df["taker_side"] = df["taker_side"].astype("string").str.lower()
    else:
        df["taker_side"] = pd.Series(pd.NA, index=df.index, dtype="string")
    return df.sort_values("created_time").reset_index(drop=True)


def rate_report() -> str:
    with _stats_lock:
        return f"{RATE_STATS['requests']:,} requests ({RATE_STATS['throttled']:,} throttled)"