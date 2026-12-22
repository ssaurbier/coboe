"""Candidate-level information theory across the three daily panels.

Reads the committed per-candidate panels only — zero additional API pulls, as
crossmarket.py does. Every reading is a function of the closed simplex p̂.

Per candidate (a nomination contract in D28VIX or R28VIX and a presidency
contract in G28VIX), for each completed day:

  p_nom, p_pres    closed-simplex odds of being nominated / of being elected
  q = p_pres/p_nom P(president | nominated). Published only while
                   p_nom >= Q_MIN_P — the ratio of two thin prices is noise
                   (below 2¢ a third of candidates read above 100%) — and
                   p_pres <= p_nom.
  bits_nom  = −log2 p_nom   bits revealed if nominated
  bits_gn   = −log2 q       bits revealed if, nominated, they win the general
  bits_pres = −log2 p_pres  = bits_nom + bits_gn, exactly
  carried_nom  = p_nom · bits_nom    the candidate's share of the nomination
  carried_pres = p_pres · bits_pres  race's / of the presidency race's
                   entropy: the shares over a race add up to its entropy

Interdependence is co-movement of odds — how the market reprices candidates
together — estimated the way the Vance–Rubio Standoff estimates it: the
Pearson correlation ρ of daily innovations on the probit scale.
  raw ρ       every pair of liquid candidates: rivals (< 0), allies (> 0)
  partial ρ   given every other liquid candidate of the group at once — the
              direct link, not one running through the rest of the field
  R²          the share of a candidate's daily repricing the others explain
Within one race the outcomes are linked by construction (exactly one nominee),
so that linkage is a function of today's prices rather than of history;
co-movement is where something can be learned. Across parties the outcomes
are not linked by construction, and the marginals alone bound their joint far
too loosely to publish it, so no joint is published here.

.venv/bin/python -m pipeline.candidate
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from . import index as ix
from . import standoff as so
from .config import CANDIDATE_DIR, CANDIDATE_PATHS, MARKETS

LIQ_PRICE, LIQ_DAYS = 0.05, 100   # liquid: priced at or above this, on this many days
Q_MIN_P = 0.02                    # P(pres | nom) is published only above this nomination price
N_LIVE = 8                        # candidates per race in the dependence matrices
N_CROSS = 6                       # Dem × GOP candidates in the across-parties matrix
N_SHARE = 8                       # candidates itemised in the share table; the rest is bucketed
MIN_PAIR = 120                    # paired innovations before a ρ is published
TRAIL = 180                       # trailing window (paired observations) of the default estimate
WINDOWS = {"3m": 90, "6m": 180, "1y": 365, "All": 0}      # 0 = the whole history
DEFAULT_WINDOW = "6m"
CONF = 0.90                                              # confidence of every published interval
BOOT_B, BOOT_L, BOOT_SEED = 1000, 10, 20261222            # resamples, block length (days), seed
RACES = {"D": ("d28vix", "Democratic primary"),
         "R": ("r28vix", "Republican primary"),
         "G": ("g28vix", "General election")}
GROUPS = {"D": "Democratic primary", "R": "Republican primary",
          "G": "General election", "X": "Across parties"}
REST, OTHER = "__rest__", "__other__"


# ── bits ──────────────────────────────────────────────────────────────────────
def _bits(p) -> np.ndarray:
    """−log2 p (NaN where p is not a positive probability)."""
    p = np.asarray(p, dtype=float)
    pos = np.isfinite(p) & (p > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pos, -np.log2(np.where(pos, p, 1.0)), np.nan)


def _carried(p) -> np.ndarray:
    """−p log2 p: a candidate's share of its race's entropy (0 where unpriced)."""
    p = np.asarray(p, dtype=float)
    pos = np.isfinite(p) & (p > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pos, -p * np.log2(np.where(pos, p, 1.0)), 0.0)


def _carried_frame(Pn: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(_carried(Pn.to_numpy(dtype=float)), index=Pn.index, columns=Pn.columns)


def _h(p) -> np.ndarray:
    """Bernoulli entropy h(p) in bits (0 where p is 0 or 1)."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


# ── dependence ────────────────────────────────────────────────────────────────
def _probit_innov(Pn: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Daily innovations of the probit of each candidate's odds (NaN unpriced)."""
    z = pd.DataFrame(so._probit(Pn[cols].to_numpy(dtype=float)), index=Pn.index, columns=list(cols))
    return z.diff()


def liquid(Pn: pd.DataFrame) -> list[str]:
    """Named candidates ever priced ≥ LIQ_PRICE on ≥ LIQ_DAYS days, dearest first (latest)."""
    last = Pn.iloc[-1].fillna(0.0)
    ok = [c for c in Pn.columns
          if c != OTHER and float(Pn[c].max()) >= LIQ_PRICE and int((Pn[c] > 0).sum()) >= LIQ_DAYS]
    return sorted(ok, key=lambda c: -float(last.get(c, 0.0)))


def partial_corr(C: np.ndarray) -> np.ndarray:
    """−ωᵢⱼ/√(ωᵢᵢωⱼⱼ) from the precision matrix of the correlation matrix C:
    the correlation of i and j given every other column at once."""
    Pm = np.linalg.pinv(np.asarray(C, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return -Pm / np.sqrt(np.outer(np.diag(Pm), np.diag(Pm)))


def explained(X: np.ndarray) -> np.ndarray:
    """R² of each column regressed on all the others (with an intercept)."""
    X = np.asarray(X, dtype=float)
    out = []
    for i in range(X.shape[1]):
        y = X[:, i]
        Xo = np.column_stack([np.delete(X, i, axis=1), np.ones(len(X))])
        beta, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        res = y - Xo @ beta
        tot = float(((y - y.mean()) ** 2).sum())
        out.append(1.0 - float((res ** 2).sum()) / tot if tot > 0.0 else float("nan"))
    return np.array(out)


def unique_shares(X: np.ndarray, R2: np.ndarray | None) -> np.ndarray:
    """U[i, j] = what i alone accounts for of j's moves: the share the group
    explains of j with i in it, less the share it explains with i left out
    (the squared semipartial correlation). Unlike a correlation it has a
    direction: i's hold on j is not j's hold on i, because the two start from
    different baselines. NaN where j never moved; 0 for an i that never did."""
    k = X.shape[1]
    U = np.full((k, k), np.nan)
    if R2 is None:
        return U
    for i in range(k):
        keep = [c for c in range(k) if c != i]
        if len(keep) < 2:
            continue
        R2_without = explained(X[:, keep])
        for pos, j in enumerate(keep):
            if np.isfinite(R2[j]) and np.isfinite(R2_without[pos]):
                U[i, j] = max(R2[j] - R2_without[pos], 0.0)
    # the same shares by another route, the precision matrix of the candidates
    # that moved: U[i, j] = 1/(ω_jj − ω_ij²/ω_ii) − 1/ω_jj, in which j is the
    # response. A disagreement means the formula, or its direction, is off.
    live = np.flatnonzero(np.isfinite(R2))
    if len(live) >= 3:
        W = np.linalg.pinv(np.corrcoef(X[:, live], rowvar=False))
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in live:
                for j in live:
                    if i != j and np.isfinite(U[i, j]):
                        alt = 1.0 / (W[j, j] - W[i, j] ** 2 / W[i, i]) - 1.0 / W[j, j]
                        if not np.isclose(U[i, j], alt, atol=1e-6):
                            raise ValueError(f"unique share of column {i} in column {j} "
                                             f"({U[i, j]:.6f}) disagrees with the precision matrix ({alt:.6f})")
    return U


def _window(s: pd.Series, w: int) -> pd.Series:
    return s.tail(w) if w else s


# ── build ─────────────────────────────────────────────────────────────────────
def build_candidate() -> dict | None:
    """Every Candidate Entropy table from the committed panels; None if a
    market has not been bootstrapped."""
    for key, _ in RACES.values():
        if not MARKETS[key].paths["panel_daily"].exists():
            return None
    P = {r: ix.normalized_field(pd.read_parquet(MARKETS[k].paths["panel_daily"]))
         for r, (k, _) in RACES.items()}
    Pd, Pr, Pg = P["D"], P["R"], P["G"]
    live = {r: liquid(Pn) for r, Pn in P.items()}
    last, prev = Pg.index[-1], Pg.index[-2]

    # ── per-candidate daily table (both contracts, liquid in either race) ────
    named_g = set(Pg.columns) - {OTHER}
    board = [c for c in set(live["D"]) | set(live["R"]) | set(live["G"])
             if c in named_g and (c in Pd.columns or c in Pr.columns)]

    def rank(Pn: pd.DataFrame, c: str) -> float:      # the latest odds, dearest first
        v = float(Pn[c].iloc[-1]) if c in Pn.columns else float("nan")
        return -v if np.isfinite(v) else 0.0

    # by presidency odds; a tie by the nomination odds, then by name — the order
    # of a set differs from one run to the next, and two candidates sit tied
    board.sort(key=lambda c: (rank(Pg, c), rank(Pd, c) if c in Pd.columns else rank(Pr, c), c))
    frames = []
    for c in board:
        nom, party = (Pd, "Dem") if c in Pd.columns else (Pr, "Rep")
        idx = Pg.index.intersection(nom.index)
        pn = nom.loc[idx, c].where(lambda v: v > 0.0).to_numpy(dtype=float)
        pg = Pg.loc[idx, c].where(lambda v: v > 0.0).to_numpy(dtype=float)
        both = np.isfinite(pn) & np.isfinite(pg)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(both & (pn >= Q_MIN_P) & (pg <= pn), pg / pn, np.nan)
        frames.append(pd.DataFrame({
            "date": idx, "candidate": c, "party": party,
            "p_nom": pn, "p_pres": pg, "q": q,
            "bits_nom": _bits(pn), "bits_gn": _bits(q), "bits_pres": _bits(pg),
            "carried_nom": _carried(pn), "carried_pres": _carried(pg),
        }))
    daily = pd.concat(frames, ignore_index=True).set_index("date")
    daily.index.name = "date"

    # ── entropy carried per race: top candidates itemised, the rest bucketed ─
    share = {}
    for r, Pn in P.items():
        car = _carried_frame(Pn)
        top = live[r][:N_SHARE]
        for c in top:
            share[f"{r}|{c}"] = car[c]
        share[f"{r}|{REST}"] = car[[c for c in Pn.columns if c != OTHER and c not in top]].sum(axis=1)
        share[f"{r}|{OTHER}"] = car[OTHER]
    share_df = pd.DataFrame(share)
    share_df.index.name = "date"

    # ── groups of liquid candidates and their innovations ────────────────────
    common_dr = Pd.index.intersection(Pr.index)
    groups = {
        "D": {"cols": live["D"][:N_LIVE], "X": _probit_innov(Pd, live["D"][:N_LIVE])},
        "R": {"cols": live["R"][:N_LIVE], "X": _probit_innov(Pr, live["R"][:N_LIVE])},
        "G": {"cols": live["G"][:N_LIVE], "X": _probit_innov(Pg, live["G"][:N_LIVE])},
        "X": {"a": live["D"][:N_CROSS], "b": live["R"][:N_CROSS],
              "X": pd.concat([_probit_innov(Pd, live["D"][:N_CROSS]).loc[common_dr],
                              _probit_innov(Pr, live["R"][:N_CROSS]).loc[common_dr]], axis=1)},
    }
    for g, spec in groups.items():
        if g == "X":
            spec["pairs"] = list(itertools.product(spec["a"], spec["b"]))
        else:
            spec["pairs"] = list(itertools.combinations(spec["cols"], 2))

    # ── ρ̂ through time for every pair: expanding (with its n) and trailing ──
    rho = {}
    for g, spec in groups.items():
        X = spec["X"]
        for a, b in spec["pairs"]:
            ok = X[[a, b]].notna().all(axis=1)
            xp, yp = X.loc[ok, a].to_numpy(dtype=float), X.loc[ok, b].to_numpy(dtype=float)
            if len(xp) < MIN_PAIR:
                continue
            r_exp, n_exp = so.expanding_corr(xp, yp, MIN_PAIR)
            r_tr = (pd.Series(xp).rolling(TRAIL, min_periods=MIN_PAIR)
                    .corr(pd.Series(yp)).to_numpy(dtype=float))
            when = X.index[ok]
            stem = f"{g}|{a}|{b}"
            rho[f"{stem}|exp"] = pd.Series(r_exp, index=when).reindex(X.index)
            rho[f"{stem}|r{TRAIL}"] = pd.Series(r_tr, index=when).reindex(X.index)
            rho[f"{stem}|n"] = pd.Series(n_exp, index=when).reindex(X.index)
    rho_df = pd.DataFrame(rho)
    rho_df.index.name = "date"

    # ── latest estimates per window: raw ρ with a block-bootstrap interval,
    #    partial ρ given the group, and each candidate's one-vs-the-field R² ──
    dep_rows, one_rows = [], []
    used: list[str] = []
    for g, spec in groups.items():
        cols = spec["a"] + spec["b"] if g == "X" else spec["cols"]
        Xf = spec["X"][cols]
        okc = Xf.notna().all(axis=1)
        pos = {c: i for i, c in enumerate(cols)}
        for wname, w in WINDOWS.items():
            arr = _window(Xf[okc], w).to_numpy(dtype=float)
            n_c = len(arr)
            if n_c < MIN_PAIR:                       # too short to publish a ρ from
                continue
            if wname not in used:
                used.append(wname)
            R2 = explained(arr)                      # NaN for a candidate that never moved
            U = unique_shares(arr, R2)
            PC = None
            moving = np.flatnonzero(arr.std(axis=0) > 0.0)
            if len(moving) >= 3:                     # a pinned candidate sits out the inverse
                PC = np.full((len(cols), len(cols)), np.nan)
                PC[np.ix_(moving, moving)] = partial_corr(np.corrcoef(arr[:, moving], rowvar=False))
            for a, b in spec["pairs"]:
                ok = Xf[[a, b]].notna().all(axis=1)
                xp, yp = _window(Xf.loc[ok, a], w).to_numpy(dtype=float), _window(Xf.loc[ok, b], w).to_numpy(dtype=float)
                n = len(xp)
                rho_, lo, hi = float("nan"), float("nan"), float("nan")
                if n >= MIN_PAIR:
                    rho_ = so.pearson(xp, yp)[0]
                    bs = so.block_bootstrap_corr(xp, yp, B=BOOT_B, L=BOOT_L, seed=BOOT_SEED)
                    bs = bs[np.isfinite(bs)]                  # a flat window resamples to NaN
                    if len(bs):
                        lo, hi = np.percentile(bs, [100.0 * (1.0 - CONF) / 2.0, 100.0 * (1.0 + CONF) / 2.0])
                dep_rows.append({"window": wname, "group": g, "a": a, "b": b, "n": n,
                                 "rho": rho_, "lo": lo, "hi": hi,
                                 "rho_partial": PC[pos[a], pos[b]] if PC is not None else float("nan"),
                                 "n_partial": n_c,
                                 # what each alone accounts for of the other's moves
                                 "a_on_b": U[pos[a], pos[b]], "b_on_a": U[pos[b], pos[a]]})
            if R2 is not None:
                for c, r2 in zip(cols, R2):
                    one_rows.append({"window": wname, "group": g, "candidate": c, "r2": r2, "n": n_c})
    dep = pd.DataFrame(dep_rows)
    one = pd.DataFrame(one_rows)

    # ── summary ──────────────────────────────────────────────────────────────
    def race_stats(r: str) -> dict:
        car = _carried_frame(P[r])
        H, H_prev = float(car.iloc[-1].sum()), float(car.iloc[-2].sum())
        prices = P[r].iloc[-1].fillna(0.0)
        top = np.sort(car.iloc[-1].to_numpy(dtype=float))[::-1]
        return {"H": H, "H_prev": H_prev, "eff": 2.0 ** H,
                "top1_share": float(top[0]) / H if H > 0.0 else float("nan"),
                "top3_share": float(top[:3].sum()) / H if H > 0.0 else float("nan"),
                # total correlation: how much the candidates' separate "will they
                # win?" questions overlap, because exactly one of them can
                "total_corr": float(_h(prices[prices > 0.0].to_numpy()).sum()) - H,
                "n_priced": int((prices > 0.0).sum()), "n_liquid": len(live[r])}

    strongest = {}
    for g in groups:
        cur = dep[(dep["window"] == DEFAULT_WINDOW) & (dep["group"] == g) & dep["rho"].notna()]
        if cur.empty:
            continue

        def pick(row):
            return {"a": row["a"], "b": row["b"], "rho": row["rho"], "lo": row["lo"], "hi": row["hi"],
                    "n": int(row["n"])}
        lo_row, hi_row = cur.loc[cur["rho"].idxmin()], cur.loc[cur["rho"].idxmax()]
        strongest[g] = {"rival": pick(lo_row), "ally": pick(hi_row) if hi_row["rho"] > 0.0 else None}

    snap = daily.loc[last].set_index("candidate")
    board_rows = []
    for c in board:
        if c not in snap.index:
            continue
        row, before = snap.loc[c], daily.loc[prev].set_index("candidate").loc[c]
        board_rows.append({
            "candidate": c, "party": row["party"],
            "p_nom": row["p_nom"], "p_pres": row["p_pres"], "q": row["q"],
            "bits_nom": row["bits_nom"], "bits_gn": row["bits_gn"], "bits_pres": row["bits_pres"],
            "carried_nom": row["carried_nom"], "carried_pres": row["carried_pres"],
            "change": row["p_pres"] - before["p_pres"],
            "thin": not (np.isfinite(row["p_nom"]) and row["p_nom"] >= Q_MIN_P)})

    stats = {
        "last_date": str(last.date()), "prev_date": str(prev.date()), "n_days": int(len(Pg)),
        "races": {r: {"name": name, **race_stats(r)} for r, (_, name) in RACES.items()},
        "groups": {g: {"name": GROUPS[g],
                       "candidates": spec["a"] + spec["b"] if g == "X" else spec["cols"],
                       "a": spec.get("a"), "b": spec.get("b"), "pairs": len(spec["pairs"])}
                   for g, spec in groups.items()},
        "strongest": strongest,
        "board": board_rows,
        "windows": used, "default_window": DEFAULT_WINDOW,
        "min_pair": MIN_PAIR, "trail": TRAIL, "q_min_p": Q_MIN_P, "conf": CONF,
    }
    return {"daily": daily, "share": share_df, "rho": rho_df, "dep": dep, "one": one,
            "stats": _jsonable(stats)}


def _jsonable(o):
    """Plain JSON types: numpy scalars to Python, non-finite floats to null."""
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o


def build_and_write() -> bool:
    """Rebuild from the committed panels and persist the app-facing outputs.
    Returns False (and writes nothing) if a market has not been bootstrapped."""
    out = build_candidate()
    if out is None:
        return False
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    f32 = {"p_nom": "float32", "p_pres": "float32", "q": "float32",
           "bits_nom": "float32", "bits_gn": "float32", "bits_pres": "float32",
           "carried_nom": "float32", "carried_pres": "float32"}
    out["daily"].astype(f32).to_parquet(CANDIDATE_PATHS["daily"])
    out["share"].astype("float32").to_parquet(CANDIDATE_PATHS["share"])
    rho_out = out["rho"].astype("float32")
    n_cols = [c for c in rho_out.columns if c.endswith("|n")]
    rho_out[n_cols] = rho_out[n_cols].astype("Int16")      # counts compress; float-encoded counts do not
    # zstd without dictionaries: a dictionary is the wrong encoding both for
    # noisy floats and for 775 distinct monotone counts (1.39 MB → 0.88 MB)
    rho_out.to_parquet(CANDIDATE_PATHS["rho"], compression="zstd", use_dictionary=False)
    out["dep"].to_parquet(CANDIDATE_PATHS["dep"])
    out["one"].to_parquet(CANDIDATE_PATHS["one"])
    CANDIDATE_PATHS["stats"].write_text(json.dumps(out["stats"], indent=2) + "\n")
    S = out["stats"]
    races = "  ".join(f"{S['races'][r]['name'].split()[0]} {S['races'][r]['H']:.2f} b" for r in RACES)
    print(f"wrote candidate outputs → {CANDIDATE_DIR}  "
          f"({S['n_days']} days · last {S['last_date']} · {len(S['board'])} candidates)\n"
          f"  entropy carried: {races}")
    for g, s in S["strongest"].items():
        r = s["rival"]
        ally = (f" · strongest ally {s['ally']['a']} × {s['ally']['b']} {s['ally']['rho']:+.2f}"
                if s["ally"] else "")
        print(f"  {GROUPS[g]:19s} strongest rivalry {r['a']} × {r['b']} {r['rho']:+.2f} "
              f"[{r['lo']:+.2f}, {r['hi']:+.2f}]{ally}")
    return True


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="build the Candidate Entropy (CE) tables").parse_args(argv)
    if not build_and_write():
        raise SystemExit("candidate build needs all three markets bootstrapped")


if __name__ == "__main__":
    main()
