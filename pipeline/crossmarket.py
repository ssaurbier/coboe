"""Cross-market information theory across D28VIX, R28VIX, and G28VIX.

Computes two coupled signals directly from the three existing daily panels
(zero additional API pulls):

  1. Hierarchical Entropy Decomposition of G28VIX (Chain Rule of Entropy):
       H(Winner) = H(Bloc) + H(Candidate | Bloc)
     splitting general-election uncertainty into inter-party/bloc uncertainty
     (plus pure two-party toss-up entropy H₂ ∈ [0, 1] bit) versus intra-party
     primary candidate uncertainty.

  2. Electability Divergence (Cross-Market KL Divergence):
       D_KL(p̂_{G | Party} || p̂_{Primary})  [bits]
     measuring how differently the general-election market weights each party's
     candidates compared to that party's primary market — zero iff all
     candidates within a party have identical implied general-election
     electability P(Win General | Win Nomination).

  .venv/bin/python -m pipeline.crossmarket
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import index as ix
from .config import CROSSMARKET_DIR, CROSSMARKET_PATHS, MARKETS


def _entropy_bits(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w) & (w > 0.0)]
    if len(w) == 0:
        return 0.0
    s = float(w.sum())
    if s <= 0.0:
        return 0.0
    p = w / s
    return float(-(p * np.log2(p)).sum())


def _party_electability_kl(g_row: pd.Series, prim_row: pd.Series,
                           cols: list[str]) -> float:
    """D_KL_bits(p̂_{G | Party} || p̂_{Primary}) over the active candidate overlap."""
    g_sub = g_row[cols].to_numpy(dtype=float)
    p_sub = prim_row[cols].to_numpy(dtype=float)
    both = np.isfinite(g_sub) & np.isfinite(p_sub) & (g_sub > 0.0) & (p_sub > 0.0)
    if int(both.sum()) < 2:
        return float("nan")
    gv = g_sub[both] / float(g_sub[both].sum())
    pv = p_sub[both] / float(p_sub[both].sum())
    return float(max(0.0, float((gv * np.log2(gv / pv)).sum())))


def build_crossmarket() -> tuple[pd.DataFrame, dict] | None:
    """Build daily cross-market frame + summary stats from committed panels.
    Returns None if any of the three markets has not been bootstrapped yet."""
    for key in ("d28vix", "r28vix", "g28vix"):
        if not MARKETS[key].paths["panel_daily"].exists():
            return None

    p_d = pd.read_parquet(MARKETS["d28vix"].paths["panel_daily"])
    p_r = pd.read_parquet(MARKETS["r28vix"].paths["panel_daily"])
    p_g = pd.read_parquet(MARKETS["g28vix"].paths["panel_daily"])

    s_d = pd.read_parquet(MARKETS["d28vix"].paths["db_daily"])
    s_r = pd.read_parquet(MARKETS["r28vix"].paths["db_daily"])
    s_g = pd.read_parquet(MARKETS["g28vix"].paths["db_daily"])

    v_d = pd.read_parquet(MARKETS["d28vix"].paths["db_vol_daily"])
    v_r = pd.read_parquet(MARKETS["r28vix"].paths["db_vol_daily"])
    v_g = pd.read_parquet(MARKETS["g28vix"].paths["db_vol_daily"])

    Pn_d = ix.normalized_field(p_d)
    Pn_r = ix.normalized_field(p_r)
    Pn_g = ix.normalized_field(p_g)

    common = Pn_g.index.intersection(Pn_d.index).intersection(Pn_r.index).sort_values()
    if common.empty:
        return None

    dem_cols = sorted((set(p_g.columns) & set(p_d.columns)) - set(p_r.columns))
    rep_cols = sorted((set(p_g.columns) & set(p_r.columns)) - set(p_d.columns))
    oth_cols = sorted(set(Pn_g.columns) - set(dem_cols) - set(rep_cols))

    rows: list[dict] = []
    for dt in common:
        g_row = Pn_g.loc[dt].fillna(0.0)
        d_row = Pn_d.loc[dt].fillna(0.0)
        r_row = Pn_r.loc[dt].fillna(0.0)

        p_dem = float(g_row[dem_cols].sum())
        p_rep = float(g_row[rep_cols].sum())
        p_oth = float(g_row[oth_cols].sum())

        H_total = _entropy_bits(g_row.to_numpy())
        H_bloc = _entropy_bits(np.array([p_dem, p_rep, p_oth]))
        H_c_dem = _entropy_bits(g_row[dem_cols].to_numpy()) if p_dem > 0.0 else 0.0
        H_c_rep = _entropy_bits(g_row[rep_cols].to_numpy()) if p_rep > 0.0 else 0.0
        H_c_oth = _entropy_bits(g_row[oth_cols].to_numpy()) if p_oth > 0.0 else 0.0
        H_within = p_dem * H_c_dem + p_rep * H_c_rep + p_oth * H_c_oth

        p_2 = p_dem + p_rep
        H_2party = _entropy_bits(np.array([p_dem, p_rep])) if p_2 > 0.0 else float("nan")
        dem_share_2p = (100.0 * p_dem / p_2) if p_2 > 0.0 else float("nan")
        party_share_pct = (100.0 * H_bloc / H_total) if H_total > 0.0 else float("nan")

        kl_dem = _party_electability_kl(g_row, d_row, dem_cols)
        kl_rep = _party_electability_kl(g_row, r_row, rep_cols)
        if p_2 > 0.0 and (np.isfinite(kl_dem) or np.isfinite(kl_rep)):
            w_d = p_dem if np.isfinite(kl_dem) else 0.0
            w_r = p_rep if np.isfinite(kl_rep) else 0.0
            kl_comb = ((w_d * (kl_dem if np.isfinite(kl_dem) else 0.0)
                        + w_r * (kl_rep if np.isfinite(kl_rep) else 0.0))
                       / max(w_d + w_r, 1e-12))
        else:
            kl_comb = float("nan")

        rows.append({
            "date": dt,
            "H_total": H_total,
            "H_bloc": H_bloc,
            "H_within": H_within,
            "H_2party": H_2party,
            "H_c_dem": H_c_dem,
            "H_c_rep": H_c_rep,
            "party_share_pct": party_share_pct,
            "p_dem": p_dem,
            "p_rep": p_rep,
            "p_other": p_oth,
            "dem_share_2p": dem_share_2p,
            "elect_kl_comb": kl_comb,
            "elect_kl_dem": kl_dem,
            "elect_kl_rep": kl_rep,
        })

    df = pd.DataFrame(rows).set_index("date")
    df.index.name = "date"

    # Attach Information Tempo across all 3 markets + pooled risk dollar volume
    for idx_name, sdf in (("D28VIX", s_d), ("R28VIX", s_r), ("G28VIX", s_g)):
        for suf in ("T30", "T7"):
            col = f"{idx_name}_{suf}"
            if col in sdf.columns:
                df[col] = sdf[col].reindex(common)

    vol_sum = (v_d["dollars"].reindex(common).fillna(0.0)
               + v_r["dollars"].reindex(common).fillna(0.0)
               + v_g["dollars"].reindex(common).fillna(0.0))
    df["vol_dollars"] = vol_sum

    # Summary stats + latest Top-5 per-party implied electability breakdown
    last_dt = df.index[-1]
    prev_dt = df.index[-2] if len(df) >= 2 else last_dt
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2] if len(df) >= 2 else last_row

    h2_last = float(last_row["H_2party"])
    h2_prev = float(prev_row["H_2party"])
    h2_chg = h2_last - h2_prev
    h2_chg_pct = (h2_chg / h2_prev * 100.0) if h2_prev > 0 else 0.0

    year_ago = last_dt - pd.DateOffset(years=1)
    w52 = df.loc[df.index > year_ago]

    # Top 5 Dem & Rep implied conditional general-election win rates: P(G | Nom)
    g_last = Pn_g.loc[last_dt].fillna(0.0)
    d_last = Pn_d.loc[last_dt].fillna(0.0)
    r_last = Pn_r.loc[last_dt].fillna(0.0)

    top_elect: list[dict] = []
    for party, cols, prim in (("Dem", dem_cols, d_last), ("Rep", rep_cols, r_last)):
        ranked = prim[cols].sort_values(ascending=False).head(5)
        for cand, p_prim in ranked.items():
            p_p = float(p_prim)
            p_g_val = float(g_last[cand])
            cond = (p_g_val / p_p) if p_p > 0.0 else float("nan")
            top_elect.append({
                "party": party,
                "candidate": cand,
                "p_primary": round(p_p * 100.0, 2),
                "p_general": round(p_g_val * 100.0, 2),
                "p_win_given_nom": round(cond * 100.0, 1) if np.isfinite(cond) else None,
            })

    stats = {
        "last_date": str(last_dt.date()),
        "prev_date": str(prev_dt.date()),
        "n_days": int(len(df)),
        "n_dem_overlap": len(dem_cols),
        "n_rep_overlap": len(rep_cols),
        # Headline quote strip: Two-Party Uncertainty H_2party (bits, 0–1)
        "H_2party": round(h2_last, 3),
        "H_2party_prev": round(h2_prev, 3),
        "H_2party_change": round(h2_chg, 3),
        "H_2party_change_pct": round(h2_chg_pct, 2),
        # Decomposition
        "H_total": round(float(last_row["H_total"]), 3),
        "H_bloc": round(float(last_row["H_bloc"]), 3),
        "H_within": round(float(last_row["H_within"]), 3),
        "H_c_dem": round(float(last_row["H_c_dem"]), 3),
        "H_c_rep": round(float(last_row["H_c_rep"]), 3),
        "party_share_pct": round(float(last_row["party_share_pct"]), 1),
        "dem_share_2p": round(float(last_row["dem_share_2p"]), 1),
        "rep_share_2p": round(100.0 - float(last_row["dem_share_2p"]), 1),
        "p_other_pct": round(float(last_row["p_other"]) * 100.0, 1),
        # Electability divergence (bits)
        "elect_kl_comb": round(float(last_row["elect_kl_comb"]), 4),
        "elect_kl_dem": round(float(last_row["elect_kl_dem"]), 4),
        "elect_kl_rep": round(float(last_row["elect_kl_rep"]), 4),
        "elect_kl_comb_prev": round(float(prev_row["elect_kl_comb"]), 4),
        # 52w / All-Time ranges for H_2party & elect_kl_comb
        "w52_h2_high": round(float(w52["H_2party"].max()), 3),
        "w52_h2_low": round(float(w52["H_2party"].min()), 3),
        "w52_elect_high": round(float(w52["elect_kl_comb"].max()), 4),
        "w52_elect_low": round(float(w52["elect_kl_comb"].min()), 4),
        # Tempo readings across all three races
        "D28VIX_T30": round(float(last_row["D28VIX_T30"]), 2) if pd.notna(last_row.get("D28VIX_T30")) else None,
        "R28VIX_T30": round(float(last_row["R28VIX_T30"]), 2) if pd.notna(last_row.get("R28VIX_T30")) else None,
        "G28VIX_T30": round(float(last_row["G28VIX_T30"]), 2) if pd.notna(last_row.get("G28VIX_T30")) else None,
        "top_electability": top_elect,
    }
    return df, stats


def build_and_write() -> bool:
    """Compute and persist cross-market outputs if all 3 markets exist."""
    res = build_crossmarket()
    if res is None:
        return False
    df, stats = res
    CROSSMARKET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CROSSMARKET_PATHS["daily"])
    df.to_csv(CROSSMARKET_PATHS["csv"])
    CROSSMARKET_PATHS["stats"].write_text(json.dumps(stats, indent=2) + "\n")
    print(f"wrote cross-market outputs → {CROSSMARKET_DIR}  "
          f"({len(df)} days · last {stats['last_date']} · "
          f"H₂={stats['H_2party']:.3f}b · KL_Dem={stats['elect_kl_dem']:.4f}b · "
          f"KL_Rep={stats['elect_kl_rep']:.4f}b)")
    return True


def main() -> None:
    if not build_and_write():
        raise SystemExit("cross-market build requires all three bootstrapped markets")


if __name__ == "__main__":
    main()
