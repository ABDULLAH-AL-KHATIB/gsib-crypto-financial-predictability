#!/usr/bin/env python3
"""Recalculate multiple-testing adjustments and selected CP intervals.

Run from this directory:
    python postprocess_bh_by_cp.py

The source runner saved plus-one Monte Carlo p-values but did not separately
save raw permutation exceedance counts. Counts below are reconstructed as
r = round(p * (B + 1) - 1), and are checked for compatibility with the
plus-one p-value grid. CP intervals are therefore reconstructed, not sourced
from archived raw count vectors.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def adjust_bh(p_values):
    """Benjamini-Hochberg adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must be a finite 1-D array in [0, 1].")
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def adjust_by(p_values):
    """Benjamini-Yekutieli adjustment for arbitrary dependence."""
    p = np.asarray(p_values, dtype=float)
    return np.minimum(1.0, adjust_bh(p) * np.sum(1.0 / np.arange(1, len(p) + 1)))


def infer_exceedances(p_value, B):
    """Recover r from p=(r+1)/(B+1), with a strict grid check."""
    r_float = float(p_value) * (int(B) + 1) - 1
    r = int(round(r_float))
    if r < 0 or r > B or not np.isclose((r + 1) / (B + 1), p_value, atol=1e-10):
        raise ValueError(f"p={p_value} is not on the plus-one grid for B={B}.")
    return r


def cp95(B, r):
    """Two-sided exact 95% Clopper-Pearson interval for exceedance rate."""
    lo = 0.0 if r == 0 else float(beta.ppf(0.025, r, B - r + 1))
    hi = 1.0 if r == B else float(beta.ppf(0.975, r + 1, B - r))
    return lo, hi


def main():
    # Return comparisons: distinct four-test linear family, 20 conditional
    # learner tests, and the combined 24-test family.
    t2 = pd.read_csv(RESULTS / "table2_linear_vs_nonlinear.csv")
    linear = t2["Estimator"].eq("Linear VAR (Pairwise)")
    if int(linear.sum()) != 4 or int((~linear).sum()) != 20:
        raise ValueError("Expected 4 linear and 20 conditional return tests.")
    t2["q_BH_linear4"] = np.nan
    t2["q_BY_linear4"] = np.nan
    t2.loc[linear, "q_BH_linear4"] = adjust_bh(t2.loc[linear, "p_value"])
    t2.loc[linear, "q_BY_linear4"] = adjust_by(t2.loc[linear, "p_value"])
    t2["q_BH_conditional20"] = np.nan
    t2.loc[~linear, "q_BH_conditional20"] = adjust_bh(t2.loc[~linear, "p_value"])
    t2["q_BH_combined24"] = adjust_bh(t2["p_value"])
    t2.to_csv(RESULTS / "table2_multiple_testing_recalculated.csv", index=False)

    # Return and volatility directed networks. Verify the runner's BH results.
    for stem in ("table3a_return_network_fdr", "table3b_volatility_network_fdr"):
        net = pd.read_csv(RESULTS / f"{stem}.csv")
        bh = adjust_bh(net["p_value"])
        if not np.allclose(bh, net["p_value_fdr"], atol=5e-7):
            raise ValueError(f"Saved BH values do not reproduce for {stem}.")
        net["q_BH_recalculated"] = bh
        net["q_BY"] = adjust_by(net["p_value"])
        out_stem = stem.replace("_fdr", "_BH_BY")
        net.to_csv(RESULTS / f"{out_stem}.csv", index=False)

    # Ten-bank panel: full 15-test family.
    panel = pd.read_csv(RESULTS / "table4_gsib_banking_panel.csv")
    if len(panel) != 15:
        raise ValueError("Expected 15 bank-panel predictor-by-learner tests.")
    panel["q_BH_15"] = adjust_bh(panel["p_value"])
    panel["q_BY_15"] = adjust_by(panel["p_value"])
    panel.to_csv(RESULTS / "table4_gsib_banking_panel_BH_BY.csv", index=False)

    # Six retrospective regime comparisons.
    regimes = pd.read_csv(RESULTS / "table6_regime_stability.csv")
    if len(regimes) != 6:
        raise ValueError("Expected six exploratory regime comparisons.")
    regimes["q_BH_6"] = adjust_bh(regimes["p_value"])
    regimes["q_BY_6"] = adjust_by(regimes["p_value"])
    regimes.to_csv(RESULTS / "table6_regime_stability_BH_BY.csv", index=False)

    cases = [
        ("Network: VIX -> S&P 500 range volatility", 1999, 0.0005),
        ("Network: S&P 500 range volatility -> TNX", 1999, 0.0020),
        ("Panel: VIX -> Bank (XGBoost)", 999, 0.0010),
        ("Panel: VIX -> Bank (HistGB)", 999, 0.0010),
        ("Panel: VIX -> Bank (CNN-LSTM)", 49, 0.0200),
        ("Regime 3: Bitcoin volatility -> Bank", 999, 0.0230),
    ]
    rows = []
    for label, B, p in cases:
        r = infer_exceedances(p, B)
        lo, hi = cp95(B, r)
        rows.append({
            "Result": label,
            "B": B,
            "Inferred exceedances": r,
            "Reported p": p,
            "CP95 lower": lo,
            "CP95 upper": hi,
            "CP 95% interval": f"[{lo:.8f}, {hi:.8f}]",
            "Count source": "inferred from archived plus-one p-value; raw count vector unavailable",
        })
    pd.DataFrame(rows).to_csv(RESULTS / "table7_monte_carlo_resolution_CP.csv", index=False)
    print("BH/BY adjustments and reconstructed CP intervals written to results/.")


if __name__ == "__main__":
    main()
