"""
Master Replication Script for Peer Review (Brent Proxy; B=999 main / B=1999 volatility network)
Author: [omitted for double-anonymized review]
"""

import contextlib
import importlib.metadata
import io
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import jarque_bera, kurtosis, skew
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, grangercausalitytests, kpss

import deepcausality
from deepcausality import CausalityTest, ConditionalCausalityTest, PanelCausalityTest
from deepcausality.plotting import (
    plot_bidirectional_comparison,
    plot_causality_result,
    plot_panel_comparison,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2020-01-01"
END_DATE = "2026-12-01"
SEED = 42
N_PERMS = 999          # 999 Monte Carlo draws; minimum plus-one p-value = 0.001
N_PERMS_NET_VOL = 1999  # 1,999 draws; plus-one p-value floor = 0.0005

try:
    import tensorflow as tf
    HAS_GPU = len(tf.config.list_physical_devices("GPU")) > 0
except Exception:
    HAS_GPU = False

N_PERMS_DL = 49 if HAS_GPU else 29  # Separate, low-resolution neural-network budget

MACRO = {
    "SP500": "^GSPC", "VIX": "^VIX", "TNX": "^TNX",
    "BTC": "BTC-USD", "GOLD": "GC=F", "BRENT": "BZ=F",  # NYMEX Brent Last Day Financial futures proxy
}
BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS", "HSBC", "UBS", "BCS", "DB"]


def log_environment():
    pkgs = [
        "deep-nonlinear-causality", "numpy", "pandas", "scipy", "scikit-learn",
        "statsmodels", "xgboost", "tensorflow", "matplotlib", "yfinance",
    ]
    vers = {}
    for p in pkgs:
        try:
            vers[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            vers[p] = "not_installed"
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "deepcausality_version": getattr(deepcausality, "__version__", "unknown"),
        "seed": SEED,
        "has_gpu": HAS_GPU,
        "n_permutations_ml": N_PERMS,
        "n_permutations_dl": N_PERMS_DL,
        "n_permutations_vol_network": N_PERMS_NET_VOL,
        "packages": vers,
    }
    (OUT_DIR / "environment_versions.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def save_tbl(df, name, fmt="%.4f"):
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    tex = df.to_latex(index=False, float_format=fmt, escape=True)
    (OUT_DIR / f"{name}.tex").write_text(tex, encoding="utf-8")


def parkinson_vol(h, l, cmin=1e-6):
    hl = np.maximum(h / np.maximum(l, cmin), 1.0 + 1e-8)
    return 100.0 * np.sqrt((np.log(hl) ** 2) / (4.0 * np.log(2.0)))


def lin_granger_p(y_s, x_s, lag=2):
    arr = np.column_stack([y_s, x_s])
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(grangercausalitytests(arr, maxlag=[lag])[lag][0]["ssr_ftest"][1])


def load_or_download_ohlc():
    f_c = DATA_DIR / "raw_close.csv"
    f_h = DATA_DIR / "raw_high.csv"
    f_l = DATA_DIR / "raw_low.csv"
    f_meta = DATA_DIR / "raw_ohlc_metadata.json"

    expected_meta = {
        "provider": "Yahoo Finance via yfinance",
        "macro_tickers": MACRO,
        "banks": BANKS,
        "start_date_inclusive": START_DATE,
        "end_date_exclusive": END_DATE,
        "auto_adjust": True,
    }
    expected_columns = set(MACRO) | set(BANKS)

    # Never reuse an unlabelled cache: the previous CL=F cache could otherwise
    # be mistaken for the new BZ=F series because the CSV files have generic names.
    if all(p.exists() for p in (f_c, f_h, f_l, f_meta)):
        try:
            cached_meta = json.loads(f_meta.read_text(encoding="utf-8"))
            C = pd.read_csv(f_c, index_col=0, parse_dates=True)
            H = pd.read_csv(f_h, index_col=0, parse_dates=True)
            L = pd.read_csv(f_l, index_col=0, parse_dates=True)
            columns_ok = all(
                expected_columns.issubset(set(frame.columns))
                for frame in (C, H, L)
            )
            brent_positive = (
                C["BRENT"].dropna().gt(0).all()
                and H["BRENT"].dropna().gt(0).all()
                and L["BRENT"].dropna().gt(0).all()
            ) if columns_ok else False
            if cached_meta == expected_meta and columns_ok and brent_positive:
                print("[1/7] Loading verified OHLC cache (ticker metadata match: BZ=F).")
                return C, H, L
        except Exception as exc:
            print(f"[1/7] Cached OHLC files failed validation ({exc}); refreshing.")

    print("[1/7] Downloading fresh daily OHLC data from Yahoo Finance (2020-2026)...")
    raw = yf.download(
        list(MACRO.values()) + BANKS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw is None or raw.empty or not all(
        field in raw for field in ("Close", "High", "Low")
    ):
        raise RuntimeError(
            "Yahoo Finance returned no usable OHLC data. Check connectivity or retry later."
        )

    inv = {ticker: name for name, ticker in MACRO.items()}
    C = raw["Close"].copy().rename(columns=inv)
    H = raw["High"].copy().rename(columns=inv)
    L = raw["Low"].copy().rename(columns=inv)

    missing = {
        frame_name: sorted(expected_columns.difference(frame.columns))
        for frame_name, frame in (("Close", C), ("High", H), ("Low", L))
    }
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        raise RuntimeError(
            f"Yahoo Finance data are missing required macro/bank columns: {missing}"
        )

    ordered_columns = list(MACRO) + BANKS
    C, H, L = C[ordered_columns], H[ordered_columns], L[ordered_columns]

    for field_name, frame in (("Close", C), ("High", H), ("Low", L)):
        brent_values = frame["BRENT"].dropna()
        if brent_values.empty or not np.isfinite(brent_values).all():
            raise RuntimeError(f"The downloaded Brent {field_name} series is empty or non-finite.")
        if (brent_values <= 0).any():
            raise RuntimeError(
                f"The BZ=F Brent {field_name} series contains non-positive values; "
                "the script will not apply an artificial price floor."
            )
    paired_hl = H["BRENT"].notna() & L["BRENT"].notna()
    if (H.loc[paired_hl, "BRENT"] < L.loc[paired_hl, "BRENT"]).any():
        raise RuntimeError("Downloaded Brent high/low values are inconsistent.")

    C.to_csv(f_c)
    H.to_csv(f_h)
    L.to_csv(f_l)
    f_meta.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    return C, H, L

def run_diagnostics(df_in):
    rows = []
    for col in df_in.columns:
        s = df_in[col].dropna().values
        adf_stat, adf_p = adfuller(s, autolag="AIC")[:2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = kpss(s, regression="c", nlags="auto")[1]
        rows.append({
            "Series": col, "N": len(s), "Mean": np.mean(s), "Std": np.std(s, ddof=1),
            "Skew": skew(s), "Kurtosis": kurtosis(s), "JB_p": jarque_bera(s)[1],
            "ADF_stat": adf_stat, "ADF_p": adf_p, "KPSS_p": kpss_p,
            "LB_Q10_p": float(acorr_ljungbox(s, lags=[10], return_df=True)["lb_pvalue"].iloc[0]),
            "LB_Q2_10_p": float(acorr_ljungbox(s ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]),
            "ARCH_LM_p": float(het_arch(s, nlags=10)[1]),
        })
    return pd.DataFrame(rows)


def plot_vol_network_high_contrast(net_df, save_path):
    piv_m = net_df.pivot(index="source", columns="target", values="transfer_entropy_nats").fillna(0.0)
    piv_q = net_df.pivot(index="source", columns="target", values="p_value_fdr").fillna(1.0)
    nodes = list(piv_m.index)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    im = axes[0].imshow(piv_m.values, cmap="YlGnBu")
    axes[0].set_xticks(range(len(nodes)))
    axes[0].set_yticks(range(len(nodes)))
    axes[0].set_xticklabels(nodes, rotation=30, ha="right")
    axes[0].set_yticklabels(nodes)
    axes[0].set_title("Volatility Transfer Entropy (nats; stars = BH-FDR q)")
    vmax = max(float(piv_m.values.max()), 1e-6)
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            val, qv = piv_m.values[i, j], piv_q.values[i, j]
            st = "***" if qv < 0.01 else ("**" if qv < 0.05 else ("*" if qv < 0.10 else ""))
            axes[0].text(j, i, f" {val:.3f}{st}", ha="center", va="center", fontsize=8,
                         color="white" if val > 0.55 * vmax else "black")
    fig.colorbar(im, ax=axes[0], shrink=0.82)

    angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
    pos = {nd: (np.cos(a), np.sin(a)) for nd, a in zip(nodes, angles)}
    ax_g = axes[1]
    for nd, (x0, y0) in pos.items():
        ax_g.scatter([x0], [y0], s=1400, color="#deebf7", edgecolors="#08519c", linewidths=1.8, zorder=3)
        ax_g.text(x0, y0, nd, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=4)

    sig = net_df[(net_df["p_value"] < 0.05) & (net_df["transfer_entropy_nats"] > 0)]
    max_te = max(float(sig["transfer_entropy_nats"].max()), 1e-6) if len(sig) > 0 else 1.0
    for _, row in sig.iterrows():
        x1, y1 = pos[row["source"]]
        x2, y2 = pos[row["target"]]
        is_fdr = bool(row["p_value_fdr"] < 0.05)
        lw = 1.4 + 2.6 * (float(row["transfer_entropy_nats"]) / max_te)
        ax_g.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>,head_length=8,head_width=5", shrinkA=22, shrinkB=22,
            linewidth=lw, linestyle="-" if is_fdr else "--",
            color="#084594" if is_fdr else "#4292c6", alpha=0.9, zorder=2,
        ))
    ax_g.set_xlim(-1.38, 1.38); ax_g.set_ylim(-1.38, 1.38)
    ax_g.set_title("Directed Volatility Graph (Solid: FDR q < 0.05; Dashed: p < 0.05)")
    ax_g.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    log_environment()
    C, H, L = load_or_download_ohlc()

    vm = [m for m in MACRO if m in C and C[m].notna().sum() > 250]
    vb = [b for b in BANKS if b in C and C[b].notna().sum() > 250]
    idx = C[vm + vb].dropna().index
    C, H, L = C.loc[idx], H.loc[idx], L.loc[idx]

    ts_df = pd.DataFrame(index=idx)
    ts_df["SP500_ret"] = 100.0 * np.log(C["SP500"] / C["SP500"].shift(1))
    ts_df["BTC_ret"] = 100.0 * np.log(C["BTC"] / C["BTC"].shift(1))
    ts_df["GOLD_ret"] = 100.0 * np.log(C["GOLD"] / C["GOLD"].shift(1))
    ts_df["BRENT_ret"] = 100.0 * np.log(C["BRENT"] / C["BRENT"].shift(1))
    ts_df["VIX_chg"] = 100.0 * np.log(C["VIX"] / C["VIX"].shift(1))
    ts_df["TNX_chg"] = C["TNX"].diff()
    ts_df = ts_df.dropna()

    vol_df = pd.DataFrame(index=ts_df.index)
    vol_df["SP500_vol"] = parkinson_vol(H["SP500"], L["SP500"]).reindex(ts_df.index)
    vol_df["BTC_vol"] = parkinson_vol(H["BTC"], L["BTC"]).reindex(ts_df.index)
    vol_df["GOLD_vol"] = parkinson_vol(H["GOLD"], L["GOLD"]).reindex(ts_df.index)
    vol_df["BRENT_vol"] = parkinson_vol(H["BRENT"], L["BRENT"]).reindex(ts_df.index)
    vol_df["VIX_level"] = C["VIX"].reindex(ts_df.index)
    vol_df["TNX_abs"] = ts_df["TNX_chg"].abs()
    vol_df = vol_df.dropna()

    ts_df.to_csv(DATA_DIR / "macro_crypto_returns.csv")
    vol_df.to_csv(DATA_DIR / "macro_crypto_volatility.csv")

    panel_rows = []
    for b in vb:
        b_ret = 100.0 * np.log(C[b] / C[b].shift(1))
        sub = pd.DataFrame({
            "bank": b, "date": idx,
            "bank_vol": parkinson_vol(H[b], L[b]),
            "bank_abs_ret": b_ret.abs(),
            "vix_level": C["VIX"],
            "btc_vol": vol_df["BTC_vol"].reindex(idx),
            "sp500_vol": vol_df["SP500_vol"].reindex(idx),
            "brent_vol": vol_df["BRENT_vol"].reindex(idx),
            "tnx_abs": vol_df["TNX_abs"].reindex(idx),
        }).dropna()
        panel_rows.append(sub)
    bp = pd.concat(panel_rows, ignore_index=True)
    bp.to_csv(DATA_DIR / "gsib_banking_panel.csv", index=False)

    # --- STEP 2: TABLE 1 & FIGURE 1 ---
    print(f"[2/7] Diagnostics & Figure 1 ({time.time()-t_start:.1f}s)...")
    save_tbl(run_diagnostics(ts_df), "table1a_returns_diagnostics")
    save_tbl(run_diagnostics(vol_df), "table1b_volatility_diagnostics")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True)
    axes[0].plot(ts_df.index, ts_df["SP500_ret"], lw=0.7, alpha=0.85, label="S&P 500 Return (%)")
    axes[0].plot(ts_df.index, ts_df["BTC_ret"], lw=0.6, alpha=0.55, label="Bitcoin Return (%)")
    axes[0].set_ylabel("Daily Return (%)")
    axes[0].set_title("Daily Equity and Crypto Returns (2020–2026)")
    axes[0].legend(loc="upper right"); axes[0].grid(alpha=0.25)

    avg_bv = bp.groupby("date")["bank_vol"].mean()
    axes[1].plot(avg_bv.index, avg_bv.values, lw=0.9, color="#2ca02c", label="Mean G-SIB Parkinson Volatility (%)")
    axes[1].axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-06-01"), color="gray", alpha=0.18, label="COVID-19 Shock")
    axes[1].axvspan(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-05-15"), color="red", alpha=0.14, label="2023 Banking Stress")
    axes[1].set_ylabel("Volatility (%)")
    axes[1].set_title(f"Cross-Sectional Average G-SIB Parkinson Volatility (N={len(vb)} Banks)")
    axes[1].legend(loc="upper right"); axes[1].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT_DIR / "figure1_market_and_bank_dynamics.png", dpi=300); plt.close(fig)

    # --- STEP 3: TABLE 2 (LINEAR VS. NONLINEAR) ---
    print(f"[3/7] Table 2: Linear VAR vs. Nonlinear ML/DL ({time.time()-t_start:.1f}s)...")
    cond_ts = ConditionalCausalityTest(random_state=SEED)
    hyps = [
        ("BTC_ret -> SP500_ret | Z", "SP500_ret", "BTC_ret", ["VIX_chg", "TNX_chg", "GOLD_ret", "BRENT_ret"]),
        ("SP500_ret -> BTC_ret | Z", "BTC_ret", "SP500_ret", ["VIX_chg", "TNX_chg", "GOLD_ret", "BRENT_ret"]),
        ("VIX_chg -> SP500_ret | Z", "SP500_ret", "VIX_chg", ["BTC_ret", "TNX_chg", "GOLD_ret", "BRENT_ret"]),
        ("BRENT_ret -> SP500_ret | Z", "SP500_ret", "BRENT_ret", ["VIX_chg", "TNX_chg", "GOLD_ret", "BTC_ret"]),
    ]
    specs = [
        ("linear_var", 0, {}),
        ("xgboost", N_PERMS, {"n_estimators": 45, "max_depth": 3, "n_jobs_perm": -1}),
        ("hist_gradient_boosting", N_PERMS, {"max_iter": 40, "max_depth": 4, "n_jobs_perm": -1}),
        ("kernel_ridge", N_PERMS, {"kr_alpha": 1.0, "n_jobs_perm": -1}),
        ("res_mlp", N_PERMS_DL, {"epochs": 10, "batch_size": 64, "hidden_units": 32, "warm_start": False}),
        ("cnn_lstm", N_PERMS_DL, {"epochs": 10, "batch_size": 64, "hidden_units": 32, "warm_start": False}),
    ]
    t2_rows = []
    for label, tgt, src, ctrls in hyps:
        for est, npms, kw in specs:
            if est == "linear_var":
                pv = lin_granger_p(ts_df[tgt].values, ts_df[src].values, lag=2)
                t2_rows.append({"Hypothesis": label, "Estimator": "Linear VAR (Pairwise)", "p_value": pv, "is_causal": pv < 0.05, "S_obs": np.nan, "partial_r2": np.nan, "TE_bits": np.nan})
            else:
                r = cond_ts.run_test(y=ts_df[tgt], x=ts_df[src], z=ts_df[ctrls], lag=2, model_type=est, conditional_null="residual", n_permutations=npms, **kw)
                t2_rows.append({"Hypothesis": label, "Estimator": est, "p_value": r["p_value"], "is_causal": r["is_causal"], "S_obs": r["observed_statistic"], "partial_r2": r["partial_r2"], "TE_bits": r["transfer_entropy_bits"]})
    save_tbl(pd.DataFrame(t2_rows), "table2_linear_vs_nonlinear")

    # --- STEP 4: TABLES 3A & 3B + FIGURE 2 ---
    print(f"[4/7] Tables 3A & 3B: Conditional Causal Networks (B={N_PERMS_NET_VOL} for Volatility) ({time.time()-t_start:.1f}s)...")
    eng_ts = CausalityTest(random_state=SEED)
    ret_net = eng_ts.causality_network(
        ts_df, conditional=True, lag=2, model_type="xgboost", conditional_null="residual",
        n_permutations=N_PERMS, fdr=True, n_estimators=45, max_depth=3, n_jobs_perm=-1,
    ).sort_values(["p_value_fdr", "p_value"]).reset_index(drop=True)
    save_tbl(ret_net, "table3a_return_network_fdr")

    vol_net = eng_ts.causality_network(
        vol_df, conditional=True, lag=2, model_type="xgboost", conditional_null="residual",
        n_permutations=N_PERMS_NET_VOL, fdr=True, n_estimators=45, max_depth=3, n_jobs_perm=-1,
    ).sort_values(["p_value_fdr", "p_value"]).reset_index(drop=True)
    save_tbl(vol_net, "table3b_volatility_network_fdr")
    plot_vol_network_high_contrast(vol_net, OUT_DIR / "figure2_volatility_network.png")

    # --- STEP 5: TABLE 4 & FIGURE 3 (G-SIB BANKING PANEL) ---
    print(f"[5/7] Table 4: G-SIB 10-Bank Panel ({time.time()-t_start:.1f}s)...")
    p_eng = PanelCausalityTest(random_state=SEED)
    panel_specs = [
        ("VIX_level -> Bank_Vol | Mkt, Rates", "vix_level", ["sp500_vol", "tnx_abs"]),
        ("BTC_vol -> Bank_Vol | Mkt, VIX, Rates", "btc_vol", ["sp500_vol", "vix_level", "tnx_abs"]),
        ("BRENT_vol -> Bank_Vol | Mkt, VIX, Rates", "brent_vol", ["sp500_vol", "vix_level", "tnx_abs"]),
    ]
    p_models = [
        ("random_forest", N_PERMS, {"n_estimators": 40, "max_depth": 8, "n_jobs_perm": -1}),
        ("xgboost", N_PERMS, {"n_estimators": 45, "max_depth": 3, "n_jobs_perm": -1}),
        ("hist_gradient_boosting", N_PERMS, {"max_iter": 40, "max_depth": 4, "n_jobs_perm": -1}),
        ("res_mlp", N_PERMS_DL, {"epochs": 10, "batch_size": 256, "hidden_units": 32, "warm_start": False}),
        ("cnn_lstm", N_PERMS_DL, {"epochs": 10, "batch_size": 256, "hidden_units": 32, "warm_start": False}),
    ]
    t4_rows = []
    for hname, xcol, zcols in panel_specs:
        for mtype, npms, kw in p_models:
            r = p_eng.run_test(
                y=bp["bank_vol"], x=bp[xcol], z=bp[zcols], entity_id=bp["bank"], time=bp["date"],
                lag=2, model_type=mtype, entity_effects="demean", weighting="entity_equal",
                conditional_null="residual", n_permutations=npms, **kw,
            )
            t4_rows.append({
                "Hypothesis": hname, "Estimator": mtype, "p_value": r["p_value"],
                "is_causal": r["is_causal"], "S_obs": r["observed_statistic"],
                "partial_r2": r["partial_r2"], "TE_nats": r["transfer_entropy_nats"],
                "z_score": r["z_score"], "entity_improved_ratio": r["entity_improved_ratio"],
            })
    t4_df = pd.DataFrame(t4_rows)
    save_tbl(t4_df, "table4_gsib_banking_panel")

    t4_vix = t4_df[t4_df["Hypothesis"] == "VIX_level -> Bank_Vol | Mkt, Rates"]
    plot_panel_comparison(
        t4_vix, group_col="Estimator", value_col="TE_nats",
        title="VIX -> G-SIB Bank Volatility Transmission Across Estimators",
        save_path=str(OUT_DIR / "figure3_banking_panel_comparison.png"), show=False,
    )

    # --- STEP 6: TABLES 5 & 6 + FIGURE 6 (ROBUSTNESS & REGIMES) ---
    print(f"[6/7] Tables 5 & 6: Robustness Battery & Regime Stability ({time.time()-t_start:.1f}s)...")
    xgb_kw = {"n_estimators": 45, "max_depth": 3, "n_jobs_perm": -1}
    rob_configs = [
        ("Baseline (residual, lag=2, demean, entity_equal)", "xgboost", dict(y="bank_vol", lag=2, null="residual", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Cond. Null: k-NN (k=7)", "xgboost", dict(y="bank_vol", lag=2, null="knn", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Cond. Null: Unconditional", "xgboost", dict(y="bank_vol", lag=2, null="unconditional", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Lag Order: lag=1", "xgboost", dict(y="bank_vol", lag=1, null="residual", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Lag Order: lag='auto'", "xgboost", dict(y="bank_vol", lag="auto", null="residual", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Bootstrap: Stationary", "xgboost", dict(y="bank_vol", lag=2, null="residual", boot="stationary", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("Fixed Effects: dummies", "xgboost", dict(y="bank_vol", lag=2, null="residual", boot="circular", eff="dummies", w="entity_equal", kw=xgb_kw)),
        ("Weighting: pooled", "xgboost", dict(y="bank_vol", lag=2, null="residual", boot="circular", eff="demean", w="pooled", kw=xgb_kw)),
        ("Alt. Proxy: |Return|", "xgboost", dict(y="bank_abs_ret", lag=2, null="residual", boot="circular", eff="demean", w="entity_equal", kw=xgb_kw)),
        ("DL Sensitivity: res_mlp (warm_start=False)", "res_mlp", dict(y="bank_vol", lag=2, null="residual", boot="circular", eff="demean", w="entity_equal", kw={"epochs": 10, "batch_size": 256, "hidden_units": 32, "warm_start": False})),
        ("DL Sensitivity: res_mlp (warm_start=True)", "res_mlp", dict(y="bank_vol", lag=2, null="residual", boot="circular", eff="demean", w="entity_equal", kw={"epochs": 10, "batch_size": 256, "hidden_units": 32, "warm_start": True})),
    ]
    t5_rows = []
    for sname, mtype, cfg in rob_configs:
        npms = N_PERMS_DL if mtype == "res_mlp" else N_PERMS
        r = p_eng.run_test(                y=bp[cfg["y"]], x=bp["vix_level"], z=bp[["sp500_vol", "tnx_abs"]],
            entity_id=bp["bank"], time=bp["date"], lag=cfg["lag"], model_type=mtype,
            conditional_null=cfg["null"], bootstrap_type=cfg["boot"],
            entity_effects=cfg["eff"], weighting=cfg["w"], n_permutations=npms, **cfg["kw"],
        )
        t5_rows.append({
            "Specification": sname, "Estimator": mtype, "Lag": r["lag"], "p_value": r["p_value"],
            "is_causal": r["is_causal"], "S_obs": r["observed_statistic"],
            "TE_nats": r["transfer_entropy_nats"], "entity_improved_ratio": r["entity_improved_ratio"],
        })
    t5_df = pd.DataFrame(t5_rows)
    save_tbl(t5_df, "table5_robustness_sensitivity")

    regimes = [
        ("Regime 1: COVID & Liquidity (2020–2021)", "2020-01-01", "2021-12-31"),
        ("Regime 2: Rate Hikes & SVB Crisis (2022–2023)", "2022-01-01", "2023-12-31"),
        ("Regime 3: Post-Tightening & ETF Era (2024–2026)", "2024-01-01", "2026-12-01"),
    ]
    t6_rows = []
    for rname, d0, d1 in regimes:
        sub = bp[(bp["date"] >= d0) & (bp["date"] <= d1)]
        for xcol, lbl in [("vix_level", "VIX_level -> Bank_Vol"), ("btc_vol", "BTC_vol -> Bank_Vol")]:
            zcols = ["sp500_vol", "tnx_abs"] if xcol == "vix_level" else ["sp500_vol", "vix_level", "tnx_abs"]
            r = p_eng.run_test(
                y=sub["bank_vol"], x=sub[xcol], z=sub[zcols], entity_id=sub["bank"], time=sub["date"],
                lag=2, model_type="xgboost", entity_effects="demean", weighting="entity_equal",
                conditional_null="residual", n_permutations=N_PERMS, **xgb_kw,
            )
            t6_rows.append({
                "Regime": rname, "Link": lbl, "Obs": len(sub), "p_value": r["p_value"],
                "is_causal": r["is_causal"], "S_obs": r["observed_statistic"],
                "TE_nats": r["transfer_entropy_nats"], "entity_improved_ratio": r["entity_improved_ratio"],
            })
    t6_df = pd.DataFrame(t6_rows)
    save_tbl(t6_df, "table6_regime_stability")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    yp = np.arange(len(t5_df))
    axes[0].barh(yp, t5_df["TE_nats"], color=["#1b9e77" if c else "#7f7f7f" for c in t5_df["is_causal"]])
    axes[0].set_yticks(yp); axes[0].set_yticklabels(t5_df["Specification"], fontsize=7.5); axes[0].invert_yaxis()
    axes[0].set_xlabel("Transfer Entropy (nats)")
    axes[0].set_title("Panel Sensitivity Across Specifications (Green = p < 0.05)"); axes[0].grid(axis="x", alpha=0.3)

    piv_reg = t6_df.pivot(index="Regime", columns="Link", values="TE_nats")
    piv_reg.plot(kind="bar", ax=axes[1], width=0.62, color=["#d95f02", "#1b9e77"])
    axes[1].set_ylabel("Transfer Entropy (nats)")
    axes[1].set_title("Structural Regime Evolution & Crypto Decoupling")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=12, ha="right", fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / "figure6_robustness_and_regimes.png", dpi=300); plt.close(fig)

    # --- STEP 7: FIGURES 4 & 5 ---
    print(f"[7/7] Figures 4 & 5: Bidirectional & Forward Null Diagnostics ({time.time()-t_start:.1f}s)...")
    bi_vol = eng_ts.bidirectional_test(
        y=vol_df["SP500_vol"], x=vol_df["VIX_level"],
        z=vol_df[["BTC_vol", "GOLD_vol", "BRENT_vol", "TNX_abs"]],
        lag=2, model_type="xgboost", conditional_null="residual", n_permutations=N_PERMS_NET_VOL, **xgb_kw,
    )
    plot_bidirectional_comparison(
        bi_vol, title="Bidirectional Volatility Feedback: VIX_level <-> SP500_vol | Controls",
        save_path=str(OUT_DIR / "figure4_bidirectional_volatility.png"), show=False,
    )
    plot_causality_result(
        bi_vol["x_to_y"],
        title="Permutation Null Diagnostics: VIX_level -> SP500_vol | Controls",
        save_path=str(OUT_DIR / "figure5_permutation_diagnostics.png"), show=False,
    )
    print(f"All replication tables & figures complete in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
