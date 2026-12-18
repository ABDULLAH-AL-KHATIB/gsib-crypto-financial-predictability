#!/usr/bin/env python3
"""Regenerate journal-labelled Figures 2 and 3 from aggregated results.

Run after reproduce_paper_brent_B1999.py and postprocess_bh_by_cp.py.
No daily observation-level source data are read by this script.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Figure 2: use the saved network matrix, but label the information score precisely.
net = pd.read_csv(RES / "table3b_volatility_network_fdr.csv")
order = ["BRENT_vol", "BTC_vol", "GOLD_vol", "SP500_vol", "TNX_abs", "VIX_level"]
mat = net.pivot(index="source", columns="target", values="transfer_entropy_nats").reindex(index=order, columns=order).fillna(0.0)
qmat = net.pivot(index="source", columns="target", values="p_value_fdr").reindex(index=order, columns=order).fillna(1.0)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
im = axes[0].imshow(mat.values, cmap="YlGnBu")
axes[0].set_xticks(range(len(order))); axes[0].set_yticks(range(len(order)))
axes[0].set_xticklabels(order, rotation=30, ha="right"); axes[0].set_yticklabels(order)
axes[0].set_title("Gaussian-equivalent predictive gain (nats; stars = BH q)")
vmax = max(float(mat.values.max()), 1e-6)
for i in range(len(order)):
    for j in range(len(order)):
        val, qv = mat.values[i,j], qmat.values[i,j]
        st = "***" if qv < 0.01 else ("**" if qv < 0.05 else ("*" if qv < 0.10 else ""))
        axes[0].text(j, i, f"{val:.3f}{st}", ha="center", va="center", fontsize=8,
                     color="white" if val > 0.55*vmax else "black")
fig.colorbar(im, ax=axes[0], shrink=0.82)
angles = np.linspace(0, 2*np.pi, len(order), endpoint=False)
pos = {name:(np.cos(a),np.sin(a)) for name,a in zip(order,angles)}
ax = axes[1]
for name,(x,y) in pos.items():
    ax.scatter([x],[y],s=1400,color="#deebf7",edgecolors="#08519c",linewidths=1.8,zorder=3)
    ax.text(x,y,name,ha="center",va="center",fontsize=8.5,fontweight="bold",zorder=4)
sig = net[(net["p_value"] < 0.05) & (net["transfer_entropy_nats"] > 0)]
max_gain = max(float(sig["transfer_entropy_nats"].max()),1e-6) if len(sig) else 1.0
for _, row in sig.iterrows():
    x1,y1 = pos[row["source"]]; x2,y2 = pos[row["target"]]
    fdr = bool(row["p_value_fdr"] < 0.05)
    lw = 1.4 + 2.6 * (float(row["transfer_entropy_nats"])/max_gain)
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),connectionstyle="arc3,rad=0.14",
        arrowstyle="-|>,head_length=8,head_width=5",shrinkA=22,shrinkB=22,
        linewidth=lw,linestyle="-" if fdr else "--",
        color="#084594" if fdr else "#4292c6",alpha=0.9,zorder=2))
ax.set_xlim(-1.38,1.38); ax.set_ylim(-1.38,1.38)
ax.set_title("Directed volatility-predictability graph (solid: BH q < 0.05; dashed: raw p < 0.05)")
ax.axis("off"); fig.tight_layout()
fig.savefig(FIG/"figure2_volatility_network.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# Figure 3: plot the Gaussian-equivalent score with correct units/description.
panel = pd.read_csv(RES/"table4_gsib_banking_panel.csv")
vix = panel[panel["Hypothesis"].str.startswith("VIX_level")].copy()
order_models = ["random_forest","xgboost","hist_gradient_boosting","res_mlp","cnn_lstm"]
vix["Estimator"] = pd.Categorical(vix["Estimator"], categories=order_models, ordered=True)
vix = vix.sort_values("Estimator")
labels = ["Random forest","XGBoost","Histogram gradient\nboosting","Residual MLP","CNN–LSTM"]
fig, axes = plt.subplots(1,2,figsize=(13.0,5.3))
nominal = vix["p_value"].to_numpy() < 0.05
vals = vix["TE_nats"].to_numpy()
axes[0].bar(np.arange(5), vals, color=["#1b9e77" if s else "#7f7f7f" for s in nominal])
axes[0].set_xticks(np.arange(5)); axes[0].set_xticklabels(labels,rotation=18,ha="right")
axes[0].set_ylabel("Gaussian-equivalent predictive gain (nats)")
axes[0].set_title("Predictive gain (green: nominal p < 0.05)"); axes[0].grid(axis="y",alpha=.25)
ratios = vix["entity_improved_ratio"].to_numpy()*100
axes[1].bar(np.arange(5), ratios, color="#3b6fb6")
axes[1].axhline(50,color="black",linestyle="--",linewidth=1.2)
axes[1].set_xticks(np.arange(5)); axes[1].set_xticklabels(labels,rotation=18,ha="right")
axes[1].set_ylim(0,105); axes[1].set_ylabel("Banks with improved test MSE (%)")
axes[1].set_title("Cross-sectional consistency (descriptive)"); axes[1].grid(axis="y",alpha=.25)
fig.suptitle("VIX-to-G-SIB bank range-volatility estimates",y=1.02)
fig.tight_layout(); fig.savefig(FIG/"figure3_banking_panel_comparison.png",dpi=300,bbox_inches="tight"); plt.close(fig)
print("Updated Figures 2 and 3 saved in figures/.")
