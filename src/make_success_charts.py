import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; TXT, SUB, GRID = "#1a1a1a", "#6b6b6b", "#e5e5e5"; C1, C2 = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
r = pd.read_csv(f"{R}/success_comparison.csv"); r = r[r.phase == "test"]
base = r[r.model == "Majority baseline"].iloc[0]
sets = ["Situation only", "Situation + play call", "+ team identity", "+ context & team form", "+ context + shotgun/no-huddle"]
x = r[r.model == "XGBoost"].set_index("features").loc[sets]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
for ax, metric, title, lo, hi, fmt in [(axes[0], "accuracy", "Accuracy (higher is better)", 0.50, 0.61, "{:.1%}"),
                                        (axes[1], "log_loss", "Log loss (lower is better)", 0.64, 0.695, "{:.3f}")]:
    y = np.arange(len(sets))[::-1]
    ax.barh(y, x[metric] - lo, left=lo, color=C1, height=0.6, zorder=3)
    for yi, v in zip(y, x[metric]): ax.text(v + (hi-lo)*0.01, yi, fmt.format(v), va="center", fontsize=11, color=TXT)
    ax.axvline(base[metric], color=SUB, ls="--", lw=1.5, zorder=2)
    ax.text(base[metric], len(sets) - 0.45, f" Majority baseline {fmt.format(base[metric])}", fontsize=10, color=SUB, va="bottom")
    ax.set_xlim(lo, hi); ax.set_title(title, loc="left", fontsize=14, color=TXT, pad=18)
    ax.grid(axis="x", color=GRID, zorder=0)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    if metric == "accuracy": ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_yticks(np.arange(len(sets))[::-1], sets)
fig.suptitle("Predicting play success (EPA > 0) with XGBoost, held-out 2024–2025 (66,410 plays)", x=0.01, ha="left", fontsize=16, color=TXT)
fig.text(0.01, 0.01, "Trained on 2016–2023. X-axes do not start at zero. Each row adds to the one above, except '+ team identity', which adds to 'Situation + play call'.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(f"{R}/success_comparison_test.png", dpi=300); plt.close(fig)

cf = pd.read_parquet(f"{R}/success_counterfactual.parquet")
cf["dist"] = pd.cut(cf.ydstogo, [0, 3, 7, 100], labels=["short (1–3)", "medium (4–7)", "long (8+)"])
cells = [(1, "long (8+)", "1st & 10+"), (2, "short (1–3)", "2nd & short"), (2, "medium (4–7)", "2nd & medium"),
         (2, "long (8+)", "2nd & long"), (3, "short (1–3)", "3rd & short"), (3, "medium (4–7)", "3rd & medium"), (3, "long (8+)", "3rd & long")]
pr = [cf[(cf.down == d) & (cf.dist == b)].p_run.mean() for d, b, _ in cells]
pp = [cf[(cf.down == d) & (cf.dist == b)].p_pass.mean() for d, b, _ in cells]
fig, ax = plt.subplots(figsize=(13, 5.4)); xx = np.arange(len(cells)); w = 0.38
for off, vals, col, lab in [(-0.5, pr, C1, "If run"), (0.5, pp, C2, "If pass")]:
    bars = ax.bar(xx + off * (w + 0.02), vals, w, color=col, label=lab, zorder=3)
    for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width()/2, v + 0.006, f"{v:.0%}", ha="center", va="bottom", fontsize=11, color=TXT)
ax.set_xticks(xx, [c[2] for c in cells]); ax.set_ylim(0, 0.7)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="y", color=GRID, zorder=0)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc="upper right", ncol=2)
ax.set_title("Model-estimated success rate if the same plays were run vs. passed (2024–2025)", loc="left", fontsize=15, color=TXT)
fig.text(0.01, 0.01, "XGBoost with context & team form; each test play scored twice with the call flipped. Estimates, not causal effects: teams choose calls for reasons the model can't see.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{R}/success_run_vs_pass.png", dpi=300)
