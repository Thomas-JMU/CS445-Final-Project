import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
R = sys.argv[1]
res = pd.read_csv(f"{R}/model_comparison.csv"); t = res[res.phase == "test"]
base = t[t.model == "Majority baseline"].iloc[0]
models = ["Logistic regression", "XGBoost", "Small neural net"]
C1, C2, TXT, SUB = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, metric, label, lo, hi, fmt in [
        (axes[0], "accuracy", "Accuracy (higher is better)", 0.5, 0.72, "{:.1%}"),
        (axes[1], "log_loss", "Log loss (lower is better)", 0.50, 0.70, "{:.3f}")]:
    x = np.arange(len(models)); w = 0.36
    for i, (team, col, name) in enumerate([(False, C1, "Situation only"), (True, C2, "Situation + team")]):
        v = [t[(t.model == m) & (t.team == team)][metric].iloc[0] for m in models]
        bars = ax.bar(x + (i - .5) * (w + 0.02), v, w, color=col, label=name, zorder=3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + (hi - lo) * 0.01, fmt.format(val),
                    ha="center", va="bottom", fontsize=11, color=TXT)
    ax.axhline(base[metric], color=SUB, ls="--", lw=1.5, zorder=2,
               label=f"Majority baseline ({fmt.format(base[metric])})")
    ax.set_xticks(x, models); ax.set_ylim(lo, hi); ax.set_title(label, loc="left", fontsize=14, color=TXT)
    ax.grid(axis="y", color="#e5e5e5", zorder=0)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    if metric == "accuracy": ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
h, l = axes[0].get_legend_handles_labels()
fig.legend([h[1], h[2], h[0]], ["Situation only", "Situation + team", "Majority baseline (57.1% acc, 0.684 log loss)"], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.93))
fig.suptitle("Run/pass prediction on held-out 2024–2025 seasons (66,411 plays)", x=0.01, ha="left", fontsize=16, color=TXT)
fig.text(0.01, 0.01, "Trained on 2016–2023. Y-axes do not start at zero.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 0.88))
fig.savefig(f"{R}/model_comparison_test.png", dpi=300)

# Paired game-level bootstrap: is the team effect real?
p = pd.read_parquet(f"{R}/test_predictions.parquet")
games = p.game_id.unique(); rng = np.random.default_rng(445)
idx = {g: np.where(p.game_id.values == g)[0] for g in games}
out = []
for m in models:
    a, b = p[f"{m}|False"].values, p[f"{m}|True"].values; y = p.target.values
    def ll(pr, ix): pr = np.clip(pr[ix], 1e-15, 1-1e-15); return -np.mean(y[ix]*np.log(pr)+(1-y[ix])*np.log(1-pr))
    d = []
    for _ in range(500):
        ix = np.concatenate([idx[g] for g in rng.choice(games, len(games))])
        d.append(ll(b, ix) - ll(a, ix))
    lo, hi = np.percentile(d, [2.5, 97.5])
    out.append(dict(model=m, team_minus_situation_logloss=ll(b, np.arange(len(y))) - ll(a, np.arange(len(y))), ci_low=lo, ci_high=hi))
bs = pd.DataFrame(out); bs.to_csv(f"{R}/team_effect_bootstrap.csv", index=False); print(bs.to_string(index=False))
