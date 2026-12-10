import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; TXT, SUB, GRID = "#1a1a1a", "#6b6b6b", "#e5e5e5"; C1, C2 = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
r = pd.read_csv(f"{R}/fourth_comparison.csv"); r = r[r.phase == "test"]
base = r[r.model.str.startswith("Majority")].iloc[0]
vers = ["Situation only", "+ team name", "+ era", "+ era + team aggressiveness"]
models = ["Logistic regression", "XGBoost", "Small neural net"]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, metric, title, lo, hi, fmt in [(axes[0], "accuracy", "Accuracy (higher is better)", 0.5, 0.95, "{:.1%}"),
                                        (axes[1], "log_loss", "Log loss (lower is better)", 0.0, 1.05, "{:.3f}")]:
    x = np.arange(len(models)); w = 0.2
    for i, (v, c) in enumerate(zip(vers, COL)):
        vals = [r[(r.version == v) & (r.model == m)][metric].iloc[0] for m in models]
        bars = ax.bar(x + (i - 1.5) * (w + 0.01), vals, w, color=c, label=v, zorder=3)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, val + (hi-lo)*0.01, fmt.format(val), ha="center", va="bottom", fontsize=8.5, color=TXT, rotation=90 if metric=="accuracy" else 90)
    ax.axhline(base[metric], color=SUB, ls="--", lw=1.5, zorder=2, label="Always punt")
    ax.set_xticks(x, models); ax.set_ylim(lo, hi); ax.set_title(title, loc="left", fontsize=14, color=TXT)
    ax.grid(axis="y", color=GRID, zorder=0)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    if metric == "accuracy": ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
h, l = axes[0].get_legend_handles_labels()
order = [l.index(v) for v in vers] + [l.index("Always punt")]
fig.legend([h[i] for i in order], vers + [f"Always punt ({base.accuracy:.1%}, {base.log_loss:.3f})"], frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0.01, 0.93), fontsize=11)
fig.suptitle("4th-down decision (punt / field goal / go), held-out 2024–2025 (7,619 plays)", x=0.01, ha="left", fontsize=16, color=TXT)
fig.text(0.01, 0.01, "Trained on 2016–2023. Accuracy axis starts at 50%. Era = last season's league go rate on 4th & 1–3 between own 35 and opp 30.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 0.87)); fig.savefig(f"{R}/fourth_comparison_test.png", dpi=300); plt.close(fig)

# Team go-for-it over expected on go-able downs, 2024-2025, using the '+ era' XGBoost (no team info)
t = pd.read_parquet(f"{R}/fourth_test_predictions.parquet"); g = t[t.goable == 1].copy()
g["exp"] = g["p_go|+ era"]
tm = g.groupby("posteam").agg(n=("went", "size"), actual=("went", "mean"), expected=("exp", "mean"))
league_over = g.went.mean() - g.exp.mean()   # model under-predicts the newest seasons' aggressiveness
tm["over"] = tm.actual - tm.expected - league_over; tm = tm.sort_values("over")
by = g.groupby(["posteam", "season"]).apply(lambda d: d.went.mean() - d.exp.mean(), include_groups=False).unstack()
corr = by[2024].corr(by[2025])
fig, ax = plt.subplots(figsize=(9, 10))
ax.barh(tm.index, tm.over * 100, color=[C2 if v > 0 else C1 for v in tm.over], height=0.7, zorder=3)
for i, (v, n) in enumerate(zip(tm.over, tm.n)):
    ax.text(v * 100 + (0.6 if v > 0 else -0.6), i, f"{round(v*100):+d} (n={n})".replace("+0 ", "0 "), va="center", ha="left" if v > 0 else "right", fontsize=9, color=TXT)
ax.axvline(0, color=TXT, lw=1)
ax.set_xlim(tm.over.min()*100 - 12, tm.over.max()*100 + 12)
ax.grid(axis="x", color=GRID, zorder=0)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.set_xlabel("Go-for-it rate vs. expected, relative to league (percentage points)", color=TXT)
ax.set_title("Who goes for it more than the situation says? 2024–2025", loc="left", fontsize=14, color=TXT)
ax.tick_params(axis="y", labelsize=10)
fig.text(0.01, 0.01, f"4th & 1–3 between own 35 and opp 30. Expected from XGBoost with situation + era (no team info);\nthe league as a whole went for it {league_over*100:.0f} pts more than expected, so 0 = league-average aggressiveness.\nTeam's 2024 vs 2025 over-expected correlation: r = {corr:.2f}. Orange = more aggressive, blue = more conservative.", fontsize=9.5, color=SUB)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{R}/fourth_team_aggressiveness.png", dpi=300)
tm.round(3).to_csv(f"{R}/fourth_team_over_expected.csv")
print("league over", round(league_over,3), "corr 2024 vs 2025:", round(corr, 3)); print(tm.round(3).tail(5)); print(tm.round(3).head(5))
