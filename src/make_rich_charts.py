import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]
TXT, SUB, GRID = "#1a1a1a", "#6b6b6b", "#e5e5e5"
COL = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
r = pd.read_csv(f"{R}/rich_comparison.csv"); r = r[r.phase == "test"]
gru = pd.read_csv(f"{R}/gru_result.csv").iloc[0]
sets = ["Situation (8)", "+ drive & team context", "+ context + shotgun/no-huddle"]
models = ["Logistic regression", "XGBoost", "Small neural net"]

# Chart 1: accuracy and log loss by feature set (two panels, one axis each)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, metric, title, lo, hi, fmt in [(axes[0], "accuracy", "Accuracy (higher is better)", 0.60, 0.75, "{:.1%}"),
                                        (axes[1], "log_loss", "Log loss (lower is better)", 0.50, 0.64, "{:.3f}")]:
    x = np.arange(len(models)); w = 0.26
    for i, (s, c) in enumerate(zip(sets, COL)):
        v = [r[(r.features == s) & (r.model == m)][metric].iloc[0] for m in models]
        bars = ax.bar(x + (i - 1) * (w + 0.015), v, w, color=c, label=s, zorder=3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width()/2, val + (hi-lo)*0.01, fmt.format(val), ha="center", va="bottom", fontsize=10, color=TXT)
    ax.set_xticks(x, models); ax.set_ylim(lo, hi); ax.set_title(title, loc="left", fontsize=14, color=TXT)
    ax.grid(axis="y", color=GRID, zorder=0)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    if metric == "accuracy": ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, ["Situation only (8 features)", "+ drive & team context", "+ context + shotgun/no-huddle (formation)"],
           frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.93))
fig.suptitle("Adding pre-snap context, held-out 2024–2025 seasons (66,411 plays)", x=0.01, ha="left", fontsize=16, color=TXT)
fig.text(0.01, 0.01, f"GRU over drive's previous plays (not shown as bars): {gru.accuracy:.1%} accuracy, {gru.log_loss:.3f} log loss.  "
         "Trained on 2016–2023. Y-axes do not start at zero.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 0.88)); fig.savefig(f"{R}/rich_comparison_test.png", dpi=300); plt.close(fig)

# Chart 2: SHAP mean |value| per feature for the full-context XGBoost
NAMES = {"down": "Down", "ydstogo": "Yards to go", "yardline_100": "Yards to end zone", "qtr": "Quarter",
         "game_seconds_remaining": "Game time left", "score_differential": "Score differential",
         "posteam_timeouts_remaining": "Offense timeouts", "defteam_timeouts_remaining": "Defense timeouts",
         "prev_pass": "Previous play was pass", "prev_run": "Previous play was run", "prev_yards": "Previous play yards",
         "drive_play_num": "Play # in drive", "drive_pass_rate": "Drive pass rate so far",
         "drive_yards_so_far": "Drive yards so far", "team_pass_rate_to_date": "Team pass rate (season to date)",
         "shotgun": "Shotgun", "no_huddle": "No huddle"}
CONTEXT = {"prev_pass", "prev_run", "prev_yards", "drive_play_num", "drive_pass_rate", "drive_yards_so_far", "team_pass_rate_to_date"}
FORM = {"shotgun", "no_huddle"}
sv = pd.read_parquet(f"{R}/shap_formation.parquet")
imp = sv.abs().mean().sort_values()
fig, ax = plt.subplots(figsize=(9, 7))
cols = [COL[2] if f in FORM else COL[1] if f in CONTEXT else COL[0] for f in imp.index]
ax.barh([NAMES[f] for f in imp.index], imp.values, color=cols, height=0.7, zorder=3)
for i, v in enumerate(imp.values):
    ax.text(v + imp.max()*0.01, i, f"{v:.2f}", va="center", fontsize=10, color=TXT)
ax.grid(axis="x", color=GRID, zorder=0)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.set_xlabel("Mean |SHAP value| (log-odds of pass)", color=TXT)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COL[0], label="Situation"), Patch(color=COL[1], label="Drive & team context"),
                   Patch(color=COL[2], label="Formation")], frameon=False, loc="lower right")
ax.set_title("What drives XGBoost's run/pass call (full-context model)", loc="left", fontsize=14, color=TXT)
fig.text(0.01, 0.01, "TreeSHAP on 10,000 random 2024–2025 plays.", fontsize=10, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{R}/shap_importance.png", dpi=300)
print(imp.sort_values(ascending=False).round(3).to_string())
ctx = pd.read_parquet(f"{R}/shap_context.parquet").abs().mean().sort_values(ascending=False)
print("context-only model:\n", ctx.round(3).to_string())
