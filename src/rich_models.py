"""Panel 2: same models with richer pre-snap features. Same protocol as compare_models.py:
tune on 2023 (train 2016-2022), then retrain on 2016-2023 and test on 2024-2025.
Also writes XGBoost SHAP values (xgboost's built-in TreeSHAP) on a 2024-2025 sample."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 445
S = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "score_differential",
     "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
C = S + ["prev_pass", "prev_run", "prev_yards", "drive_play_num", "drive_pass_rate",
         "drive_yards_so_far", "team_pass_rate_to_date"]
F = C + ["shotgun", "no_huddle"]
SETS = {"Situation (8)": S, "+ drive & team context": C, "+ context + shotgun/no-huddle": F}
df = pd.read_parquet(DATA / "features.parquet")

def fit_predict(kind, cols, tr, te, n_trees=None):
    if kind == "XGBoost":
        m = xgb.XGBClassifier(n_estimators=n_trees or 2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                              random_state=SEED, n_jobs=-1,
                              early_stopping_rounds=None if n_trees else 50)
        if n_trees: m.fit(tr[cols], tr.target)
        else: m.fit(tr[cols], tr.target, eval_set=[(te[cols], te.target)], verbose=False)
        return m, m.predict_proba(te[cols])[:, 1]
    clf = (LogisticRegression(max_iter=3000) if kind == "Logistic regression" else
           MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512, max_iter=60,
                         early_stopping=True, n_iter_no_change=5, random_state=SEED))
    m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])
    m.fit(tr[cols], tr.target); return m, m.predict_proba(te[cols])[:, 1]

rows, trees, preds = [], {}, {}
for phase, tr, te in [("val", df[df.season <= 2022], df[df.season == 2023]),
                      ("test", df[df.season <= 2023], df[df.season >= 2024])]:
    for sname, cols in SETS.items():
        for kind in ["Logistic regression", "XGBoost", "Small neural net"]:
            t0 = time.time()
            m, p = fit_predict(kind, cols, tr, te, trees.get(sname) if phase == "test" else None)
            if kind == "XGBoost" and phase == "val": trees[sname] = m.best_iteration + 1
            if phase == "test": preds[(sname, kind)] = p
            if phase == "test" and kind == "XGBoost" and sname == list(SETS)[-1]: final_xgb = m
            if phase == "test" and kind == "XGBoost" and sname == list(SETS)[1]: ctx_xgb = m
            r = dict(phase=phase, features=sname, model=kind,
                     accuracy=accuracy_score(te.target, (p >= .5).astype(int)), log_loss=log_loss(te.target, p))
            rows.append(r); print(f"{phase:4s} {sname:30s} {kind:20s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "rich_comparison.csv", index=False)
json.dump(trees, open(OUT / "rich_xgb_trees.json", "w"))
te = df[df.season >= 2024]
out = te[["game_id", "season", "down", "ydstogo", "target"]].copy()
for (s, k), p in preds.items(): out[f"{s}|{k}"] = p
out.to_parquet(OUT / "rich_test_predictions.parquet", index=False)

# SHAP values on 10,000 random test plays, for both context models.
samp = te.sample(10000, random_state=SEED)
for name, m, cols in [("context", ctx_xgb, C), ("formation", final_xgb, F)]:
    sv = m.get_booster().predict(xgb.DMatrix(samp[cols]), pred_contribs=True)[:, :-1]
    pd.DataFrame(sv, columns=cols).to_parquet(OUT / f"shap_{name}.parquet", index=False)
    samp[cols].to_parquet(OUT / f"shap_{name}_X.parquet", index=False)
print("trees", trees)
