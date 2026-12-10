"""Panel 3: predict play success (EPA > 0). Same protocol: tune on 2023 (train 2016-2022),
retrain on 2016-2023, test on 2024-2025. Play call (pass/run) is an input, as if the defense
or analyst knows the call and asks 'will it work?'."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 445
S = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "score_differential",
     "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
A = S + ["is_pass"]
C = A + ["prev_pass", "prev_run", "prev_yards", "drive_play_num", "drive_pass_rate", "drive_yards_so_far",
         "drive_success_rate", "team_pass_rate_to_date", "off_success_to_date", "def_success_allowed_to_date"]
F = C + ["shotgun", "no_huddle"]
SETS = {"Situation only": (S, False), "Situation + play call": (A, False),
        "+ team identity": (A, True), "+ context & team form": (C, False),
        "+ context + shotgun/no-huddle": (F, False)}
df = pd.read_parquet(DATA / "success_features.parquet")
Y = "success"

def pre(cols, team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols)]
    if team: t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam", "defteam"]))
    return ColumnTransformer(t)

rows, trees, preds = [], {}, {}
for phase, tr, te in [("val", df[df.season <= 2022], df[df.season == 2023]),
                      ("test", df[df.season <= 2023], df[df.season >= 2024])]:
    base = tr[Y].mean()
    rows.append(dict(phase=phase, features="—", model="Majority baseline",
                     accuracy=accuracy_score(te[Y], np.full(len(te), int(base >= .5))),
                     log_loss=log_loss(te[Y], np.full(len(te), base)), auc=0.5))
    for sname, (cols, team) in SETS.items():
        allc = cols + (["posteam", "defteam"] if team else [])
        P = pre(cols, team).fit(tr[allc]); Xtr, Xte = P.transform(tr[allc]), P.transform(te[allc])
        for kind in ["Logistic regression", "XGBoost", "Small neural net"]:
            t0 = time.time()
            if kind == "XGBoost":
                n = trees.get(sname) if phase == "test" else None
                m = xgb.XGBClassifier(n_estimators=n or 2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                                      colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                                      random_state=SEED, n_jobs=-1, early_stopping_rounds=None if n else 50)
                if n: m.fit(Xtr, tr[Y])
                else: m.fit(Xtr, tr[Y], eval_set=[(Xte, te[Y])], verbose=False); trees[sname] = m.best_iteration + 1
            elif kind == "Logistic regression":
                m = LogisticRegression(max_iter=3000).fit(Xtr, tr[Y])
            else:
                m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512, max_iter=60,
                                  early_stopping=True, n_iter_no_change=5, random_state=SEED).fit(Xtr, tr[Y])
            p = m.predict_proba(Xte)[:, 1]
            if phase == "test": preds[f"{sname}|{kind}"] = p
            if phase == "test" and kind == "XGBoost" and sname == "+ context & team form":
                # counterfactual: same plays, flip the call
                Xr, Xp = te[allc].copy(), te[allc].copy(); Xr["is_pass"], Xp["is_pass"] = 0, 1
                cf = pd.DataFrame({"down": te.down.values, "ydstogo": te.ydstogo.values, "is_pass": te.is_pass.values,
                                   "success": te[Y].values, "p_run": m.predict_proba(P.transform(Xr))[:, 1],
                                   "p_pass": m.predict_proba(P.transform(Xp))[:, 1]})
                cf.to_parquet(OUT / "success_counterfactual.parquet", index=False)
                sv = m.get_booster().predict(xgb.DMatrix(Xte[:10000]), pred_contribs=True)[:, :-1]
                pd.DataFrame(np.abs(sv).mean(0), index=cols, columns=["mean_abs_shap"]).to_csv(OUT / "success_shap.csv")
            r = dict(phase=phase, features=sname, model=kind, accuracy=accuracy_score(te[Y], (p >= .5).astype(int)),
                     log_loss=log_loss(te[Y], p), auc=roc_auc_score(te[Y], p))
            rows.append(r)
            print(f"{phase:4s} {sname:30s} {kind:20s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f} auc={r['auc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "success_comparison.csv", index=False)
print("trees", trees)
