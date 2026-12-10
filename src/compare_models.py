"""Compare baseline, logistic regression, XGBoost and a small MLP for run/pass
prediction, with and without offensive team. Same 8 situation features as train.py.
Train 2016-2022, tune/validate on 2023, final test: refit on 2016-2023, test 2024-2025."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
NUM = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
       "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
SEED = 445

def load(s):
    df = pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", low_memory=False,
                     usecols=NUM + ["season", "season_type", "play_type", "posteam", "game_id"])
    df = df[(df.season_type == "REG") & df.play_type.isin(["run", "pass"]) & df.posteam.notna()].copy()
    df["target"] = (df.play_type == "pass").astype(int)
    return df

all_df = pd.concat([load(s) for s in range(2016, 2026)], ignore_index=True)
# Team relocations: keep names consistent.
all_df["posteam"] = all_df.posteam.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})

def pre(team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM)]
    if team:
        t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam"]))
    return ColumnTransformer(t)

def make(kind, team, n_trees=None):
    if kind == "Logistic regression":
        clf = LogisticRegression(max_iter=2000)
    elif kind == "XGBoost":
        clf = XGBClassifier(n_estimators=n_trees or 2000, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                            eval_metric="logloss", random_state=SEED, n_jobs=-1)
    else:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512,
                            learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                            validation_fraction=0.1, n_iter_no_change=5, random_state=SEED)
    return Pipeline([("pre", pre(team)), ("clf", clf)])

def cols(team): return NUM + (["posteam"] if team else [])

def score(y, p):
    return accuracy_score(y, (p >= .5).astype(int)), log_loss(y, p, labels=[0, 1])

def run(train, test, phase, xgb_trees=None):
    rows, preds = [], {}
    pr = train.target.mean()
    acc, ll = score(test.target, np.full(len(test), pr))
    acc = accuracy_score(test.target, np.full(len(test), int(pr >= .5)))
    rows.append(dict(phase=phase, model="Majority baseline", team=False, accuracy=acc, log_loss=ll))
    best_trees = {}
    for kind in ["Logistic regression", "XGBoost", "Small neural net"]:
        for team in [False, True]:
            t0 = time.time()
            m = make(kind, team, (xgb_trees or {}).get(team))
            if kind == "XGBoost" and xgb_trees is None:
                # tune number of trees with early stopping on the validation season
                P = pre(team).fit(train[cols(team)])
                clf = m.named_steps["clf"]; clf.set_params(early_stopping_rounds=50)
                clf.fit(P.transform(train[cols(team)]), train.target,
                        eval_set=[(P.transform(test[cols(team)]), test.target)], verbose=False)
                best_trees[team] = clf.best_iteration + 1
                p = clf.predict_proba(P.transform(test[cols(team)]))[:, 1]
            else:
                m.fit(train[cols(team)], train.target)
                p = m.predict_proba(test[cols(team)])[:, 1]
            acc, ll = score(test.target, p)
            preds[(kind, team)] = p
            rows.append(dict(phase=phase, model=kind, team=team, accuracy=acc, log_loss=ll))
            print(f"{phase:5s} {kind:20s} team={team!s:5s} acc={acc:.4f} ll={ll:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return rows, preds, best_trees

tr, va = all_df[all_df.season <= 2022], all_df[all_df.season == 2023]
r1, _, trees = run(tr, va, "val")
print("XGB trees:", trees)
tr2, te = all_df[all_df.season <= 2023], all_df[all_df.season >= 2024]
r2, preds, _ = run(tr2, te, "test", xgb_trees=trees)

res = pd.DataFrame(r1 + r2)
res.to_csv(OUT / "model_comparison.csv", index=False)
# Save test predictions for charts and bootstrap.
pdf = te[["game_id", "season", "down", "ydstogo", "target", "posteam"]].copy()
for (k, t), p in preds.items():
    pdf[f"{k}|{t}"] = p
pdf.to_parquet(OUT / "test_predictions.parquet", index=False)
print(f"train plays val-phase {len(tr):,}, val {len(va):,}, train test-phase {len(tr2):,}, test {len(te):,}")
json.dump({"xgb_trees": {str(k): v for k, v in trees.items()}, "n_train": len(tr), "n_val": len(va),
           "n_train_final": len(tr2), "n_test": len(te)}, open(OUT / "run_info.json", "w"))
print(res.to_string(index=False))
