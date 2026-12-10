"""4th-down decision models: punt / field goal / go. Same protocol: tune on 2023 (train 2016-2022),
retrain on 2016-2023, test on 2024-2025. Versions: situation only, + team one-hot,
+ era (last season's league go rate on go-able downs), + era + team aggressiveness to date."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss, f1_score
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 445
df = pd.read_parquet(DATA / "fourth.parquet")
lg = df[df.goable == 1].groupby("season").went.mean()
df["era_go_rate"] = df.season.map(lambda s: lg.get(s - 1, lg.iloc[0]))   # last season's league rate (known)
S = ["ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "half_seconds_remaining",
     "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
VERS = {"Situation only": (S, False), "+ team name": (S, True), "+ era": (S + ["era_go_rate"], False),
        "+ era + team aggressiveness": (S + ["era_go_rate", "aggr_to_date", "prev_rate"], False)}
def pre(cols, team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols)]
    if team: t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam"]))
    return ColumnTransformer(t)
rows, trees, keep = [], {}, {}
for phase, tr, te in [("val", df[df.season <= 2022], df[df.season == 2023]),
                      ("test", df[df.season <= 2023], df[df.season >= 2024])]:
    prior = np.bincount(tr.y, minlength=3) / len(tr)
    rows.append(dict(phase=phase, version="—", model="Majority baseline (always punt)",
                     accuracy=accuracy_score(te.y, np.zeros(len(te))), log_loss=log_loss(te.y, np.tile(prior, (len(te), 1)), labels=[0, 1, 2]),
                     macro_f1=f1_score(te.y, np.zeros(len(te)), average="macro"), go_recall=0.0))
    for v, (cols, team) in VERS.items():
        allc = cols + (["posteam"] if team else [])
        P = pre(cols, team).fit(tr[allc]); Xtr, Xte = P.transform(tr[allc]), P.transform(te[allc])
        for kind in ["Logistic regression", "XGBoost", "Small neural net"]:
            t0 = time.time()
            if kind == "XGBoost":
                n = trees.get(v) if phase == "test" else None
                m = xgb.XGBClassifier(n_estimators=n or 2000, learning_rate=0.05, max_depth=4, subsample=0.8,
                                      colsample_bytree=0.8, min_child_weight=5, objective="multi:softprob",
                                      eval_metric="mlogloss", random_state=SEED, n_jobs=-1, early_stopping_rounds=None if n else 50)
                if n: m.fit(Xtr, tr.y)
                else: m.fit(Xtr, tr.y, eval_set=[(Xte, te.y)], verbose=False); trees[v] = m.best_iteration + 1
            elif kind == "Logistic regression":
                m = LogisticRegression(max_iter=5000).fit(Xtr, tr.y)
            else:
                m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, max_iter=200,
                                  early_stopping=True, n_iter_no_change=10, random_state=SEED).fit(Xtr, tr.y)
            p = m.predict_proba(Xte); pred = p.argmax(1)
            if phase == "test": keep[f"{v}|{kind}"] = p
            r = dict(phase=phase, version=v, model=kind, accuracy=accuracy_score(te.y, pred),
                     log_loss=log_loss(te.y, p, labels=[0, 1, 2]), macro_f1=f1_score(te.y, pred, average="macro"),
                     go_recall=((pred == 2) & (te.y.values == 2)).sum() / (te.y.values == 2).sum())
            rows.append(r)
            print(f"{phase:4s} {v:28s} {kind:20s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f} f1={r['macro_f1']:.3f} go_rec={r['go_recall']:.3f} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "fourth_comparison.csv", index=False)
te = df[df.season >= 2024][["season", "posteam", "goable", "went", "y", "ydstogo", "yardline_100"]].copy()
for k, p in keep.items():
    if k.split("|")[1] == "XGBoost": te[f"p_go|{k.split('|')[0]}"] = p[:, 2]
te.to_parquet(OUT / "fourth_test_predictions.parquet", index=False)
print("trees", trees)
