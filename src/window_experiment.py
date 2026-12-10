"""Does recent data beat more data? Same 8 features, same 2024-2025 test set.
Training windows: 2016-2023 (all), 2022-2023 (recent), 2016-2023 recency-weighted.
XGBoost trees chosen by early stopping on 10% of training games."""
import sys, time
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
NUM = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
       "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
SEED, DECAY = 445, 0.7

def load(s):
    df = pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", low_memory=False,
                     usecols=NUM + ["season", "season_type", "play_type", "posteam", "game_id"])
    df = df[(df.season_type == "REG") & df.play_type.isin(["run", "pass"]) & df.posteam.notna()].copy()
    df["target"] = (df.play_type == "pass").astype(int); return df
D = pd.concat([load(s) for s in range(2016, 2026)], ignore_index=True)
D["posteam"] = D.posteam.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
test = D[D.season >= 2024]

def pre(team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM)]
    if team: t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam"]))
    return ColumnTransformer(t)
cols = lambda team: NUM + (["posteam"] if team else [])

rows = []
windows = {"All 2016–2023": (2016, False), "Recent 2022–2023": (2022, False),
           "2016–2023 recency-weighted": (2016, True)}
for wname, (start, weighted) in windows.items():
    tr = D[(D.season >= start) & (D.season <= 2023)]
    w = (DECAY ** (2023 - tr.season)).values if weighted else np.ones(len(tr))
    for kind in ["Logistic regression", "XGBoost", "Small neural net"]:
        if kind == "Small neural net" and weighted:
            continue  # sklearn MLP has no sample weights
        for team in [False, True]:
            t0 = time.time(); P = pre(team).fit(tr[cols(team)])
            Xtr, Xte = P.transform(tr[cols(team)]), P.transform(test[cols(team)])
            if kind == "Logistic regression":
                clf = LogisticRegression(max_iter=2000).fit(Xtr, tr.target, sample_weight=w)
            elif kind == "XGBoost":
                rng = np.random.default_rng(SEED); games = tr.game_id.unique()
                hold = np.isin(tr.game_id.values, rng.choice(games, len(games) // 10, replace=False))
                clf = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                                    colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                                    early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
                clf.fit(Xtr[~hold], tr.target.values[~hold], sample_weight=w[~hold],
                        eval_set=[(Xtr[hold], tr.target.values[hold])], sample_weight_eval_set=[w[hold]], verbose=False)
            else:
                clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512, max_iter=60,
                                    early_stopping=True, n_iter_no_change=5, random_state=SEED).fit(Xtr, tr.target)
            p = clf.predict_proba(Xte)[:, 1]
            r = dict(window=wname, train_plays=len(tr), model=kind, team=team,
                     accuracy=accuracy_score(test.target, (p >= .5).astype(int)), log_loss=log_loss(test.target, p))
            rows.append(r); print(f"{wname:28s} {kind:20s} team={team!s:5s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "window_comparison.csv", index=False)
