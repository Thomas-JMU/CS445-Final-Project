"""Within-season test: for 2024 and 2025, predict weeks 13-18 run/pass from
(a) that season's weeks 1-12 only, (b) all prior seasons only, (c) prior seasons + weeks 1-12.
Same 8 situation features, with and without offense team one-hot. Split by week (no game on both sides).
XGBoost trees chosen by early stopping on 10% of training games. Paired game-level bootstrap for team effect."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 445
NUM = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "score_differential",
       "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
df = pd.read_parquet(DATA / "features.parquet")   # same play filter as train.py
def pre(team):
    t = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM)]
    if team: t.append(("team", OneHotEncoder(handle_unknown="ignore"), ["posteam"]))
    return ColumnTransformer(t)
rows, boot = [], []
rng = np.random.default_rng(SEED)
for season in [2024, 2025]:
    te = df[(df.season == season) & (df.week >= 13)]
    early = df[(df.season == season) & (df.week <= 12)]
    prior = df[df.season < season]
    sources = {"This season only (wk 1–12)": early, "Prior seasons only": prior,
               "Prior seasons + wk 1–12": pd.concat([prior, early])}
    games = te.game_id.values; ug = np.unique(games); gidx = {g: np.where(games == g)[0] for g in ug}
    for sname, tr in sources.items():
        P_store = {}
        for kind in ["Logistic regression", "XGBoost"]:
            for team in [False, True]:
                cols = NUM + (["posteam"] if team else [])
                P = pre(team).fit(tr[cols]); Xtr, Xte = P.transform(tr[cols]), P.transform(te[cols])
                if kind == "XGBoost":
                    tg = tr.game_id.unique(); hold = np.isin(tr.game_id.values, np.random.default_rng(SEED).choice(tg, len(tg)//10, replace=False))
                    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                          min_child_weight=5, eval_metric="logloss", early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
                    m.fit(Xtr[~hold], tr.target.values[~hold], eval_set=[(Xtr[hold], tr.target.values[hold])], verbose=False)
                else:
                    m = LogisticRegression(max_iter=3000).fit(Xtr, tr.target)
                p = m.predict_proba(Xte)[:, 1]; P_store[(kind, team)] = p
                r = dict(season=season, train=sname, train_plays=len(tr), test_plays=len(te), model=kind, team=team,
                         accuracy=accuracy_score(te.target, p >= .5), log_loss=log_loss(te.target, p))
                rows.append(r); print(f"{season} {sname:28s} {kind:20s} team={team!s:5s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f}", flush=True)
        y = te.target.values
        for kind in ["Logistic regression", "XGBoost"]:
            a, b = np.clip(P_store[(kind, False)], 1e-15, 1-1e-15), np.clip(P_store[(kind, True)], 1e-15, 1-1e-15)
            la, lb = -(y*np.log(a)+(1-y)*np.log(1-a)), -(y*np.log(b)+(1-y)*np.log(1-b))
            d = []
            for _ in range(1000):
                ix = np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]); d.append(lb[ix].mean() - la[ix].mean())
            lo, hi = np.percentile(d, [2.5, 97.5])
            boot.append(dict(season=season, train=sname, model=kind, team_minus_no_team=lb.mean()-la.mean(), ci_low=lo, ci_high=hi))
pd.DataFrame(rows).to_csv(OUT / "within_season.csv", index=False)
b = pd.DataFrame(boot); b.to_csv(OUT / "within_season_team_bootstrap.csv", index=False); print(b.round(4).to_string(index=False))
