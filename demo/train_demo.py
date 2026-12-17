"""Train the models used by the interactive poster demo and export them for the browser.

Models are trained on 2016-2023 only, with the tree counts picked by early stopping on 2023
(same protocol as the poster), so the 2024-2025 sample plays shown in the demo are true
out-of-sample predictions.

  1. Run vs. pass, situation only (8 features)               XGBoost depth 6
  2. Run vs. pass, situation + shotgun/no-huddle (10)         XGBoost depth 6
  3. 4th-down decision: punt / field goal / go (8 + era)      XGBoost depth 4

Usage: python demo/train_demo.py <data_dir> demo/model.js
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 445
S = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
     "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
COLS = S + ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type",
            "shotgun", "no_huddle", "half_seconds_remaining", "desc"]
df = pd.concat([pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", usecols=COLS, low_memory=False)
                for s in range(2016, 2026)], ignore_index=True)
df = df[(df.season_type == "REG") & df.posteam.notna()].copy()
for c in ["posteam", "defteam"]: df[c] = df[c].replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})

def fit(tr, va, te, cols, y, **kw):
    """Tune tree count on va (trained on tr), then refit on tr+va and score on te."""
    p = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
             random_state=SEED, n_jobs=-1, **kw)
    m = xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=50, **p)
    m.fit(tr[cols], tr[y], eval_set=[(va[cols], va[y])], verbose=False)
    n = m.best_iteration + 1
    full = pd.concat([tr, va])
    m = xgb.XGBClassifier(n_estimators=n, **p).fit(full[cols], full[y])
    pr = m.predict_proba(te[cols])
    acc, ll = accuracy_score(te[y], pr.argmax(1)), log_loss(te[y], pr)
    print(f"{y} {len(cols)} feats: {n} trees, test acc={acc:.4f} ll={ll:.4f}", flush=True)
    return m, dict(trees=n, test_accuracy=round(acc, 4), test_log_loss=round(ll, 4), n_test=len(te))

def export(m, cols, sample):
    """Compact tree arrays + a per-class offset so that JS margin == booster margin."""
    raw = json.loads(m.get_booster().save_raw("json"))["learner"]["gradient_booster"]["model"]
    info = raw["tree_info"]; trees = []
    for t in raw["trees"]:
        trees.append(dict(f=t["split_indices"], t=[float(np.float32(v)) for v in t["split_conditions"]],
                          l=t["left_children"], r=t["right_children"], d=t["default_left"]))
    k = max(info) + 1
    def margin(x):
        out = np.zeros(k)
        for t, c in zip(trees, info):
            i = 0
            while t["l"][i] != -1:
                v = x[t["f"][i]]
                i = (t["l"][i] if t["d"][i] else t["r"][i]) if np.isnan(v) else (t["l"][i] if v < t["t"][i] else t["r"][i])
            out[c] += t["t"][i]
        return out
    X = sample[cols].to_numpy(np.float32).astype(float)[:50]
    ref = m.get_booster().predict(xgb.DMatrix(sample[cols][:50]), output_margin=True).reshape(len(X), -1)
    base = (ref - np.array([margin(x) for x in X])).mean(0)
    for t in trees: t["t"] = [round(v, 6) for v in t["t"]]
    return dict(features=cols, n_class=k, tree_class=info, base=base.round(6).tolist(), trees=trees)

# ---- run vs. pass ----
rp = df[df.play_type.isin(["run", "pass"])].copy()
rp["pass"] = (rp.play_type == "pass").astype(int)
tr, va, te = rp[rp.season <= 2022], rp[rp.season == 2023], rp[rp.season >= 2024]
F = S + ["shotgun", "no_huddle"]
m1, i1 = fit(tr, va, te, S, "pass", max_depth=6)
m2, i2 = fit(tr, va, te, F, "pass", max_depth=6)
base_rate = float(te["pass"].mean())

# ---- 4th down ----
fd = df[(df.down == 4) & df.play_type.isin(["run", "pass", "punt", "field_goal"])].copy()
fd["decision"] = fd.play_type.map({"run": 2, "pass": 2, "punt": 0, "field_goal": 1})
fd["goable"] = ((fd.ydstogo <= 3) & fd.yardline_100.between(31, 65))
lg = fd[fd.goable].groupby("season").apply(lambda g: (g.decision == 2).mean())
fd["era_go_rate"] = fd.season.map(lambda s: lg.get(s - 1, lg.iloc[0]))
G = ["ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "half_seconds_remaining",
     "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "era_go_rate"]
tr, va, te4 = fd[fd.season <= 2022], fd[fd.season == 2023], fd[fd.season >= 2024]
m3, i3 = fit(tr, va, te4, G, "decision", max_depth=4, objective="multi:softprob")

# ---- sample of real 2024-2025 plays for "guess the call" ----
rng = np.random.default_rng(SEED)
smp = te.dropna(subset=["desc", "down"]).sample(400, random_state=SEED)
smp4 = te4.dropna(subset=["desc"]).sample(150, random_state=SEED)
def rows(d, extra):
    keep = ["season", "week", "posteam", "defteam", "desc"] + extra
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in d[keep].to_dict("records")]
plays = rows(smp, F + ["pass"])
plays4 = rows(smp4, G + ["decision"])

model = dict(
    runpass=export(m1, S, te), runpass_formation=export(m2, F, te), fourth=export(m3, G, te4),
    info=dict(runpass=i1, runpass_formation=i2, fourth=i3, test_pass_rate=round(base_rate, 4),
              era_by_season={int(k): round(float(v), 4) for k, v in lg.items()},
              fourth_test_punt_rate=round(float((te4.decision == 0).mean()), 4)),
    plays=plays, plays4=plays4)
OUT.write_text("window.MODEL = " + json.dumps(model, separators=(",", ":")) + ";\n")
print("wrote", OUT, f"{OUT.stat().st_size/1e6:.1f} MB")
# reference predictions, to check the browser code against xgboost (see check_model.js)
ref = dict(rp=m1.predict_proba(te[S][:200])[:, 1].tolist(), rpf=m2.predict_proba(te[F][:200])[:, 1].tolist(),
           fd=m3.predict_proba(te4[G][:200]).tolist(), X=te[F][:200].to_dict("records"), X4=te4[G][:200].to_dict("records"))
Path("/tmp/ref_check.json").write_text(json.dumps(ref).replace("NaN", "null"))
