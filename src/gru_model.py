"""GRU over each drive's previous plays (up to 10), combined with the current situation.
Step input per earlier play: was it a pass, was it a run, yards gained, down, yards to go, field position.
Head input: GRU summary + the 8 situation features + team pass rate to date.
Protocol: train 2016-2022, pick epochs on 2023; retrain 2016-2023 for that many epochs; test 2024-2025."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, log_loss
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); K = 10; SEED = 445
torch.set_num_threads(4)
S = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "score_differential",
     "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
HEAD = S + ["team_pass_rate_to_date"]
df = pd.read_parquet(DATA / "features.parquet")
df["is_run"] = 1 - df.target
step = pd.DataFrame({"p": df.target, "r": df.is_run, "y": df.yards_gained.fillna(0) / 10,
                     "d": df.down.fillna(0) / 4, "t": df.ydstogo / 10, "f": df.yardline_100.fillna(50) / 100})
g = step.groupby([df.game_id, df.fixed_drive], sort=False)
seq = np.zeros((len(df), K, step.shape[1]), dtype=np.float32)  # most recent play last; zeros = padding
for k in range(1, K + 1):
    seq[:, K - k, :] = g.shift(k).fillna(0).values
H = df[HEAD].copy(); H = H.fillna(H[df.season <= 2023].median())
mu, sd = H[df.season <= 2023].mean(), H[df.season <= 2023].std()
H = ((H - mu) / sd).values.astype(np.float32); y = df.target.values.astype(np.float32)

class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.gru = nn.GRU(step.shape[1], 32, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(32 + len(HEAD), 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, h):
        _, z = s.gru(x); return s.mlp(torch.cat([z[-1], h], 1)).squeeze(1)

def predict(net, idx):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 8192):
            j = idx[i:i+8192]; out.append(torch.sigmoid(net(torch.from_numpy(seq[j]), torch.from_numpy(H[j]))).numpy())
    return np.concatenate(out)

def train(tr_idx, epochs, val_idx=None):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.BCEWithLogitsLoss(); hist = []
    for ep in range(epochs):
        net.train(); t0 = time.time()
        for b in np.array_split(rng.permutation(tr_idx), len(tr_idx) // 1024):
            opt.zero_grad(); l = lossf(net(torch.from_numpy(seq[b]), torch.from_numpy(H[b])), torch.from_numpy(y[b])); l.backward(); opt.step()
        if val_idx is not None:
            p = predict(net, val_idx); ll = log_loss(y[val_idx], p); hist.append(ll)
            print(f"epoch {ep+1} val ll={ll:.4f} acc={accuracy_score(y[val_idx], p >= .5):.4f} ({time.time()-t0:.0f}s)", flush=True)
            if len(hist) - 1 - int(np.argmin(hist)) >= 3: break
    return net, hist

s = df.season.values
_, hist = train(np.where(s <= 2022)[0], 20, np.where(s == 2023)[0])
best = int(np.argmin(hist)) + 1; print("best epochs", best)
net, _ = train(np.where(s <= 2023)[0], best)
te = np.where(s >= 2024)[0]; p = predict(net, te)
res = dict(features="Drive sequence (GRU) + situation + team rate", model="GRU", epochs=best,
           val_log_loss=min(hist), accuracy=accuracy_score(y[te], p >= .5), log_loss=log_loss(y[te], p))
print(res); pd.DataFrame([res]).to_csv(OUT / "gru_result.csv", index=False)
pr = pd.read_parquet(OUT / "rich_test_predictions.parquet"); pr["GRU"] = p; pr.to_parquet(OUT / "rich_test_predictions.parquet", index=False)
