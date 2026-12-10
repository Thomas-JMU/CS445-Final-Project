"""Add the play-success target to the feature table.
success = nflverse `success` (1 if the play's EPA > 0). Also adds defense and team-form features
computed only from EARLIER games of the same season."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
DATA = Path(sys.argv[1])
f = pd.read_parquet(DATA / "features.parquet")
extra = pd.concat([pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", low_memory=False,
                               usecols=["game_id", "play_id", "defteam", "success", "epa"])
                   for s in range(2016, 2026)], ignore_index=True)
df = f.merge(extra, on=["game_id", "play_id"], how="left")
df["defteam"] = df.defteam.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
print("missing success:", df.success.isna().sum())
df = df[df.success.notna()].copy(); df["success"] = df.success.astype(int)
league = df[df.season <= 2023].success.mean()

def to_date(key, name):
    gm = (df.groupby(["season", key, "week"]).success.agg(["sum", "size"]).reset_index()
          .sort_values(["season", key, "week"]))
    gg = gm.groupby(["season", key])
    cp, cn = gg["sum"].cumsum() - gm["sum"], gg["size"].cumsum() - gm["size"]
    gm[name] = (cp + 100 * league) / (cn + 100)
    return gm[["season", key, "week", name]]
df = df.merge(to_date("posteam", "off_success_to_date"), on=["season", "posteam", "week"], how="left")
df = df.merge(to_date("defteam", "def_success_allowed_to_date"), on=["season", "defteam", "week"], how="left")
# Drive success so far (earlier plays only)
g = df.sort_values(["game_id", "play_id"]).groupby(["game_id", "fixed_drive"], sort=False)
df = df.sort_values(["game_id", "play_id"])
df["drive_success_rate"] = ((g.success.cumsum() - df.success) / (df.drive_play_num - 1).replace(0, np.nan)).fillna(-1)
df["is_pass"] = df.target
df.to_parquet(DATA / "success_features.parquet", index=False)
print(len(df), (df.season >= 2024).sum(), "league success", round(league, 4))
print(df.groupby(["is_pass"]).success.mean().round(3))
