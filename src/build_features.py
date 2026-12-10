"""Build the richer pre-snap feature table (2016-2025). Same play filter as train.py
(regular season, run/pass, known offense), so the 2024-2025 test set matches the 8-feature runs.
Every added feature is known before the snap."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NUM = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
       "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
COLS = NUM + ["game_id", "play_id", "season", "week", "season_type", "posteam", "play_type",
              "fixed_drive", "yards_gained", "shotgun", "no_huddle"]
df = pd.concat([pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", usecols=COLS, low_memory=False)
                for s in range(2016, 2026)], ignore_index=True)
df = df[(df.season_type == "REG") & df.play_type.isin(["run", "pass"]) & df.posteam.notna()].copy()
df["posteam"] = df.posteam.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
df = df.sort_values(["game_id", "play_id"]).reset_index(drop=True)
df["target"] = (df.play_type == "pass").astype(int)

# Drive context: earlier run/pass plays by this offense on the same drive.
g = df.groupby(["game_id", "fixed_drive"], sort=False)
df["drive_play_num"] = g.cumcount() + 1
prev = g.target.shift(1)
df["prev_pass"] = (prev == 1).astype(int)
df["prev_run"] = (prev == 0).astype(int)          # both 0 = first play of drive
df["prev_yards"] = g.yards_gained.shift(1).fillna(0)
df["drive_pass_rate"] = (g.target.cumsum() - df.target) / (df.drive_play_num - 1).replace(0, np.nan)
df["drive_pass_rate"] = df.drive_pass_rate.fillna(-1)   # -1 = no earlier plays
df["drive_yards_so_far"] = g.yards_gained.cumsum() - df.yards_gained.fillna(0)

# Team tendency: offense's pass rate in earlier games of the same season, shrunk toward the
# league average early in the season (100 pseudo-plays). Uses only past games.
gm = (df.groupby(["season", "posteam", "week"]).target.agg(["sum", "size"]).reset_index()
      .sort_values(["season", "posteam", "week"]))
gg = gm.groupby(["season", "posteam"])
gm["cp"], gm["cn"] = gg["sum"].cumsum() - gm["sum"], gg["size"].cumsum() - gm["size"]
league = df[df.season <= 2023].target.mean()
gm["team_pass_rate_to_date"] = (gm.cp + 100 * league) / (gm.cn + 100)
df = df.merge(gm[["season", "posteam", "week", "team_pass_rate_to_date"]],
              on=["season", "posteam", "week"], how="left")
df[["shotgun", "no_huddle"]] = df[["shotgun", "no_huddle"]].fillna(0)
df.to_parquet(OUT / "features.parquet", index=False)
print(len(df), (df.season >= 2024).sum())
print(df[df.season >= 2024][["prev_pass", "prev_run", "drive_play_num", "team_pass_rate_to_date", "shotgun", "no_huddle"]].describe().round(3))
