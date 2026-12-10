"""4th-down decisions: go (run/pass), punt, field goal. Regular season 2016-2025.
Team aggressiveness = share of 'go-able' 4th downs (4th & 1-3 between own 35 and opp 30,
i.e. yardline_100 31-65) the offense went for in EARLIER games this season, blended with the team's
previous-season rate (10 pseudo-attempts), which itself is shrunk to the league rate."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
DATA = Path(sys.argv[1])
COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "down",
        "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "half_seconds_remaining",
        "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
df = pd.concat([pd.read_csv(DATA / f"play_by_play_{s}.csv.gz", usecols=COLS, low_memory=False)
                for s in range(2016, 2026)], ignore_index=True)
df = df[(df.season_type == "REG") & (df.down == 4) & df.posteam.notna()
        & df.play_type.isin(["run", "pass", "punt", "field_goal"])].copy()
for c in ["posteam", "defteam"]: df[c] = df[c].replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
df["decision"] = df.play_type.map({"run": "go", "pass": "go", "punt": "punt", "field_goal": "field_goal"})
df["y"] = df.decision.map({"punt": 0, "field_goal": 1, "go": 2})
df["goable"] = ((df.ydstogo <= 3) & df.yardline_100.between(31, 65)).astype(int)
df["went"] = (df.decision == "go").astype(int)

ga = df[df.goable == 1]
league = ga.groupby("season").went.mean()
season_rate = ga.groupby(["season", "posteam"]).went.agg(["sum", "size"]).reset_index()
season_rate["rate"] = (season_rate["sum"] + 10 * season_rate.season.map(league)) / (season_rate["size"] + 10)
prev = season_rate[["season", "posteam", "rate"]].assign(season=lambda d: d.season + 1).rename(columns={"rate": "prev_rate"})
gm = ga.groupby(["season", "posteam", "week"]).went.agg(["sum", "size"]).reset_index()
weeks = df[["season", "posteam", "week"]].drop_duplicates()
gm = weeks.merge(gm, how="left").fillna({"sum": 0, "size": 0}).sort_values(["season", "posteam", "week"])
gg = gm.groupby(["season", "posteam"])
gm["cs"], gm["cn"] = gg["sum"].cumsum() - gm["sum"], gg["size"].cumsum() - gm["size"]
gm = gm.merge(prev, how="left")
# prior for the season: previous-season rate, or the previous season's league rate if unknown
gm["prior"] = gm.prev_rate.fillna(gm.season.map(lambda s: league.get(s - 1, league.iloc[0])))
gm["aggr_to_date"] = (gm.cs + 10 * gm.prior) / (gm.cn + 10)
gm["goable_seen"] = gm.cn
df = df.merge(gm[["season", "posteam", "week", "aggr_to_date", "prev_rate", "goable_seen"]], how="left")
df["prev_rate"] = df.prev_rate.fillna(df.aggr_to_date)
df.to_parquet(DATA / "fourth.parquet", index=False)
print(df.groupby("season").agg(n=("y", "size"), go=("went", "mean"), goable_go=("went", lambda s: s[df.loc[s.index, "goable"] == 1].mean())).round(3))
print(df[df.season >= 2024].decision.value_counts(normalize=True).round(3))
