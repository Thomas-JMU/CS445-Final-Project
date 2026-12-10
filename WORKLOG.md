# NFL Play Prediction: Work Log (local, not in the repo)

Last updated: 2026-12-09 evening (within-season experiment added). This folder holds new experiments for the poster. Nothing here has been added to the GitHub repo.

## What was done so far

### 1. Starting point (from your repo)
- Data: nflverse play-by-play, regular season, run and pass plays only (same filter as `src/train.py`).
- Features: the same 8 pre-snap "situation" features as `train.py`:
  `down`, `ydstogo`, `yardline_100`, `qtr`, `game_seconds_remaining`, `score_differential`,
  `posteam_timeouts_remaining`, `defteam_timeouts_remaining`.
  The "+ team" variant adds `posteam` (offense) as one-hot categories.
- Target: pass = 1, run = 0.
- Your preliminary result (logistic regression, validated on 2023) was reproduced exactly:
  baseline 58.1%, situation-only 65.1% (log loss 0.623), situation + team 64.9% (0.623).

### 2. New data
- Downloaded 2024 and 2025 play-by-play from nflverse (same URL pattern as `explore.py`).
  2025 includes the full regular season (weeks 1–18).
- Team relocations are merged so a franchise keeps one code: OAK→LV, SD→LAC, STL→LA.

### 3. Model comparison (`src/compare_models.py`)
What it does:
1. Trains on 2016–2022 and validates on 2023. XGBoost's number of trees is picked by early stopping on 2023.
2. Retrains on 2016–2023 and tests once on the held-out 2024–2025 seasons (66,411 plays).
3. Models: majority baseline, logistic regression, XGBoost (depth 6, learning rate 0.05),
   and a small neural net (scikit-learn MLP, layers 64 and 32, early stopping). Each is run with and without team.

Test results, 2024–2025:

| Model | Situation only | Situation + team |
|---|---|---|
| Majority baseline | 57.1% / 0.684 | n/a |
| Logistic regression | 65.2% / 0.625 | 65.0% / 0.625 |
| XGBoost | **69.7% / 0.565** | 69.7% / 0.565 |
| Small neural net | 69.4% / 0.573 | 68.7% / 0.576 |

(accuracy / log loss)

Chart: `results/model_comparison_test.png` (made by `src/make_chart.py`).

Is the team effect real? `src/make_chart.py` also runs a paired bootstrap that resamples whole games (500 resamples) on the change in log loss from adding team (`results/team_effect_bootstrap.csv`):
- Logistic regression: +0.0002 (95% CI −0.0004 to +0.0007). No effect.
- XGBoost: +0.0003 (CI −0.0005 to +0.0013). No effect.
- Neural net: +0.0030 (CI +0.0015 to +0.0044). Team makes it slightly *worse*, probably from overfitting.

### 4. Training window experiment (`src/window_experiment.py`)
Question: does recent data (2022–2023 only) beat more data? All runs use the same 2024–2025 test set.
- Windows: all of 2016–2023; recent 2022–2023 only; 2016–2023 with recent seasons weighted more
  (weight = 0.7^(2023 − season), so 2023 = 1.0, 2022 = 0.7, 2016 ≈ 0.08).
- XGBoost trees are picked by early stopping on 10% of the training games, because there's no separate validation season here.
- The neural net is skipped for the weighted window, because scikit-learn's MLP has no sample weights.

| Window | LogReg | LogReg + team | XGB | XGB + team | NN | NN + team |
|---|---|---|---|---|---|---|
| All 2016–2023 | 65.2 / .625 | 65.0 / .625 | 69.7 / .565 | 69.5 / .566 | 69.4 / .573 | 68.7 / .576 |
| Recent 2022–2023 | 65.1 / .624 | 64.9 / .626 | 69.9 / .567 | 69.3 / .570 | 68.4 / .584 | 67.7 / .590 |
| Recency-weighted | 65.3 / .624 | 65.2 / .625 | 69.8 / .565 | 69.8 / .564 | n/a | n/a |

(accuracy % / log loss)

The "All" XGBoost row differs slightly from section 3 (for example, 69.5 vs 69.7 with team) because trees are tuned on held-out training games here, not on 2023.

Takeaways:
- All three windows end up within about 0.003 log loss of each other. Recent-only does not clearly beat more data, and it hurts the neural net.
- Team still adds nothing in the recent window. Recency weighting with team is the best XGBoost run (0.564), but the gap is within the noise.

### 5. Panel 2: richer pre-snap context (`src/build_features.py`, `src/rich_models.py`, `src/gru_model.py`)
This uses the same plays, the same splits (tune on 2023, retrain on 2016–2023, test on 2024–2025) and the same 66,411 test plays as panel 1.

New features (`build_features.py`). All are known before the snap:
- **Drive context:** previous play was a pass or a run (both 0 on the first play of a drive), yards gained on the previous play, play number in the drive, drive pass rate so far, and drive yards so far.
- **Team tendency:** the offense's pass rate in its *earlier* games of the same season, pulled toward the league average early in the season (100 pseudo-plays). This is a smarter way to encode "team" than one-hot, and it can't leak future games.
- **Formation:** `shotgun` and `no_huddle`. These are visible at the line, but they come from the snap itself, and your README's leakage section excludes formation by default. They're kept as a separate, clearly labeled third level.

Feature sets: Situation (8) → + drive & team context (15) → + shotgun/no-huddle (17).

Test results, 2024–2025 (accuracy / log loss):

| Model | Situation (8) | + context | + context + formation |
|---|---|---|---|
| Logistic regression | 65.2% / 0.625 | 65.3% / 0.622 | 70.0% / 0.587 |
| XGBoost | 69.7% / 0.565 | 70.1% / 0.560 | **72.5% / 0.542** |
| Small neural net | 69.5% / 0.573 | 69.4% / 0.570 | 72.2% / 0.549 |
| GRU (drive sequence) | n/a | 69.6% / 0.569 | n/a |

(Situation-only numbers match section 3 within rounding. Tiny differences come from re-tuning.)

**GRU (`gru_model.py`, PyTorch):** reads up to 10 earlier plays of the same drive. Each step holds pass or run, yards gained, down, yards to go, and field position. Its 32-unit summary is joined with the 8 situation features and the team pass rate, then passed through a small 64→32→1 network. It trained for 17 epochs, a count picked by early stopping on 2023, then was retrained on 2016–2023. It lands near the MLP and slightly behind XGBoost with hand-made drive features, so a sequence model doesn't beat simple drive summaries here.

**SHAP (`make_rich_charts.py`):** xgboost's built-in TreeSHAP on 10,000 random test plays from the full-context XGBoost. Shotgun is by far the strongest signal (mean |SHAP| 0.62), followed by down (0.37), yards to go (0.29), and score differential (0.19). Drive pass rate (0.11) and team season-to-date pass rate (0.10) are the most useful context features. Without formation, the ranking is down, yards to go, score, time, field position, drive pass rate, and team pass rate.

Charts: `results/rich_comparison_test.png`, `results/shap_importance.png`.

Takeaways:
- Drive and team context helps a little (XGBoost log loss 0.565 → 0.560). Team *tendency* (season-to-date pass rate) carries some signal even though team *identity* (one-hot) did not.
- Formation is the big jump (to 72.5%), close to Fernandes et al.'s 72.3% pre-snap model. It's partly "seeing the play coming," so present it as a separate result.

### 6. Play success (tried, not a poster panel; Thomas chose 4th downs instead) (`src/build_success.py`, `src/success_models.py`)
**Target:** nflverse `success`, which is 1 when the play's EPA (expected points added) is above 0. About 44% of plays succeed. The same plays, splits and models are used as before (one test play has no EPA, so the test set has 66,410 plays). The play call (pass or run) is an *input* here. The question is: given the situation and the call, will it work?

**New features (`build_success.py`), from earlier games only:** offense's success rate so far this season, defense's success rate allowed so far, and drive success rate so far. Both team rates are pulled toward the league average early in the season.

Test results, 2024–2025 (accuracy / log loss / AUC):

| Features | Logistic regression | XGBoost | Small neural net |
|---|---|---|---|
| Majority baseline | 55.1% / 0.688 / 0.50 | | |
| Situation only (8) | 57.2% / 0.679 / 0.575 | 58.0% / 0.671 / 0.595 | 57.7% / 0.674 / 0.587 |
| Situation + play call | 56.6% / 0.679 / 0.583 | **58.8% / 0.667 / 0.612** | 58.5% / 0.669 / 0.606 |
| + team identity (offense and defense one-hot) | 56.8% / 0.679 / 0.582 | 58.6% / 0.668 / 0.610 | 58.2% / 0.671 / 0.601 |
| + context & team form | 57.1% / 0.677 / 0.588 | 58.8% / 0.666 / 0.614 | 58.6% / 0.669 / 0.606 |
| + context + shotgun/no-huddle | 57.1% / 0.677 / 0.589 | 58.9% / 0.666 / 0.615 | 58.4% / 0.670 / 0.606 |

**SHAP (XGBoost, context & team form, `results/success_shap.csv`):** yards to go is by far the top feature, then the play call, down, offense success rate to date, field position, time left, and defense success allowed to date.

**Run vs. pass "what if" (`results/success_run_vs_pass.png`):** each test play is scored twice by the XGBoost context model, once as a run and once as a pass. Passing looks better on 1st & 10 (49% vs. 39%) and on 2nd & medium or long. Running looks better on short yardage (3rd & short: 63% vs. 55%) and on 3rd & medium. These are model estimates, not causal effects. Teams pick calls for reasons the model can't see, such as defensive alignment. For example, 3rd & long runs are often draws against soft coverage.

Takeaways:
- Success is much harder to predict than the call. The best model reaches 58.9% vs. a 55.1% baseline (AUC about 0.61). Most of a play's outcome is decided after the snap.
- Knowing the call helps (XGBoost log loss 0.671 → 0.667). Team identity again doesn't help, while team *form* adds a little.
- Logistic regression barely beats the baseline. The relationships are non-linear, for example yards to go interacting with the call.

### 7. Panel 3: 4th-down decisions (`src/build_fourth.py`, `src/fourth_models.py`)
**Target:** what the offense did on 4th down: punt, field goal, or go for it (a run or pass, including fakes). It uses regular-season plays, excludes plays wiped out by penalties, and has 7,619 test plays in 2024–2025. The splits and models are the same as before (XGBoost depth 4, because there's less data). It's a collection of models, not a GRU: a 4th-down call depends on the situation, not the drive history, and there are only about 30k training plays.

**Features:** yards to go, field position, quarter, game and half time left, score differential, and both teams' timeouts (down is always 4).

**Versions:**
1. Situation only.
2. + team name (one-hot), as in panel 1.
3. + era: last season's league go-for-it rate on "go-able" 4th downs. Go-for-it rates rose from 36% (2016) to 60% (2025) on these downs, so a model trained on 2016–2023 under-predicts modern aggressiveness. Without this control, a team feature could look useful only because it picks up the league trend.
4. + era + team aggressiveness: the team's go rate on go-able 4th downs in *earlier* games this season, blended with its previous-season rate (10 pseudo-attempts), plus the previous-season rate on its own.

"Go-able" = 4th & 1–3 between your own 35 and the opponent's 30 (yardline_100 31–65), where the decision is a real judgment call.

Test results, 2024–2025 (accuracy / log loss / go recall):

| Version | Logistic regression | XGBoost | Small neural net |
|---|---|---|---|
| Always punt | 52.2% / 1.031 | | |
| Situation only | 82.2% / 0.422 | 89.3% / 0.254 / 0.65 | 88.1% / 0.282 |
| + team name | 82.5% / 0.420 | 89.4% / 0.253 / 0.66 | 88.0% / 0.279 |
| + era | 82.7% / 0.413 | 90.3% / **0.234** / 0.71 | 88.6% / 0.266 |
| + era + team aggressiveness | 82.4% / 0.413 | **90.4%** / 0.236 / 0.72 | 88.6% / 0.270 |

**On the go-able downs only (1,006 plays, go versus not, XGBoost):** situation 0.482 log loss, + team name 0.487, + era 0.431, + era + aggressiveness 0.426. Aggressiveness improves on era by 0.005, but a bootstrap 95% CI of −0.016 to +0.006 includes zero. With roughly 1,000 judgment-call plays, the test can't confirm it.

**Team chart (`results/fourth_team_aggressiveness.png`):** for each team, the actual go rate on go-able downs minus the rate the "+ era" model expects. The model has no team information, and the result is centered on the league average. DAL and NYG (+18 points) and ATL (+13) are the most aggressive. HOU and SEA (−18) and PIT (−14) are the most conservative. A team's 2024 and 2025 values correlate at r = 0.37, so aggressiveness partly persists across seasons, but each team has only 18–42 plays here.

Takeaways:
- 4th downs are very predictable from the situation (XGBoost 89–90% against a 52% baseline), because most are obvious punts or kicks.
- The league-wide shift toward going for it matters more than any single team. Adding the era raises go recall from 0.65 to 0.71.
- Teams clearly differ (the chart spans about ±18 points), and a team-tendency feature helps a little on the judgment calls. The test set is too small to confirm it, and team name alone does nothing.

### 8. Within-season experiment (`src/within_season.py`)
**Question:** within one season, with the same coaches and rosters, does team identity start to matter?
**Setup:** for 2024 and for 2025, predict weeks 13–18 (run vs. pass) using the same 8 features, with and without the offense's team (one-hot). The split is by week, so no game appears on both sides. Three training sources are compared on the same late-season plays:
(a) that season's weeks 1–12 only (about 22k plays), (b) all prior seasons only, (c) prior seasons + that season's weeks 1–12.
XGBoost trees are picked by early stopping on 10% of training games. The team effect is tested with a paired game-level bootstrap (1,000 resamples).

XGBoost log loss on weeks 13–18 (no team → with team; negative change = team helps):

| Training data | 2024 | 2025 |
|---|---|---|
| This season wk 1–12 only | 0.5726 → 0.5670 (−0.0056, CI −0.0086 to −0.0027) | 0.5764 → 0.5735 (−0.0029, CI −0.0053 to −0.0007) |
| Prior seasons only | 0.5655 → 0.5642 (−0.0013, CI includes 0) | 0.5713 → 0.5729 (+0.0016, CI includes 0) |
| Prior seasons + wk 1–12 | 0.5644 → **0.5614** (−0.0030, CI −0.0054 to −0.0008) | **0.5705** → 0.5712 (+0.0007, CI includes 0) |

Logistic regression: team never makes a significant difference (every CI includes 0). Full numbers are in `results/within_season.csv` and `results/within_season_team_bootstrap.csv`.

Takeaways:
- **This is the first place team identity reliably helps.** When the model learns from the *same season's* early weeks, adding team improves XGBoost on the late weeks in both 2024 and 2025, and the CIs exclude zero.
- Team learned from *prior* seasons doesn't carry over. That supports "team tendencies are real but change from year to year" (new coordinators, quarterbacks, rosters).
- The effect is small (0.003–0.006 log loss, about 0.3–0.4 accuracy points). The single-season model also starts weaker than one trained on many seasons, so team partly makes up for having less data.
- The best setup is prior seasons + early weeks. Team helps there in 2024 but not in 2025, so it's a mixed result.
- Only XGBoost benefits. It can combine team with the situation (for example, a given team passing on 2nd & short), which a linear model can't.

## Main findings for the poster
1. Model choice matters much more than team identity. XGBoost improves on logistic regression by about 4.5 accuracy points and 0.06 log loss.
2. Knowing the offense's team does not help on held-out seasons for any model, and the bootstrap confirms it.
3. A narrower, more recent training window doesn't improve consistency over using all seasons.
4. Team as a *tendency* (season-to-date pass rate) helps slightly where team as an *identity* didn't. Drive context helps a little, and a GRU over the drive doesn't beat simple drive summaries.
5. Adding shotgun/no-huddle lifts XGBoost to 72.5%, and SHAP ranks shotgun as the top feature. Present it separately, because it's formation information.
6. One line for the poster: play success (EPA > 0) is mostly decided after the snap (58.9% vs. a 55.1% baseline).
7. 4th downs: 90% accuracy from the situation alone plus a league-era control. Team aggressiveness varies a lot between teams and partly persists from 2024 to 2025 (r = 0.37), but adds only a small gain the test can't confirm.
8. Within a season, team identity *does* help XGBoost a little (log loss −0.003 to −0.006, significant in both 2024 and 2025 when trained on that season's early weeks). Team learned from prior seasons does not carry over. Tendencies are real but season-specific.
9. For context, Fernandes et al. (2020) reported 72.3% with pre-snap reads and 75.3% with a neural net on 2013–2017 data. Keep their numbers in a separate "prior work" box, not mixed with ours.

## How to run
Requirements: Python 3.10+, `pandas numpy scikit-learn xgboost matplotlib pyarrow torch` (torch is only needed for the GRU).

1. Put `play_by_play_2016.csv.gz` … `play_by_play_2025.csv.gz` in a data folder. Your repo's `data/` already has 2016–2023. For 2024 and 2025:
   `https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2024.csv.gz` (same pattern for 2025).
2. From this folder, run:
   ```
   python src/compare_models.py <data_dir> results       # about 1 minute
   python src/make_chart.py results                      # chart + bootstrap, about 1 minute
   python src/window_experiment.py <data_dir> results    # about 1 minute
   # Panel 2 (richer context). Run in this order:
   python src/build_features.py <data_dir> <data_dir>    # writes features.parquet, about 1 minute
   python src/rich_models.py <data_dir> results          # about 2 minutes
   python src/gru_model.py <data_dir> results            # about 1 minute on CPU
   python src/make_rich_charts.py results
   # Play success (not on the poster). Needs features.parquet from build_features.py:
   python src/build_success.py <data_dir>                 # writes success_features.parquet
   python src/success_models.py <data_dir> results        # about 2 minutes
   python src/make_success_charts.py results
   # Panel 3 (4th downs):
   python src/build_fourth.py <data_dir>                  # writes fourth.parquet
   python src/fourth_models.py <data_dir> results         # under 1 minute
   python src/make_fourth_charts.py results
   # Within-season test (needs features.parquet):
   python src/within_season.py <data_dir> results         # about 2 minutes
   ```

Seeds are fixed (445), so results should match within rounding.

## AI tool use (for the README)
Claude (Opus 5.5) wrote the scripts in `src/`, made the charts and wrote this log, following your plan and choices: keep the 8 features for panel 1, add XGBoost and a small neural net, test on 2024–2025, compare training windows, then add a richer-context panel with a GRU and SHAP, a play-success test, and a 4th-down decision panel.
