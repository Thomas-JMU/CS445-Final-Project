# Interactive demo: play call predictor

A page visitors can use at the poster session. Three tabs:

- **Run or pass:** set down, distance, field position, quarter and clock, score, timeouts and (optionally) the formation. Shows the model's pass/run probabilities, plus two small charts of how the prediction changes with yards to go and score.
- **4th down:** punt / field goal / go for it, with a "coaching era" slider (how often the league went for it on 4th & 1–3 near midfield in a given season).
- **Beat the model:** real plays from 2024–2025 (never seen in training). Visitors guess run or pass, then see the model's call, the real result and the play-by-play text. Keys: `R`/`P` or arrow keys to guess, `Enter` for the next play.

## Running it

Open `demo/index.html` in any browser. No server or internet connection is needed (the model is in `model.js`; fonts fall back to system fonts offline).

## Rebuilding the model

```
python demo/train_demo.py <data_dir> demo/model.js   # about 30 seconds
```

Models are XGBoost, trained on 2016–2023 regular-season plays with the tree count tuned on 2023, the same protocol as the poster. Test accuracy on 2024–2025:

| Model | Features | Test accuracy |
|---|---|---|
| Run or pass | 8 situation features | 69.7% |
| Run or pass | + shotgun, no huddle | 72.0% |
| 4th-down decision | 8 situation features + league era | 90.3% |

The trees are exported to JSON and evaluated in plain JavaScript in the page. The browser's probabilities match xgboost's to within 0.00001.
