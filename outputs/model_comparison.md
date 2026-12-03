| model                           | setting                   |    R2 |   RMSE_TL_m2 |   MAE_TL_m2 |   R2_log |   RMSE_log |
|:--------------------------------|:--------------------------|------:|-------------:|------------:|---------:|-----------:|
| RandomForest                    | default                   | 0.565 |      4508.46 |     2235.97 |    0.677 |      0.519 |
| RandomForest                    | tuned (nested spatial CV) | 0.582 |      4420.87 |     2206.09 |    0.682 |      0.515 |
| XGBoost                         | default                   | 0.592 |      4369.58 |     2272.06 |    0.675 |      0.521 |
| XGBoost                         | tuned (nested spatial CV) | 0.577 |      4449.07 |     2316.49 |    0.682 |      0.515 |
| LightGBM                        | default                   | 0.596 |      4344.62 |     2251.71 |    0.674 |      0.522 |
| LightGBM                        | tuned (nested spatial CV) | 0.595 |      4352.14 |     2314.73 |    0.669 |      0.526 |
| Baseline (median by imar class) | -                         | 0.335 |      5575.11 |     2880.05 |    0.493 |      0.65  |