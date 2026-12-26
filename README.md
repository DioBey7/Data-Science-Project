# Medical Cost Prediction

Predicting yearly medical charges from `data/insurance.csv`, a two-person data science project.

| Path | Content | Owner |
|---|---|---|
| `src/utils.py` | Cleaning, 80/20 split, folds, features, metrics | Shared |
| `src/inference.py` | Confidence intervals and the six-step test template | Shared |
| `src/models.py` | Feature sets, pipelines, tuning, score tables | Shared |
| `src/plotting.py` | Plot style and shared charts | Shared |
| `notebooks/01_part_a.ipynb` | Mean and variance tests, OLS theory, linear and distance models | Person A |
| `notebooks/02_part_b.ipynb` | Proportion and chi-square tests, regularization, tree models | Person B |
| `notebooks/03_final_comparison.ipynb` | Combined tables and final conclusions | Both |
| `results/` | Test and score tables from each part | Both |

## How to run
Tested with Python 3.13. Install the packages listed in `requirements.txt`, open a notebook from the `notebooks` folder in Jupyter and choose **Restart & Run All**. Run them in order, because `03_final_comparison.ipynb` reads the result files of the first two. Parts A and B take one to three minutes each.

## Shared rules
- The data has 1,337 rows after removing one duplicate: 1,069 for training and 268 for testing.
- Load the data with `load_data()` and `split_data()`, so both parts use exactly the same rows.
- Choose features and settings with the shared `CV` folds on the training set. Use the test set once, at the end.
- Get every score from `cross_validate_model()` and `final_scores()`, so the score tables have the same metric columns and can be combined.

## Result files
- `part_*_scores.csv`: `model`, `features`, `settings`, then `cv_`, `train_` and `test_` metrics. MAPE is a percentage and MAE is included for the final leaderboard.
- `part_*_tests.csv`: `test`, `role`, `H0`, `H1`, `tail`, `n`, `df`, `alpha`, `statistic_type`, `statistic`, `critical_low`, `critical_high`, `p_value`, `decision`.
