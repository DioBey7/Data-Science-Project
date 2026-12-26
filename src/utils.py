"""Shared setup for Person A and Person B: cleaning, split, folds, features, metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "insurance.csv"
RESULTS_DIR = ROOT / "results"

SEED = 42
TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
ENGINEERED = ["smoker_x_bmi", "obese", "age_sq", "bmi_sq"]
METRICS = ["SSE", "MSE", "RMSE", "R2", "MAPE", "MAE"]

CV = KFold(n_splits=5, shuffle=True, random_state=SEED)

VALID_RANGES = {
    "age": (18, 100),
    "bmi": (10, 70),
    "children": (0, 10),
    "charges": (0.01, np.inf),
}
VALID_CATEGORIES = {
    "sex": {"female", "male"},
    "smoker": {"no", "yes"},
    "region": {"northeast", "northwest", "southeast", "southwest"},
}


def clean(raw):
    """Normalise text, reject missing or invalid values and drop exact duplicates."""
    df = raw.copy()
    df[CATEGORICAL] = df[CATEGORICAL].apply(lambda s: s.str.strip().str.lower())
    for column, (low, high) in VALID_RANGES.items():
        if not df[column].between(low, high).all():
            raise ValueError(f"Missing or out-of-range values in '{column}'")
    for column, allowed in VALID_CATEGORIES.items():
        if not df[column].isin(allowed).all():
            raise ValueError(f"Missing or unknown categories in '{column}'")
    return df.drop_duplicates().reset_index(drop=True)


def load_data(path=DATA_PATH):
    """Read the raw CSV and return the cleaned data (1337 rows)."""
    return clean(pd.read_csv(path))


def split_data(df):
    """Return the fixed 80/20 split: X_train, X_test, y_train, y_test."""
    return train_test_split(
        df.drop(columns=TARGET), df[TARGET], test_size=0.20, random_state=SEED
    )


def add_features(X):
    """Add the shared engineered columns to a frame of raw features."""
    return X.assign(
        smoker_x_bmi=X["smoker"].eq("yes") * X["bmi"],
        obese=X["bmi"].ge(30).astype(int),
        age_sq=X["age"] ** 2,
        bmi_sq=X["bmi"] ** 2,
    )


def score_predictions(y_true, y_pred):
    """Return the five shared metrics plus MAE, in dollars. MAPE is a percentage."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "SSE": mse * len(y_true),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
        "MAPE": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def cross_validate_model(model, X_train, y_train, cv=CV):
    """Average every metric over the folds, on held-out and training parts."""
    folds = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=lambda estimator, X, y: score_predictions(y, estimator.predict(X)),
        return_train_score=True,
    )
    held_out = {f"cv_{m}": folds[f"test_{m}"].mean() for m in METRICS}
    return held_out | {
        "cv_RMSE_std": folds["test_RMSE"].std(),
        "train_RMSE": folds["train_RMSE"].mean(),
        "train_R2": folds["train_R2"].mean(),
    }


def final_scores(model, X_train, y_train, X_test, y_test):
    """Refit on the full training set and score once on the untouched test set."""
    predictions = model.fit(X_train, y_train).predict(X_test)
    return {f"test_{m}": v for m, v in score_predictions(y_test, predictions).items()}
