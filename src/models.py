"""Feature sets, model pipelines, tuning and score tables used by both parts."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.utils import (
    CATEGORICAL, CV, ENGINEERED, NUMERIC, add_features, cross_validate_model, final_scores,
)

FEATURE_SETS = {
    "original": NUMERIC,
    "interaction": NUMERIC + ["smoker_x_bmi"],
    "shared": NUMERIC + ENGINEERED,
    "extended": NUMERIC + ENGINEERED + ["smoker_x_obese"],
}


def feature_grid(*names):
    """Search grid over the named feature sets, or over all of them."""
    return {"features__kw_args": [{"feature_set": name} for name in names or FEATURE_SETS]}


def build_features(X, feature_set="original"):
    """Return the numeric columns of a feature set together with the categorical columns."""
    X = add_features(X)
    X["smoker_x_obese"] = X["smoker"].eq("yes") * X["obese"]
    return X[FEATURE_SETS[feature_set] + CATEGORICAL]


def design_matrix(X, columns=NUMERIC, drop="first"):
    """Intercept, numeric columns and one-hot categories as a labelled frame."""
    encoder = OneHotEncoder(drop=drop, sparse_output=False).set_output(transform="pandas")
    dummies = encoder.fit_transform(X[CATEGORICAL])
    return pd.concat([pd.Series(1.0, X.index, name="intercept"), X[list(columns)], dummies], axis=1).astype(float)


def make_model(estimator, feature_set="original", scaler=None):
    """Pipeline: feature set, scaling (z-score by default) and one-hot encoding, estimator."""
    prepare = ColumnTransformer([
        ("numeric", StandardScaler() if scaler is None else scaler, make_column_selector(dtype_include="number")),
        ("categorical", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"feature_set": feature_set})),
        ("prepare", prepare),
        ("model", estimator),
    ])


class GroupMeanRegressor(RegressorMixin, BaseEstimator):
    """Predict the training mean of each group, or the overall mean if no group matches."""

    BINS = {"bmi": [0, 18.5, 25, 30, 35, np.inf], "age": [0, 29, 39, 49, 59, np.inf]}

    def __init__(self, by=()):
        self.by = by

    def _groups(self, X):
        return pd.DataFrame({
            c: pd.cut(X[c], self.BINS[c], right=c == "age", labels=False) if c in self.BINS else X[c]
            for c in self.by
        })

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        if self.by:
            self.table_ = (self._groups(X).assign(prediction=np.asarray(y))
                           .groupby(list(self.by), as_index=False)["prediction"].mean())
        return self

    def predict(self, X):
        if not self.by:
            return np.full(len(X), self.mean_)
        merged = self._groups(X).merge(self.table_, on=list(self.by), how="left")
        return merged["prediction"].fillna(self.mean_).to_numpy()


def tune(model, grid, X_train, y_train):
    """Search a grid with the shared folds and refit the setting with the lowest RMSE."""
    search = GridSearchCV(model, grid, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=-1)
    return search.fit(X_train, y_train)


def describe(search):
    """Return the chosen feature set and hyperparameters as text."""
    settings = {k.split("__")[-1]: v for k, v in search.best_params_.items() if k != "features__kw_args"}
    return {"features": search.best_estimator_["features"].kw_args["feature_set"],
            "settings": ", ".join(f"{k}={v}" for k, v in settings.items())}


def cv_score_table(models, searches, X_train, y_train):
    """CV and training scores of every model, sorted by CV RMSE."""
    settings = pd.DataFrame({name: describe(s) for name, s in searches.items()}).T
    scores = pd.DataFrame({name: cross_validate_model(m, X_train, y_train) for name, m in models.items()}).T
    return settings.reindex(scores.index).fillna("").join(scores).sort_values("cv_RMSE")


def add_test_scores(cv_scores, models, X_train, y_train, X_test, y_test):
    """Score each model once on the test set, keeping the CV order."""
    test_scores = pd.DataFrame({
        name: final_scores(models[name], X_train, y_train, X_test, y_test) for name in cv_scores.index
    }).T
    return cv_scores.join(test_scores).rename_axis("model").reset_index()
