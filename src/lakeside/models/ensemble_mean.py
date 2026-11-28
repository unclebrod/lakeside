"""Configure features, training, and tuning for Ensemble Mean."""

from typing import Any, ClassVar, Self

import numpy as np
import polars as pl
from optuna.trial import BaseTrial
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from lakeside.models.ensemble import ENSEMBLE_COLUMNS
from lakeside.trainer import Trainer
from lakeside.types import ModelType


class MeanClassifier(ClassifierMixin, BaseEstimator):
    """Classifer that takes all features and averages them to make predictions."""

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> Self:
        if y is None:
            raise ValueError("`y` cannot be None")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: pl.DataFrame) -> np.ndarray:
        positive = X.to_numpy().mean(axis=1)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


ENSEMBLE_COLUMN_SELECTOR = ColumnTransformer(
    transformers=[("features", "passthrough", ENSEMBLE_COLUMNS)],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")

ENSEMBLE_MEAN_PIPELINE = Pipeline(
    [
        ("column_selector", ENSEMBLE_COLUMN_SELECTOR),
        ("model", MeanClassifier()),
    ],
)


class EnsembleMeanTrainer(Trainer):
    """Fit and predict using the pipeline for the Ensemble Mean."""

    model_name: ClassVar[ModelType] = "ensemble_mean"
    model_version: ClassVar[str] = "ensemble_mean_v1"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_MEAN_PIPELINE


def ensemble_mean_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for AdaBoost."""
    _, _ = trial, seed
    return {}
