"""Configure features, training, and tuning for Ensemble Voter."""

from typing import Any, ClassVar, Self

import numpy as np
import polars as pl
from optuna.trial import BaseTrial
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from lakeside.models.ensemble import ENSEMBLE_COLUMN_SELECTOR
from lakeside.trainer import Trainer
from lakeside.types import ModelType


class VotingClassifier(ClassifierMixin, BaseEstimator):
    """Classifier that takes all features and lets the majority win."""

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> Self:
        """Record target classes and input feature count, then return this classifier."""
        if y is None:
            raise ValueError("`y` cannot be None")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: pl.DataFrame) -> np.ndarray:
        """Return class vote fractions across component models."""
        positive = (X.to_numpy() > 0.5).mean(axis=1)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """Predict cancellation when the positive vote fraction exceeds 0.5."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


ENSEMBLE_VOTING_PIPELINE = Pipeline(
    [
        ("column_selector", ENSEMBLE_COLUMN_SELECTOR),
        ("model", VotingClassifier()),
    ],
)


class EnsembleVotingTrainer(Trainer):
    """Fit and predict using the pipeline for the Ensemble Voting."""

    model_name: ClassVar[ModelType] = "ensemble_voting"
    model_version: ClassVar[str] = "ensemble_voting_v1"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_VOTING_PIPELINE


def ensemble_voting_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Return the empty parameter space for the voting ensemble."""
    _, _ = trial, seed
    return {}
