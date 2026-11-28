"""Provide shared parameter loading, fitting, and prediction behavior for model trainers."""

import json
import logging
from typing import Any, ClassVar, Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from lakeside.paths import OUTPUT_DIR
from lakeside.types import ModelType

logger = logging.getLogger(__name__)


class Trainer:
    """Manage an independent model pipeline with optional saved parameters and explicit validation data."""

    model_name: ClassVar[ModelType]
    model_version: ClassVar[str]
    pipeline_template: ClassVar[Pipeline]

    def __init__(
        self,
        pipeline: Pipeline | None = None,
        *,
        use_best_params: bool = True,
    ) -> None:
        self.pipeline = clone(self.pipeline_template if pipeline is None else pipeline)
        self.n_estimators_: int | None = None
        self.best_epoch_: int | None = None
        if use_best_params:
            params = self.load_best_params()
            if params is not None:
                self.set_params(params)

    def load_best_params(self) -> dict[str, Any] | None:
        """Read saved parameters for this model version, returning None when the file is absent."""
        path = OUTPUT_DIR / self.model_name / self.model_version / "best_params.json"
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as file:
            params: dict[str, Any] = json.load(file)
        logger.info("Loaded best parameters from %s", path)
        return params

    def set_params(self, params: dict[str, Any]) -> Self:
        """Apply estimator or nested pipeline parameters and return this trainer."""
        self.pipeline.set_params(
            **{name if "__" in name else f"model__{name}": value for name, value in params.items()}
        )
        return self

    def fit(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        *,
        X_val: pl.DataFrame | None = None,
        y_val: pl.Series | None = None,
    ) -> Self:
        """Fit a fresh pipeline with optional paired validation data and reset fitted iteration counts."""
        self.n_estimators_ = None
        self.best_epoch_ = None
        if (X_val is None) != (y_val is None):
            raise ValueError("Validation features and targets must be supplied together")
        self.pipeline = clone(self.pipeline)
        self._fit_pipeline(X, y, X_val=X_val, y_val=y_val)
        return self

    def _fit_pipeline(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        *,
        X_val: pl.DataFrame | None = None,
        y_val: pl.Series | None = None,
    ) -> None:
        if X_val is not None:
            raise ValueError(f"Validation fitting is not supported for {self.model_name}")
        self.pipeline.fit(X, y)

    def predict(self, X: pl.DataFrame) -> NDArray[Any]:
        """Return predicted class labels for the supplied feature frame."""
        return np.asarray(self.pipeline.predict(X))

    def predict_proba(self, X: pl.DataFrame) -> NDArray[Any]:
        """Return class probabilities in the fitted estimator's class order."""
        return np.asarray(self.pipeline.predict_proba(X))
