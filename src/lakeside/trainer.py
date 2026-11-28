"""Shared full-data fitting and prediction wrapper."""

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
    """Own an independent pipeline and optionally apply saved best parameters."""

    model_name: ClassVar[ModelType]
    model_version: ClassVar[str]
    pipeline_template: ClassVar[Pipeline]

    def __init__(self, pipeline: Pipeline | None = None, *, use_best_params: bool = True) -> None:
        self.pipeline = clone(self.pipeline_template if pipeline is None else pipeline)
        if use_best_params:
            params = self.load_best_params()
            if params is not None:
                self.apply_best_params(params)

    def load_best_params(self) -> dict[str, Any] | None:
        """Read the versioned parameter file, falling back to pipeline defaults if absent."""
        path = OUTPUT_DIR / self.model_name / self.model_version / "best_params.json"
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as file:
            params: dict[str, Any] = json.load(file)
        logger.info("Loaded best parameters from %s", path)
        return params

    def apply_best_params(self, params: dict[str, Any]) -> None:
        """Apply estimator arguments and already-qualified pipeline parameters."""
        self.pipeline.set_params(
            **{name if "__" in name else f"model__{name}": value for name, value in params.items()}
        )

    def fit(self, X: pl.DataFrame, y: pl.Series) -> Self:
        """Start a fresh fit while preserving the configured pipeline parameters."""
        self.pipeline = clone(self.pipeline)
        self._fit_pipeline(X, y)
        return self

    def _fit_pipeline(self, X: pl.DataFrame, y: pl.Series) -> None:
        self.pipeline.fit(X, y)

    def predict(self, X: pl.DataFrame) -> NDArray[Any]:
        return np.asarray(self.pipeline.predict(X))

    def predict_proba(self, X: pl.DataFrame) -> NDArray[Any]:
        return np.asarray(self.pipeline.predict_proba(X))
