"""Configure features, training, and tuning for Ensemble Logistic Regression with polynomial features."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from lakeside.models.ensemble import ENSEMBLE_COLUMN_SELECTOR
from lakeside.trainer import Trainer
from lakeside.types import ModelType

ENSEMBLE_LR_POLY_PIPELINE = Pipeline(
    [
        ("column_selector", ENSEMBLE_COLUMN_SELECTOR),
        ("input_scale", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
        ("output_scale", StandardScaler()),
        ("model", LogisticRegression()),
    ],
)


class EnsembleLRPolyTrainer(Trainer):
    """Fit and predict using the pipeline for the Ensemble Logistic Regression with polynomial features."""

    model_name: ClassVar[ModelType] = "ensemble_lr_poly"
    model_version: ClassVar[str] = "ensemble_lr_poly_v2"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_LR_POLY_PIPELINE


def ensemble_lr_poly_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for Ensemble Logistic Regression with polynomial features."""
    return {
        # Static logistic parameters
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        # Logistic regularization
        "C": trial.suggest_float("C", 1e-6, 1e3, log=True),
        # Polynomial representation
        "poly__degree": trial.suggest_int("poly__degree", 2, 4),
        "poly__interaction_only": trial.suggest_categorical("poly__interaction_only", [True, False]),
        "poly__include_bias": trial.suggest_categorical("poly__include_bias", [False]),
    }
