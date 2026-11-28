"""Configure features, training, and tuning for Ensemble Logistic Regression."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lakeside.models.ensemble import ENSEMBLE_COLUMN_SELECTOR
from lakeside.trainer import Trainer
from lakeside.types import ModelType

ENSEMBLE_LR_PIPELINE = Pipeline(
    [
        ("column_selector", ENSEMBLE_COLUMN_SELECTOR),
        ("scale", StandardScaler()),
        ("model", LogisticRegression()),
    ],
)


class EnsembleLRTrainer(Trainer):
    """Fit and predict using the pipeline for the Ensemble Logistic Regression."""

    model_name: ClassVar[ModelType] = "ensemble_lr"
    model_version: ClassVar[str] = "ensemble_lr_v1"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_LR_PIPELINE


def ensemble_lr_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for Ensemble Logistic Regression."""
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        # Hyperparameters to be tuned by Optuna
        "C": trial.suggest_float("C", 1e-4, 100, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
    }
