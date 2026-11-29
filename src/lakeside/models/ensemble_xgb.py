"""Configure features, training, and tuning for Ensemble XGBoost."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from lakeside.models.ensemble import ENSEMBLE_COLUMN_SELECTOR
from lakeside.trainer import Trainer
from lakeside.types import ModelType

ENSEMBLE_XGB_PIPELINE = Pipeline(
    [
        ("column_selector", ENSEMBLE_COLUMN_SELECTOR),
        ("model", XGBClassifier()),
    ],
)


class EnsembleXGBTrainer(Trainer):
    """Fit and predict using the pipeline for the Ensemble XGBoost."""

    model_name: ClassVar[ModelType] = "ensemble_xgb"
    model_version: ClassVar[str] = "ensemble_xgb_v1"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_XGB_PIPELINE


def ensemble_xgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for Ensemble XGBoost."""

    return {
        # Static parameters that are not tuned
        "objective": trial.suggest_categorical("objective", ["binary:logistic"]),
        "tree_method": trial.suggest_categorical("tree_method", ["hist"]),
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        # Hyperparameters to be tuned by Optuna
        "n_estimators": trial.suggest_int("n_estimators", 50, 1_000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 1.0, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.01, 100.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 100.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
