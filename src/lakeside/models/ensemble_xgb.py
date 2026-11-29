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
    model_version: ClassVar[str] = "ensemble_xgb_v3"
    pipeline_template: ClassVar[Pipeline] = ENSEMBLE_XGB_PIPELINE


def ensemble_xgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for Ensemble XGBoost."""
    tree_method = trial.suggest_categorical("tree_method", ["hist", "approx", "exact"])
    params: dict[str, Any] = {
        # Static parameters that are not tuned
        "objective": trial.suggest_categorical("objective", ["binary:logistic"]),
        "tree_method": tree_method,
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        "booster": trial.suggest_categorical("booster", ["gbtree"]),
        "device": trial.suggest_categorical("device", ["cpu"]),
        "eval_metric": trial.suggest_categorical("eval_metric", ["logloss"]),
        # Hyperparameters to be tuned by Optuna
        "n_estimators": trial.suggest_int("n_estimators", 10, 500, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 1.0, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.01, 500.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 100.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.1, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.1, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 10.0),
    }
    if tree_method != "exact":
        params["max_bin"] = trial.suggest_categorical("max_bin", [32, 64, 128, 256, 512, 1024])
        params["grow_policy"] = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
        params["colsample_bynode"] = trial.suggest_float("colsample_bynode", 0.1, 1.0)

        if params["grow_policy"] == "lossguide":
            params["max_leaves"] = trial.suggest_int("max_leaves", 1, 100, log=True)

    if tree_method == "hist":
        params["sampling_method"] = trial.suggest_categorical("sampling_method", ["uniform", "gradient_based"])

    return params
