"""tune.py"""

import json
from collections.abc import Callable, Generator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import optuna
import optuna.visualization as vis
import polars as pl
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import BaseTrial, FrozenTrial
from sklearn import config_context
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.engineer import extract_booking_id_parts
from lakeside.loading import load_train
from lakeside.models.common import MODEL_PIPELINE_MAP, ModelType
from lakeside.models.lgbm import LGBM_CATEGORICAL_COLUMNS
from lakeside.paths import OUTPUT_DIR


@dataclass(slots=True, kw_only=True)
class TuneConfig:
    include_val: bool
    params_func: Callable[[BaseTrial, int], dict[str, Any]]
    tune_version: str
    optuna_n_jobs: int


@dataclass(slots=True, kw_only=True)
class Split[T]:
    train: T
    test: T
    val: T | None = None


@dataclass(slots=True, kw_only=True)
class TrainTestValSplit:
    fold: int
    X: Split[pl.DataFrame]
    y: Split[pl.Series]


def generate_train_test_val_split(
    *,
    frame: pl.DataFrame,
    seed: int,
    include_val: bool = True,
    group_column: str = "BookingReservation",
) -> Generator[TrainTestValSplit]:
    X = frame.drop(TARGET_COLUMN)
    y = frame[TARGET_COLUMN]

    # Outer split gives us broad train/test splits
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    # This is roughly an 80/20 split - we'll split dev again to get a validation set
    for fold, (dev_index, test_index) in enumerate(outer_cv.split(X, y, groups=X[group_column])):
        X_dev, X_test = X.gather(dev_index), X.gather(test_index)
        y_dev, y_test = y.gather(dev_index), y.gather(test_index)

        if not include_val:
            yield TrainTestValSplit(
                fold=fold,
                X=Split(train=X_dev, test=X_test, val=None),
                y=Split(train=y_dev, test=y_test, val=None),
            )
            continue

        # Then, we split the training set further for validation within the fold
        # Using about 1/8 of the dev set gives us something like a 70/10/20 split for train/val/test
        inner_cv = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + fold + 1)
        train_index, val_index = next(inner_cv.split(X_dev, y_dev, groups=X_dev[group_column]))

        X_train, X_val = X_dev.gather(train_index), X_dev.gather(val_index)
        y_train, y_val = y_dev.gather(train_index), y_dev.gather(val_index)

        yield TrainTestValSplit(
            fold=fold,
            X=Split(train=X_train, test=X_test, val=X_val),
            y=Split(train=y_train, test=y_test, val=y_val),
        )


def fit_mlp_with_validation(
    pipeline: Pipeline,
    split: TrainTestValSplit,
    *,
    max_epochs: int = 1_000,
    patience: int = 30,
    min_delta: float = 1e-4,
) -> tuple[Pipeline, int]:
    if split.X.val is None or split.y.val is None:
        raise ValueError("Validation features and targets are required for MLP early stopping")

    preprocessor = pipeline[:-1]
    estimator = pipeline.named_steps["model"]

    X_train = preprocessor.fit_transform(split.X.train, split.y.train)
    X_val = preprocessor.transform(split.X.val)

    y_train = split.y.train.to_numpy()
    y_val = split.y.val.to_numpy()
    classes = np.unique(y_train)

    best_loss = float("inf")
    patience_reference = float("inf")
    best_estimator = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, max_epochs + 1):
        estimator.partial_fit(
            X_train,
            y_train,
            classes=classes,
        )

        probabilities = estimator.predict_proba(X_val)
        val_loss = log_loss(
            y_val,
            probabilities,
            labels=estimator.classes_,
        )

        if not np.isfinite(val_loss):
            raise ValueError("Non-finite MLP validation loss")

        # Preserve the actual best model, including small improvements.
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_estimator = deepcopy(estimator)

        # Reset patience only after a meaningful improvement.
        if val_loss < patience_reference - min_delta:
            patience_reference = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    pipeline.set_params(model=best_estimator)
    return pipeline, best_epoch


def xgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "n_estimators": 10_000,
        "early_stopping_rounds": 100,
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "objective": trial.suggest_categorical("objective", ["binary:logistic"]),
        "tree_method": trial.suggest_categorical("tree_method", ["hist"]),
        "enable_categorical": trial.suggest_categorical("enable_categorical", [True]),
        "eval_metric": ["error", "logloss"],  # records both, but will stop on log loss
        # Hyperparameters to be tuned by Optuna
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "subsample": trial.suggest_float("subsample", 0.8, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.8, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [96, 128, 160]),
        "max_cat_to_onehot": trial.suggest_categorical("max_cat_to_onehot", [1, 4]),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.01, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.5, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 0.1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100.0, log=True),
    }


def lr_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        # Hyperparameters to be tuned by Optuna
        "C": trial.suggest_float("C", 1e-4, 100, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
    }


def knn_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    _ = seed
    return {
        # Static parameters that are not tuned
        "metric": trial.suggest_categorical("metric", ["minkowski"]),
        # Hyperparameters to be tuned by Optuna
        "n_neighbors": trial.suggest_int("n_neighbors", 1, 1_000, log=True),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "algorithm": trial.suggest_categorical("algorithm", ["ball_tree", "kd_tree", "brute"]),
        "p": trial.suggest_categorical("p", [1, 1.5, 2, 3]),
    }


def rf_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_estimators": trial.suggest_categorical("n_estimators", [1_000]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        # Hyperparameters to be tuned by Optuna
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
        "max_depth": trial.suggest_categorical("max_depth", [8, 12, 20, 30, 50]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
        "min_samples_split": trial.suggest_int("min_samples_split", 10, 100, log=True),
        "max_features": trial.suggest_categorical("max_features", [None, 0.2, 0.5, 0.8, 1.0]),
        "max_samples": trial.suggest_float("max_samples", 0.7, 1.0),
    }


def hgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "loss": trial.suggest_categorical("loss", ["log_loss"]),
        "categorical_features": trial.suggest_categorical("categorical_features", ["from_dtype"]),
        "early_stopping": trial.suggest_categorical("early_stopping", [True]),
        "scoring": trial.suggest_categorical("scoring", ["loss"]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "n_iter_no_change": trial.suggest_categorical("n_iter_no_change", [100]),
        "tol": trial.suggest_categorical("tol", [1e-7]),
        "max_depth": trial.suggest_categorical("max_depth", [None]),
        # Hyperparameters to be tuned by Optuna
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 3, 20, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1.0, 100.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.8, 1.0),
        "max_bins": trial.suggest_categorical("max_bins", [128, 255]),
    }


def extra_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        "n_estimators": trial.suggest_categorical("n_estimators", [1_000]),
        "bootstrap": trial.suggest_categorical("bootstrap", [False]),
        # Hyperparameters to be tuned by Optuna
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "criterion": trial.suggest_categorical("criterion", ["log_loss"]),
        "max_depth": trial.suggest_categorical("max_depth", [None, 5, 8, 12, 20, 30]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 75, log=True),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10, log=True),
        "max_features": trial.suggest_categorical("max_features", [None, 0.5, 0.8, 1.0]),
    }


def lr_trees_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Random trees embedding parameters
        "embedding__random_state": trial.suggest_categorical("embedding__random_state", [seed]),
        "embedding__n_jobs": trial.suggest_categorical("embedding__n_jobs", [-1]),
        "embedding__sparse_output": trial.suggest_categorical("embedding__sparse_output", [True]),
        "embedding__n_estimators": trial.suggest_categorical("embedding__n_estimators", [200, 300, 400, 500, 1000]),
        "embedding__max_depth": trial.suggest_int("embedding__max_depth", 2, 6),
        "embedding__min_samples_leaf": trial.suggest_int("embedding__min_samples_leaf", 5, 50, log=True),
        # Logistic regression parameters
        "solver": trial.suggest_categorical("solver", ["lbfgs"]),
        "l1_ratio": trial.suggest_categorical("l1_ratio", [0.0]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "C": trial.suggest_float("C", 1e-4, 50, log=True),
    }


def mlp_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    n_layers = trial.suggest_int("n_layers", 1, 3)
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["adam"]),
        "early_stopping": trial.suggest_categorical("early_stopping", [False]),
        "shuffle": trial.suggest_categorical("shuffle", [True]),
        "random_state": trial.suggest_categorical("random_state", [seed]),
        # Hyperparameters to be tuned by Optuna
        "hidden_layer_sizes": tuple(
            trial.suggest_categorical(f"units_layer_{i}", [32, 64, 128]) for i in range(n_layers)
        ),
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
        "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    }


def qda_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    _ = seed
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["svd"]),
        "shrinkage": trial.suggest_categorical("shrinkage", [None]),
        "priors": trial.suggest_categorical("priors", [None]),
        "store_covariance": trial.suggest_categorical("store_covariance", [False]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        # Hyperparameters to be tuned by Optuna
        "reg_param": trial.suggest_float("reg_param", 0.0, 1.0),
    }


def lda_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    _ = seed
    shrinkage_choices: list[str | float | None] = [None, "auto"]
    shrinkage_choices.extend(np.linspace(0.0, 1.0, 50).tolist())
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["lsqr"]),
        "priors": trial.suggest_categorical("priors", [None]),
        "n_components": trial.suggest_categorical("n_components", [None]),
        "store_covariance": trial.suggest_categorical("store_covariance", [False]),
        # Hyperparameters to be tuned by Optuna
        "shrinkage": trial.suggest_categorical("shrinkage", shrinkage_choices),
    }


def nb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    _ = seed
    return {
        # Static parameters that are not tuned
        "priors": trial.suggest_categorical("priors", [None]),
        # Hyperparameters to be tuned by Optuna
        "var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1.0, log=True),
    }


def ada_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # AdaBoostClassifier parameters
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_estimators": trial.suggest_int("n_estimators", 50, 5_000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.0001, 10.0, log=True),
        # DecisionTreeClassifier parameters within the AdaBoost pipeline estimator
        "model__estimator__max_depth": trial.suggest_int("model__estimator__max_depth", 1, 5),
        "model__estimator__min_samples_leaf": trial.suggest_int("model__estimator__min_samples_leaf", 1, 50, log=True),
        "model__estimator__criterion": trial.suggest_categorical("model__estimator__criterion", ["gini", "log_loss"]),
        "model__estimator__min_samples_split": trial.suggest_int(
            "model__estimator__min_samples_split", 2, 50, log=True
        ),
    }


def cat_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_seed": trial.suggest_categorical("random_seed", [seed]),
        "task_type": trial.suggest_categorical("task_type", ["CPU"]),
        "loss_function": trial.suggest_categorical("loss_function", ["Logloss"]),
        "eval_metric": trial.suggest_categorical("eval_metric", ["Logloss"]),
        "grow_policy": trial.suggest_categorical("grow_policy", ["SymmetricTree"]),
        "iterations": trial.suggest_categorical("iterations", [10_000]),
        "early_stopping_rounds": trial.suggest_categorical("early_stopping_rounds", [100]),
        "use_best_model": trial.suggest_categorical("use_best_model", [True]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian"]),
        "thread_count": trial.suggest_categorical("thread_count", [-1]),
        "allow_writing_files": trial.suggest_categorical("allow_writing_files", [False]),
        "verbose": trial.suggest_categorical("verbose", [False]),
        # Hyperparameters to be tuned by Optuna
        "depth": trial.suggest_int("depth", 2, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.0001, 1.0, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
        "rsm": trial.suggest_float("rsm", 0.5, 1.0),
        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 4, 8, 16]),
    }


def lgbm_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "objective": trial.suggest_categorical("objective", ["binary"]),
        "boosting_type": trial.suggest_categorical("boosting_type", ["gbdt"]),
        "metric": trial.suggest_categorical("metric", ["binary_logloss"]),
        "n_estimators": trial.suggest_categorical("n_estimators", [10_000]),
        "early_stopping_round": trial.suggest_categorical("early_stopping_round", [100]),
        "first_metric_only": trial.suggest_categorical("first_metric_only", [True]),
        "max_depth": trial.suggest_categorical("max_depth", [-1]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        "verbosity": trial.suggest_categorical("verbosity", [-1]),
        "zero_as_missing": trial.suggest_categorical("zero_as_missing", [False]),
        "subsample_freq": trial.suggest_categorical("subsample_freq", [1]),
        # Hyperparameters to be tuned by Optuna
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 3, 50, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 25, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255]),
        "cat_smooth": trial.suggest_float("cat_smooth", 1e-8, 1.0, log=True),
        "cat_l2": trial.suggest_float("cat_l2", 1e-6, 10.0, log=True),
    }


def lr_spline_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Logistic regression
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.5, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        # Spline representation
        "preprocess__spline__basis__n_knots": trial.suggest_int("preprocess__spline__basis__n_knots", 3, 12),
        "preprocess__spline__basis__degree": trial.suggest_int("preprocess__spline__basis__degree", 2, 6),
        "preprocess__spline__basis__knots": trial.suggest_categorical("preprocess__spline__basis__knots", ["quantile"]),
        "preprocess__spline__basis__include_bias": trial.suggest_categorical(
            "preprocess__spline__basis__include_bias", [False]
        ),
        "preprocess__spline__basis__extrapolation": trial.suggest_categorical(
            "preprocess__spline__basis__extrapolation",
            ["constant", "linear"],
        ),
    }


def lr_rbf_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static kernel configuration
        "kernel__kernel": trial.suggest_categorical("kernel__kernel", ["rbf"]),
        "kernel__random_state": trial.suggest_categorical("kernel__random_state", [seed]),
        "kernel__n_jobs": trial.suggest_categorical("kernel__n_jobs", [-1]),
        # Tuned kernel parameters
        "kernel__n_components": trial.suggest_int("kernel__n_components", 500, 1000),
        "kernel__gamma": trial.suggest_float("kernel__gamma", 1e-4, 0.01, log=True),
        # Static logistic configuration
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        # Tuned logistic regularization
        "C": trial.suggest_float("C", 1.0, 1e4, log=True),
    }


def lr_poly_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static logistic parameters
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        # Logistic regularization
        "C": trial.suggest_float("C", 1e-6, 1e3, log=True),
        # Polynomial representation
        "preprocess__numeric__poly__degree": trial.suggest_int("preprocess__numeric__poly__degree", 2, 4),
        "preprocess__numeric__poly__interaction_only": trial.suggest_categorical(
            "preprocess__numeric__poly__interaction_only",
            [True, False],
        ),
        "preprocess__numeric__poly__include_bias": trial.suggest_categorical(
            "preprocess__numeric__poly__include_bias", [False]
        ),
    }


def lr_power_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        # Hyperparameters to be tuned by Optuna
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        # Power transformation parameters
        "preprocess__numeric__power__method": trial.suggest_categorical(
            "preprocess__numeric__power__method", ["yeo-johnson"]
        ),
        "preprocess__numeric__power__standardize": trial.suggest_categorical(
            "preprocess__numeric__power__standardize", [True]
        ),
    }


def knn_power_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    _ = seed
    return {
        # Static parameters that are not tuned
        "metric": trial.suggest_categorical("metric", ["minkowski"]),
        # Hyperparameters to be tuned by Optuna
        "n_neighbors": trial.suggest_int("n_neighbors", 1, 1_000, log=True),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "algorithm": trial.suggest_categorical("algorithm", ["ball_tree", "kd_tree", "brute"]),
        "p": trial.suggest_categorical("p", [1, 1.5, 2, 3]),
        # Power transformation parameters
        "preprocess__numeric__power__method": trial.suggest_categorical(
            "preprocess__numeric__power__method", ["yeo-johnson"]
        ),
        "preprocess__numeric__power__standardize": trial.suggest_categorical(
            "preprocess__numeric__power__standardize", [True]
        ),
    }


TUNE_CONFIG_MAP: dict[ModelType, TuneConfig] = {
    "xgb": TuneConfig(
        include_val=True,
        params_func=xgb_params,
        tune_version="xgb_v2",
        optuna_n_jobs=-1,
    ),
    "lr": TuneConfig(
        include_val=False,
        params_func=lr_params,
        tune_version="lr_v1",
        optuna_n_jobs=-1,
    ),
    "knn": TuneConfig(
        include_val=False,
        params_func=knn_params,
        tune_version="knn_v1",
        optuna_n_jobs=-1,
    ),
    "rf": TuneConfig(
        include_val=False,
        params_func=rf_params,
        tune_version="rf_v1",
        optuna_n_jobs=1,
    ),
    "hgb": TuneConfig(
        include_val=True,
        params_func=hgb_params,
        tune_version="hgb_v1",
        optuna_n_jobs=-1,
    ),
    "extra": TuneConfig(
        include_val=False,
        params_func=extra_params,
        tune_version="extra_v1",
        optuna_n_jobs=1,
    ),
    "lr_trees": TuneConfig(
        include_val=False,
        params_func=lr_trees_params,
        tune_version="lr_trees_v2",
        optuna_n_jobs=1,
    ),
    "mlp": TuneConfig(
        include_val=True,
        params_func=mlp_params,
        tune_version="mlp_v1",
        optuna_n_jobs=-1,
    ),
    "qda": TuneConfig(
        include_val=False,
        params_func=qda_params,
        tune_version="qda_v1",
        optuna_n_jobs=-1,
    ),
    "lda": TuneConfig(
        include_val=False,
        params_func=lda_params,
        tune_version="lda_v1",
        optuna_n_jobs=-1,
    ),
    "nb": TuneConfig(
        include_val=False,
        params_func=nb_params,
        tune_version="nb_v2",
        optuna_n_jobs=-1,
    ),
    "ada": TuneConfig(
        include_val=False,
        params_func=ada_params,
        tune_version="ada_v1",
        optuna_n_jobs=-1,
    ),
    "cat": TuneConfig(
        include_val=True,
        params_func=cat_params,
        tune_version="cat_v1",
        optuna_n_jobs=1,
    ),
    "lgbm": TuneConfig(
        include_val=True,
        params_func=lgbm_params,
        tune_version="lgbm_v3",
        optuna_n_jobs=1,
    ),
    "lr_spline": TuneConfig(
        include_val=False,
        params_func=lr_spline_params,
        tune_version="lr_spline_v1",
        optuna_n_jobs=-1,
    ),
    "lr_rbf": TuneConfig(
        include_val=False,
        params_func=lr_rbf_params,
        tune_version="lr_rbf_v3",
        optuna_n_jobs=1,
    ),
    "lr_poly": TuneConfig(
        include_val=False,
        params_func=lr_poly_params,
        tune_version="lr_poly_v2",
        optuna_n_jobs=1,
    ),
    "lr_power": TuneConfig(
        include_val=False,
        params_func=lr_power_params,
        tune_version="lr_power_v1",
        optuna_n_jobs=-1,
    ),
    "knn_power": TuneConfig(
        include_val=False,
        params_func=knn_power_params,
        tune_version="knn_power_v1",
        optuna_n_jobs=-1,
    ),
}


def run_tune(
    *,
    model: ModelType = "xgb",
    seed: int,
    n_trials: int,
    study_name: str | None = None,
    load_if_exists: bool = True,
):
    if study_name is not None and model not in study_name:
        raise ValueError(f"Study name '{study_name}' must include the model name '{model}'")

    frame = load_train().pipe(extract_booking_id_parts)
    tune_config = TUNE_CONFIG_MAP[model]
    out_of_fold_dict: dict[int, pl.DataFrame] = {}

    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        direction="maximize",  # metric is accuracy
        study_name=study_name,
        sampler=TPESampler(seed=seed),
        pruner=MedianPruner(),
        storage=f"sqlite:///{save_dir / 'study.sqlite3'}",
        load_if_exists=load_if_exists,
    )

    study_dir = save_dir / study.study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    study.optimize(
        lambda trial: objective(
            trial=trial,
            model=model,
            frame=frame,
            seed=seed,
            out_of_fold_dict=out_of_fold_dict,
        ),
        callbacks=[
            lambda study, trial: save_best_oof(
                study,
                trial,
                out_of_fold_dict=out_of_fold_dict,
                output_path=study_dir / "best_oof.parquet",
            )
        ],
        n_trials=n_trials,
        n_jobs=tune_config.optuna_n_jobs,
    )

    best_params = dict(study.best_params)
    best_trial = study.best_trial

    if model in ["xgb", "cat", "lgbm"]:
        n_estimators = best_trial.user_attrs.get("n_estimators", [])
        best_params.pop("early_stopping_round", None)
        best_params.pop("early_stopping_rounds", None)

        if model in ["xgb", "lgbm"]:
            best_params["n_estimators"] = int(median(n_estimators))
        else:
            best_params["iterations"] = int(median(n_estimators))
            best_params["use_best_model"] = False  # not needed in production

    if model in ["mlp"]:
        # Best params need to be reconstructed as they don't match expected args
        best_params = mlp_params(
            optuna.trial.FixedTrial(best_trial.params),
            seed,
        )
        best_epochs = best_trial.user_attrs.get("best_epochs", [])
        best_params["best_epoch"] = median(best_epochs)

    with (study_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    # Objective value over successive trials
    vis.plot_optimization_history(study).show()

    # Estimated importance of each hyperparameter
    vis.plot_param_importances(study).show()

    # Objective value vs. individual hyperparameters
    vis.plot_slice(study).show()

    # Empirical distribution function of a study
    vis.plot_edf(study).show()


def objective(
    trial: optuna.trial.Trial,
    model: ModelType,
    frame: pl.DataFrame,
    seed: int,
    out_of_fold_dict: dict[int, pl.DataFrame],
) -> float:
    tune_config = TUNE_CONFIG_MAP[model]
    trial_params = tune_config.params_func(trial, seed)

    n_estimators: list[int] = []
    best_epochs: list[int] = []
    fold_outputs: list[pl.DataFrame] = []

    for split in generate_train_test_val_split(
        frame=frame,
        seed=seed,
        include_val=tune_config.include_val,
    ):
        # Set up a fresh pipeline for this fold
        pipeline = clone(MODEL_PIPELINE_MAP[model]).set_params(
            **{f"model__{name}" if "__" not in name else name: value for name, value in trial_params.items()},
        )

        if tune_config.include_val:
            if split.X.val is None or split.y.val is None:
                raise ValueError("Validation features and targets are required when `include_val`=True")

            if model in ["xgb", "cat", "lgbm"]:
                # The model needs to be separated out in order to access the `eval_set`
                preprocessor = pipeline[:-1]  # everything except the final estimator
                estimator = pipeline.named_steps["model"]

                # Learn preprocessing exclusively from this fold's training data
                X_train_transformed = preprocessor.fit_transform(split.X.train, split.y.train)
                X_val_transformed = preprocessor.transform(split.X.val)

                fit_kwargs: dict[str, Any] = {}
                # Fit the model on the transformed training data and evaluate on the validation set
                if model == "xgb":
                    fit_kwargs["eval_set"] = [(X_val_transformed, split.y.val)]
                    fit_kwargs["verbose"] = False
                elif model == "cat":
                    fit_kwargs["eval_set"] = (X_val_transformed, split.y.val.to_numpy())
                    fit_kwargs["verbose"] = False
                else:
                    fit_kwargs["eval_X"] = X_val_transformed
                    fit_kwargs["eval_y"] = split.y.val
                    fit_kwargs["categorical_feature"] = (LGBM_CATEGORICAL_COLUMNS,)

                estimator.fit(
                    X_train_transformed,
                    split.y.train,
                    **fit_kwargs,
                )

            elif model == "mlp":
                # In this case, need custom logic for validation with epochs
                pipeline, best_epoch = fit_mlp_with_validation(
                    pipeline=pipeline,
                    split=split,
                )
                best_epochs.append(best_epoch)

            else:
                # Otherwise, we are assuming compatibility with the standard scikit-learn API
                with config_context(enable_metadata_routing=True):
                    pipeline = pipeline.set_params(transform_input=["X_val"])
                    pipeline.named_steps["model"].set_fit_request(
                        X_val=True,
                        y_val=True,
                    )
                    pipeline.fit(
                        split.X.train,
                        split.y.train,
                        X_val=split.X.val,
                        y_val=split.y.val,
                    )

        else:
            pipeline.fit(split.X.train, split.y.train)

        # Now, make predictions and store the results
        probabilities = pipeline.predict_proba(split.X.test)[:, 1]
        predictions = (probabilities > 0.5).astype(int)

        if model in ["xgb"]:
            n_estimators.append(estimator.best_iteration + 1)
        elif model in ["cat"]:
            n_estimators.append(estimator.get_best_iteration() + 1)
        elif model in ["lgbm"]:
            n_estimators.append(estimator.best_iteration_)

        fold_outputs.append(
            split.X.test.select(ID_COLUMN).with_columns(
                Fold=pl.lit(split.fold),
                Canceled=pl.Series(split.y.test),
                Prediction=pl.Series(predictions),
                Probability=pl.Series(probabilities),
            )
        )

    # Keep results in our out of fold frame dictionary
    out_of_fold_results = pl.concat(fold_outputs)
    out_of_fold_dict[trial.number] = out_of_fold_results

    trial.set_user_attr("n_estimators", n_estimators)
    trial.set_user_attr("best_epochs", best_epochs)

    return accuracy_score(out_of_fold_results[TARGET_COLUMN], out_of_fold_results["Prediction"])


def save_best_oof(
    study: optuna.study.Study,
    trial: FrozenTrial,
    *,
    out_of_fold_dict: dict[int, pl.DataFrame],
    output_path: Path,
):
    oof_frame = out_of_fold_dict.pop(trial.number, None)

    if oof_frame is None or trial.state != optuna.trial.TrialState.COMPLETE:
        return

    if trial.number == study.best_trial.number:
        oof_frame.with_columns(trial_number=pl.lit(trial.number)).write_parquet(output_path)
