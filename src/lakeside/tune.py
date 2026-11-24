"""tune.py"""

import json
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import optuna
import optuna.visualization as vis
import polars as pl
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.engineer import extract_booking_id_parts
from lakeside.loading import load_train
from lakeside.models.common import MODEL_PIPELINE_MAP, ModelType
from lakeside.paths import OUTPUT_DIR


@dataclass(slots=True, kw_only=True)
class TuneConfig:
    include_val: bool
    params_func: Callable[[optuna.Trial, int], dict[str, Any]]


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


def xgb_params(trial: optuna.Trial, seed: int) -> dict[str, Any]:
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


def lr_params(trial: optuna.Trial, seed: int) -> dict[str, Any]:
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        # Hyperparameters to be tuned by Optuna
        "C": trial.suggest_float("C", 1e-4, 1e4, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


TUNE_CONFIG_MAP: dict[ModelType, TuneConfig] = {
    "xgb": TuneConfig(
        include_val=True,
        params_func=xgb_params,
    ),
    "lr": TuneConfig(
        include_val=False,
        params_func=lr_params,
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
    )

    best_params = dict(study.best_params)
    best_trial = study.best_trial

    if model in ["xgb"]:
        n_estimators = best_trial.user_attrs.get("n_estimators", [])
        best_params["n_estimators"] = median(n_estimators)

    with (study_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    # Objective value over successive trials
    vis.plot_optimization_history(study).show()

    # Estimated importance of each hyperparameter
    vis.plot_param_importances(study).show()

    # Objective value vs. individual hyperparameters
    vis.plot_slice(study).show()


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
    fold_outputs: list[pl.DataFrame] = []

    for split in generate_train_test_val_split(
        frame=frame,
        seed=seed,
        include_val=tune_config.include_val,
    ):
        # Set up a fresh pipeline for this fold
        pipeline = clone(MODEL_PIPELINE_MAP[model]).set_params(
            **{f"model__{name}": value for name, value in trial_params.items()},
        )

        if tune_config.include_val:
            # The model needs to be separated out in order to access the `eval_set`
            preprocessor = pipeline[:-1]  # everything except the final estimator
            estimator = pipeline.named_steps["model"]

            # Learn preprocessing exclusively from this fold's training data
            if split.X.val is None or split.y.val is None:
                raise ValueError("Early stopping requires validation features and targets")
            X_train_transformed = preprocessor.fit_transform(split.X.train, split.y.train)
            X_val_transformed = preprocessor.transform(split.X.val)

            # Fit the model on the transformed training data and evaluate on the validation set
            estimator.fit(
                X_train_transformed,
                split.y.train,
                eval_set=[(X_val_transformed, split.y.val)],
                verbose=False,
            )

        else:
            pipeline.fit(split.X.train, split.y.train)

        # Now, make predictions and store the results
        probabilities = pipeline.predict_proba(split.X.test)[:, 1]
        predictions = (probabilities > 0.5).astype(int)

        if model in ["xgb"]:
            n_estimators.append(pipeline.named_steps["model"].best_iteration + 1)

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

    if model in ["xgb"]:
        trial.set_user_attr("n_estimators", n_estimators)

    return accuracy_score(out_of_fold_results[TARGET_COLUMN], out_of_fold_results["Prediction"])


def save_best_oof(
    study: optuna.study.Study,
    trial: optuna.trial.FrozenTrial,
    *,
    out_of_fold_dict: dict[int, pl.DataFrame],
    output_path: Path,
):
    oof_frame = out_of_fold_dict.pop(trial.number, None)

    if oof_frame is None or trial.state != optuna.trial.TrialState.COMPLETE:
        return

    if trial.number == study.best_trial.number:
        oof_frame.with_columns(trial_number=pl.lit(trial.number)).write_parquet(output_path)
