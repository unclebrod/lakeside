"""tune.py"""

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import optuna
import optuna.visualization as vis
import polars as pl
from optuna.samplers import TPESampler
from optuna.trial import BaseTrial, FrozenTrial
from sklearn import config_context
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.engineer import extract_booking_id_parts
from lakeside.loading import load_train
from lakeside.models.ada import ada_params
from lakeside.models.cat import cat_params
from lakeside.models.extra import extra_params
from lakeside.models.hgb import hgb_params
from lakeside.models.knn import knn_params
from lakeside.models.knn_power import knn_power_params
from lakeside.models.lda import lda_params
from lakeside.models.lgbm import LGBM_CATEGORICAL_COLUMNS, lgbm_params
from lakeside.models.lr import lr_params
from lakeside.models.lr_poly import lr_poly_params
from lakeside.models.lr_power import lr_power_params
from lakeside.models.lr_rbf import lr_rbf_params
from lakeside.models.lr_spline import lr_spline_params
from lakeside.models.lr_trees import lr_trees_params
from lakeside.models.mlp import mlp_params
from lakeside.models.nb import nb_params
from lakeside.models.qda import qda_params
from lakeside.models.registry import MODEL_PIPELINE_MAP
from lakeside.models.rf import rf_params
from lakeside.models.xgb import xgb_params
from lakeside.paths import OUTPUT_DIR
from lakeside.splitting import TrainTestValSplit, generate_train_test_val_split
from lakeside.types import ModelType


@dataclass(slots=True, kw_only=True)
class TuneConfig:
    include_val: bool
    params_func: Callable[[BaseTrial, int], dict[str, Any]]
    optuna_n_jobs: int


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


TUNE_CONFIG_MAP: dict[ModelType, TuneConfig] = {
    "ada": TuneConfig(
        include_val=False,
        params_func=ada_params,
        optuna_n_jobs=-1,
    ),
    "cat": TuneConfig(
        include_val=True,
        params_func=cat_params,
        optuna_n_jobs=1,
    ),
    "extra": TuneConfig(
        include_val=False,
        params_func=extra_params,
        optuna_n_jobs=1,
    ),
    "hgb": TuneConfig(
        include_val=True,
        params_func=hgb_params,
        optuna_n_jobs=-1,
    ),
    "knn": TuneConfig(
        include_val=False,
        params_func=knn_params,
        optuna_n_jobs=-1,
    ),
    "knn_power": TuneConfig(
        include_val=False,
        params_func=knn_power_params,
        optuna_n_jobs=-1,
    ),
    "lda": TuneConfig(
        include_val=False,
        params_func=lda_params,
        optuna_n_jobs=-1,
    ),
    "lgbm": TuneConfig(
        include_val=True,
        params_func=lgbm_params,
        optuna_n_jobs=1,
    ),
    "lr": TuneConfig(
        include_val=False,
        params_func=lr_params,
        optuna_n_jobs=-1,
    ),
    "lr_poly": TuneConfig(
        include_val=False,
        params_func=lr_poly_params,
        optuna_n_jobs=1,
    ),
    "lr_power": TuneConfig(
        include_val=False,
        params_func=lr_power_params,
        optuna_n_jobs=-1,
    ),
    "lr_rbf": TuneConfig(
        include_val=False,
        params_func=lr_rbf_params,
        optuna_n_jobs=1,
    ),
    "lr_spline": TuneConfig(
        include_val=False,
        params_func=lr_spline_params,
        optuna_n_jobs=-1,
    ),
    "lr_trees": TuneConfig(
        include_val=False,
        params_func=lr_trees_params,
        optuna_n_jobs=1,
    ),
    "mlp": TuneConfig(
        include_val=True,
        params_func=mlp_params,
        optuna_n_jobs=-1,
    ),
    "nb": TuneConfig(
        include_val=False,
        params_func=nb_params,
        optuna_n_jobs=-1,
    ),
    "qda": TuneConfig(
        include_val=False,
        params_func=qda_params,
        optuna_n_jobs=-1,
    ),
    "rf": TuneConfig(
        include_val=False,
        params_func=rf_params,
        optuna_n_jobs=1,
    ),
    "xgb": TuneConfig(
        include_val=True,
        params_func=xgb_params,
        optuna_n_jobs=-1,
    ),
}


def prepare_best_params(model: ModelType, best_trial: FrozenTrial, seed: int) -> dict[str, Any]:
    """Convert a completed trial into parameters for final training."""
    best_params = dict(best_trial.params)

    if model in ["xgb", "cat", "lgbm", "hgb"]:
        n_estimators = best_trial.user_attrs.get("n_estimators", [])
        if not n_estimators:
            raise ValueError(f"Missing n_estimators counts for {model} trial {best_trial.number}")
        best_params.pop("early_stopping_round", None)
        best_params.pop("early_stopping_rounds", None)

        if model in ["xgb", "lgbm"]:
            best_params["n_estimators"] = int(median(n_estimators))
        elif model == "hgb":
            best_params["max_iter"] = int(median(n_estimators))
            # Without explicit validation data, sklearn creates an internal split rather than ignoring early stopping.
            best_params["early_stopping"] = False
        else:
            best_params["iterations"] = int(median(n_estimators))
            best_params["use_best_model"] = False  # not needed in production

    if model == "mlp":
        # Best params need to be reconstructed as they don't match expected args
        best_params = mlp_params(
            optuna.trial.FixedTrial(best_trial.params),
            seed,
        )
        best_epochs = best_trial.user_attrs.get("best_epochs", [])
        if not best_epochs:
            raise ValueError(f"Missing best_epochs counts for mlp trial {best_trial.number}")
        best_params["best_epoch"] = median(best_epochs)

    return best_params


def run_tune(
    *,
    model: ModelType = "xgb",
    seed: int,
    n_trials: int,
    study_name: str | None = None,
    load_if_exists: bool = True,
    show_plots: bool = True,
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

    best_params = prepare_best_params(model, study.best_trial, seed)

    with (study_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    if show_plots:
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

        if model == "xgb":
            n_estimators.append(estimator.best_iteration + 1)
        elif model == "cat":
            n_estimators.append(estimator.get_best_iteration() + 1)
        elif model == "lgbm":
            n_estimators.append(estimator.best_iteration_)
        elif model == "hgb":
            n_estimators.append(pipeline.named_steps["model"].n_iter_)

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
