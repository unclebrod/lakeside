"""Run Optuna studies, score grouped folds, and export best parameters and OOF predictions."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import optuna
import optuna.visualization as vis
import polars as pl
from optuna.samplers import TPESampler
from optuna.trial import BaseTrial, FrozenTrial
from sklearn.metrics import accuracy_score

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
from lakeside.models.lgbm import lgbm_params
from lakeside.models.lr import lr_params
from lakeside.models.lr_poly import lr_poly_params
from lakeside.models.lr_power import lr_power_params
from lakeside.models.lr_rbf import lr_rbf_params
from lakeside.models.lr_spline import lr_spline_params
from lakeside.models.lr_trees import lr_trees_params
from lakeside.models.mlp import mlp_params
from lakeside.models.nb import nb_params
from lakeside.models.qda import qda_params
from lakeside.models.registry import MODEL_TRAINER_MAP
from lakeside.models.rf import rf_params
from lakeside.models.xgb import xgb_params
from lakeside.paths import OUTPUT_DIR
from lakeside.splitting import generate_train_test_val_split
from lakeside.types import ModelType


@dataclass(slots=True, kw_only=True)
class TuneConfig:
    """Configure validation splitting, parameter suggestions, and Optuna trial concurrency for a model."""

    include_val: bool
    params_func: Callable[[BaseTrial, int], dict[str, Any]]
    optuna_n_jobs: int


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
    """Convert a completed trial into final-training parameters using its recorded iteration counts."""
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
    """Optimize grouped-fold accuracy and export the best parameters and OOF predictions, optionally showing plots."""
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

    best_params = prepare_best_params(
        model=model,
        best_trial=study.best_trial,
        seed=seed,
    )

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
    """Evaluate one trial across grouped folds and retain its OOF probabilities and fitted iteration counts."""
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
        trainer = MODEL_TRAINER_MAP[model](use_best_params=False).set_params(trial_params)

        if tune_config.include_val and (split.X.val is None or split.y.val is None):
            raise ValueError("Validation features and targets are required when `include_val`=True")

        trainer.fit(
            split.X.train,
            split.y.train,
            X_val=split.X.val,
            y_val=split.y.val,
        )

        # Now, make predictions and store the results
        probabilities = trainer.predict_proba(split.X.test)[:, 1]
        predictions = (probabilities > 0.5).astype(int)

        if trainer.n_estimators_ is not None:
            n_estimators.append(trainer.n_estimators_)
        if trainer.best_epoch_ is not None:
            best_epochs.append(trainer.best_epoch_)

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

    return accuracy_score(
        y_true=out_of_fold_results[TARGET_COLUMN],
        y_pred=out_of_fold_results["Prediction"],
    )


def save_best_oof(
    study: optuna.study.Study,
    trial: FrozenTrial,
    *,
    out_of_fold_dict: dict[int, pl.DataFrame],
    output_path: Path,
):
    """Remove a trial's pending predictions and save them if it is the study's completed best trial."""
    oof_frame = out_of_fold_dict.pop(trial.number, None)

    if oof_frame is None or trial.state != optuna.trial.TrialState.COMPLETE:
        return

    if trial.number == study.best_trial.number:
        oof_frame.with_columns(trial_number=pl.lit(trial.number)).write_parquet(output_path)
