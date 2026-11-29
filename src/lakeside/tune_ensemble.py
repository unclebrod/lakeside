import json
import logging
from dataclasses import dataclass
from functools import partial

import optuna
import optuna.visualization as vis
import polars as pl
from optuna.samplers import TPESampler
from sklearn.metrics import accuracy_score

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_ensemble_frame
from lakeside.models.ensemble_lr import ensemble_lr_params
from lakeside.models.ensemble_lr_poly import ensemble_lr_poly_params
from lakeside.models.ensemble_mean import ensemble_mean_params
from lakeside.models.ensemble_voting import ensemble_voting_params
from lakeside.models.ensemble_xgb import ensemble_xgb_params
from lakeside.models.registry import ENSEMBLE_TRAINER_MAP, MODEL_TRAINER_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.trial import TuneConfig, save_best_oof
from lakeside.types import EnsembleModelType

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True)
class EnsembleSplit:
    train: pl.DataFrame
    test: pl.DataFrame


ENSEMBLE_TUNE_CONFIG_MAP: dict[EnsembleModelType, TuneConfig] = {
    "ensemble_lr": TuneConfig(
        # best tuned loss - 0.8261222681630243
        include_val=False,
        params_func=ensemble_lr_params,
        optuna_n_jobs=1,
    ),
    "ensemble_lr_poly": TuneConfig(
        # best tuned loss - 0.8256792675723568
        include_val=False,
        params_func=ensemble_lr_poly_params,
        optuna_n_jobs=1,
    ),
    "ensemble_mean": TuneConfig(
        # best tuned loss - 0.8128322504430006
        include_val=False,
        params_func=ensemble_mean_params,
        optuna_n_jobs=1,
    ),
    "ensemble_xgb": TuneConfig(
        # best tuned loss - 0.8265652687536916
        include_val=False,
        params_func=ensemble_xgb_params,
        optuna_n_jobs=1,
    ),
    "ensemble_voting": TuneConfig(
        # best tuned loss - 0.8174837566450088
        include_val=False,
        params_func=ensemble_voting_params,
        optuna_n_jobs=1,
    ),
}


def run_tune_ensemble(
    *,
    model: EnsembleModelType,
    n_trials: int,
    seed: int,
    study_name: str | None = None,
    run_name: str = "oof_v1",
    load_if_exists: bool = True,
    show_plots: bool = True,
):
    """Run the ensemble of OOF predictions."""
    if study_name is not None and model not in study_name:
        raise ValueError(f"Study name '{study_name}' must include the model name '{model}'")

    load_frame = partial(
        load_ensemble_frame,
        run_name=run_name,
        model_trainer_map=MODEL_TRAINER_MAP,
    )
    ensemble_splits = [
        EnsembleSplit(
            train=load_frame(outer_fold=outer_fold, role="train"),
            test=load_frame(outer_fold=outer_fold, role="test"),
        )
        for outer_fold in range(5)
    ]
    tune_config = ENSEMBLE_TUNE_CONFIG_MAP[model]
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
            ensemble_splits=ensemble_splits,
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
    # best_threshold = study.best_params.pop("threshold")
    with (study_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)
    # with (study_dir / "best_threshold.json").open("w", encoding="utf-8") as f:
    #     json.dump({"threshold": best_threshold}, f, indent=4)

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
    model: EnsembleModelType,
    ensemble_splits: list[EnsembleSplit],
    seed: int,
    out_of_fold_dict: dict[int, pl.DataFrame],
) -> float:
    """Objective function for Optuna to optimize the ensemble accuracy."""
    tune_config = ENSEMBLE_TUNE_CONFIG_MAP[model]
    trial_params = tune_config.params_func(trial, seed)
    # threshold = trial.suggest_float("threshold", 0.25, 0.75)

    fold_outputs: list[pl.DataFrame] = []
    for fold, split in enumerate(ensemble_splits):
        trainer = ENSEMBLE_TRAINER_MAP[model](use_best_params=False).set_params(trial_params)

        X_train = split.train.drop(TARGET_COLUMN)
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.drop(TARGET_COLUMN)
        y_test = split.test[TARGET_COLUMN]

        trainer.fit(X_train, y_train)

        probabilities = trainer.predict_proba(X_test)[:, 1]
        predictions = (probabilities > 0.5).astype(int)  # consider threshold tuning

        fold_outputs.append(
            pl.DataFrame(
                X_test.select(ID_COLUMN).with_columns(
                    Fold=pl.lit(fold),
                    Canceled=pl.Series(y_test),
                    Prediction=pl.Series(predictions),
                    Probability=pl.Series(probabilities),
                )
            )
        )

    # Keep results in our out of fold frame dictionary
    results = pl.concat(fold_outputs)
    out_of_fold_dict[trial.number] = results

    return accuracy_score(
        y_true=results[TARGET_COLUMN],
        y_pred=results["Prediction"],
    )
