"""Expose prediction, tuning, nested OOF generation, and notebook asset export commands."""

from typing import Annotated

from cyclopts import App, Parameter

from lakeside.export import run_export
from lakeside.predict import run_predict
from lakeside.predict_oof import run_predict_oof
from lakeside.tune import run_tune
from lakeside.tune_ensemble import run_tune_ensemble
from lakeside.types import EnsembleModelType, ModelType

app = App()


@app.default
def predict(
    *,
    model: ModelType = "xgb",
    use_best_params: bool = True,
    run_name: str = "oof_v1",
    save_inference: bool = True,
):
    """Fit the selected booking classifier and write its submission predictions."""
    run_predict(
        model=model,
        use_best_params=use_best_params,
        run_name=run_name,
        save_inference=save_inference,
    )


@app.command
def tune(
    *,
    model: ModelType = "xgb",
    seed: int = 42,
    n_trials: int = 100,
    study_name: str | None = None,
    load_if_exists: bool = True,
    show_plots: bool = True,
):
    """Run an Optuna study for the selected booking classifier."""
    run_tune(
        model=model,
        seed=seed,
        n_trials=n_trials,
        study_name=study_name,
        load_if_exists=load_if_exists,
        show_plots=show_plots,
    )


@app.command
def predict_oof(
    *,
    models: Annotated[list[ModelType] | None, Parameter(consume_multiple=True)] = None,
    seed: int = 42,
    run_name: str = "oof_v1",
    overwrite: bool = False,
) -> None:
    """Generate reusable nested OOF probabilities for the selected models or all registered models."""
    run_predict_oof(
        models=models,
        seed=seed,
        run_name=run_name,
        overwrite=overwrite,
    )


@app.command
def tune_ensemble(
    *,
    model: EnsembleModelType,
    study_name: str | None = None,
    n_trials: int = 100,
    seed: int = 42,
    run_name: str = "oof_v1",
    show_plots: bool = True,
) -> None:
    """Tune the ensemble on OOF predictions for the selected model."""
    run_tune_ensemble(
        model=model,
        study_name=study_name,
        n_trials=n_trials,
        seed=seed,
        run_name=run_name,
        show_plots=show_plots,
    )


@app.command
def export() -> None:
    """Prepare data, parameters, and plots for the published Marimo site."""
    run_export()
