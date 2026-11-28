"""Expose prediction and hyperparameter tuning commands for booking classifiers."""

from cyclopts import App

from lakeside.predict import run_predict
from lakeside.tune import run_tune
from lakeside.types import ModelType

app = App()


@app.default
def predict(
    *,
    model: ModelType = "xgb",
    use_best_params: bool = True,
):
    """Fit the selected booking classifier and write its submission predictions."""
    run_predict(
        model=model,
        use_best_params=use_best_params,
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
