"""Trial utilities for handling out-of-fold predictions."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna
import polars as pl
from optuna.trial import BaseTrial, FrozenTrial


@dataclass(slots=True, kw_only=True)
class TuneConfig:
    """Configure validation splitting, parameter suggestions, and Optuna trial concurrency for a model."""

    include_val: bool
    params_func: Callable[[BaseTrial, int], dict[str, Any]]
    optuna_n_jobs: int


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
