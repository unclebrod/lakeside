"""Load competition training, test, and submission data as Polars frames."""

import logging

import polars as pl

from lakeside.paths import DATA_DIR, OUTPUT_DIR
from lakeside.trainer import Trainer
from lakeside.types import ModelType

logger = logging.getLogger(__name__)


def load_train() -> pl.DataFrame:
    """Read labeled booking data from train.csv into a Polars frame."""
    logger.info("Loading training data from train.csv")
    return pl.read_csv(DATA_DIR / "train.csv")


def load_test() -> pl.DataFrame:
    """Read unlabeled booking data from test.csv into a Polars frame."""
    logger.info("Loading test data from test.csv")
    return pl.read_csv(DATA_DIR / "test.csv")


def load_sample_submission() -> pl.DataFrame:
    """Read the competition submission template into a Polars frame."""
    logger.info("Loading sample submission from sample_submission.csv")
    return pl.read_csv(DATA_DIR / "sample_submission.csv")


def load_oof_predictions(
    *,
    run_name: str,
    model: ModelType,
    version: str,
    fold: int,
    role: str,
) -> pl.DataFrame:
    """Load OOF predictions for a specific model, fold, and role into a Polars frame."""
    logger.info(
        "Loading OOF predictions for run_name=%s, model=%s, version=%s, fold=%d, role=%s",
        run_name,
        model,
        version,
        fold,
        role,
    )
    return pl.read_parquet(OUTPUT_DIR / "oof" / run_name / model / version / f"outer_{fold}" / f"{role}.parquet")


def load_ensemble_frame(
    *,
    run_name: str,
    model_trainer_map: dict[ModelType, type[Trainer]],
    outer_fold: int,
    role: str,
) -> pl.DataFrame:
    """Read the ensemble frame for a specific outer fold and role into a Polars frame."""
    ensemble_frame: pl.DataFrame | None = None

    for model, trainer in model_trainer_map.items():
        oof_frame = load_oof_predictions(
            run_name=run_name,
            model=model,
            version=trainer.model_version,
            fold=outer_fold,
            role=role,
        ).rename({"Probability": model})

        if ensemble_frame is None:
            ensemble_frame = oof_frame

        else:
            ensemble_frame = ensemble_frame.join(
                oof_frame,
                on=["BookingId", "Fold", "Canceled"],
                how="left",
                validate="1:1",
                maintain_order="left",
            )

    if ensemble_frame is None:
        raise ValueError("No ensemble frames were loaded.")

    return ensemble_frame
