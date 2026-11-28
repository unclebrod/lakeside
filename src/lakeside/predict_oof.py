"""Generate reusable nested OOF probabilities for evaluating booking ensembles."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.engineer import extract_booking_id_parts
from lakeside.loading import load_train
from lakeside.models.registry import MODEL_TRAINER_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.splitting import generate_train_test_val_split
from lakeside.trainer import Trainer
from lakeside.types import ModelType

logger = logging.getLogger(__name__)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_parquet(path: Path, frame: pl.DataFrame) -> None:
    temporary = path.with_suffix(".parquet.tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def _validate_fixed_budget(trainer: Trainer) -> None:
    params = trainer.pipeline.named_steps["model"].get_params()
    for name in ("early_stopping_round", "early_stopping_rounds", "early_stopping", "use_best_model"):
        if params.get(name) not in (None, False, 0):
            raise ValueError(
                f"{trainer.model_name} requires validation through {name}; export fixed-budget parameters first"
            )


def _validate_predictions(frame: pl.DataFrame, expected: pl.DataFrame) -> None:
    if frame.columns != [ID_COLUMN, "Fold", TARGET_COLUMN, "Probability"]:
        raise ValueError("Unexpected prediction columns")
    if not frame.select(expected.columns).equals(expected):
        raise ValueError("Prediction booking IDs, row order, folds, or targets do not match")
    probabilities = frame["Probability"]
    if not probabilities.dtype.is_float() or probabilities.null_count():
        raise ValueError("Probabilities must be non-null floating-point values")
    if not (probabilities.is_finite() & probabilities.is_between(0.0, 1.0)).all():
        raise ValueError("Probabilities must be finite values between zero and one")


def _predict_partition(
    *,
    trainer_class: type[Trainer],
    params: dict[str, Any],
    train: pl.DataFrame,
    test: pl.DataFrame,
) -> pl.DataFrame:
    trainer = trainer_class(use_best_params=False).set_params(params)
    trainer.fit(train.drop("Fold", TARGET_COLUMN), train[TARGET_COLUMN])
    probabilities = trainer.predict_proba(test.drop("Fold", TARGET_COLUMN))

    if probabilities.shape != (test.height, 2):
        raise ValueError(f"Expected two class probabilities per booking from {trainer.model_name}")

    classes = trainer.pipeline.named_steps["model"].classes_
    positive_indices = np.flatnonzero(np.asarray(classes) == 1)

    if len(positive_indices) != 1:
        raise ValueError(f"Positive class 1 is missing from {trainer.model_name}")

    expected = test.select(ID_COLUMN, "Fold", TARGET_COLUMN)
    result = expected.with_columns(pl.Series("Probability", probabilities[:, positive_indices[0]]))
    _validate_predictions(result, expected)
    return result


def run_predict_oof(
    *,
    models: list[ModelType] | None = None,
    seed: int = 42,
    run_name: str = "oof_v1",
    overwrite: bool = False,
) -> None:
    """Save nested grouped OOF probabilities, resuming matching completed outer-fold pairs."""
    selected_models = list(MODEL_TRAINER_MAP) if models is None else list(dict.fromkeys(models))

    if not selected_models:
        raise ValueError("Select at least one model")

    for model in selected_models:
        if model not in MODEL_TRAINER_MAP:
            raise ValueError(f"Unknown model: {model}")

    if not run_name.strip() or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("run_name must be a single directory name")

    # Snapshot and validate every selected configuration before any model is fitted.
    parameters: dict[ModelType, dict[str, Any]] = {}
    for model in selected_models:
        trainer = MODEL_TRAINER_MAP[model](use_best_params=False)
        params = trainer.load_best_params()

        if params is None:
            raise ValueError(f"Missing saved parameters for {model}/{trainer.model_version}")

        trainer.set_params(params)
        _validate_fixed_budget(trainer)
        parameters[model] = params

    train_frame = load_train()

    if train_frame[ID_COLUMN].null_count() or train_frame[ID_COLUMN].n_unique() != train_frame.height:
        raise ValueError("Training BookingId values must be non-null and unique")
    if train_frame[TARGET_COLUMN].null_count() or set(train_frame[TARGET_COLUMN].to_list()) != {0, 1}:
        raise ValueError("Training targets must contain both classes 0 and 1 without nulls")

    metadata = {
        "seed": seed,
        "n_splits": 5,
        "group_column": "BookingReservation",
        "train_fingerprint": hashlib.sha256(train_frame.serialize()).hexdigest(),
    }
    train_frame = train_frame.pipe(extract_booking_id_parts)
    assignments = pl.concat(
        split.X.test.select(ID_COLUMN).with_columns(Fold=pl.lit(split.fold))
        for split in generate_train_test_val_split(frame=train_frame, seed=seed, include_val=False)
    )
    train_frame = train_frame.join(
        assignments,
        on=ID_COLUMN,
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if train_frame["Fold"].null_count() or train_frame["Fold"].n_unique() != 5:
        raise ValueError("Every booking must belong to exactly one of five nonempty folds")
    if train_frame.group_by("BookingReservation").agg(pl.col("Fold").n_unique())["Fold"].max() != 1:
        raise ValueError("Reservation groups must not cross folds")
    folds = train_frame.select(ID_COLUMN, "BookingReservation", "Fold", TARGET_COLUMN)

    save_dir = OUTPUT_DIR / "oof" / run_name
    metadata_path = save_dir / "metadata.json"
    folds_path = save_dir / "folds.parquet"

    if metadata_path.exists() or folds_path.exists():
        try:
            matching = (
                metadata_path.exists()
                and folds_path.exists()
                and json.loads(metadata_path.read_text(encoding="utf-8")) == metadata
                and pl.read_parquet(folds_path).equals(folds)
            )
        except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
            raise ValueError("Unreadable shared OOF metadata; choose a new `run_name`") from exc
        if not matching:
            raise ValueError("Training data, seed, or shared folds differ or are incomplete; choose a new `run_name`")
    elif save_dir.exists() and any(save_dir.iterdir()):
        raise ValueError("Existing OOF files have no shared metadata; choose a new `run_name`")

    # Check all selected caches up front so a later mismatch cannot waste earlier fits.
    pending: dict[ModelType, list[int]] = {}
    for model in selected_models:
        model_dir = save_dir / model / MODEL_TRAINER_MAP[model].model_version
        params_path = model_dir / "params.json"

        if not overwrite:
            if params_path.exists():
                try:
                    saved = json.loads(params_path.read_text(encoding="utf-8"))
                except (ValueError, OSError) as exc:
                    raise ValueError(f"Unreadable {params_path}; use `--overwrite` or a new `run_name`") from exc
                if json.dumps(saved, sort_keys=True) != json.dumps(parameters[model], sort_keys=True):
                    raise ValueError(f"Parameters differ for {model}; use `--overwrite` or a new `run_name`")
            elif any(model_dir.glob("outer_*/*.parquet")):
                raise ValueError(f"Missing parameter snapshot for {model}; use `--overwrite` or a new `run_name`")

        pending[model] = []
        for outer_fold in range(5):
            outer_dir = model_dir / f"outer_{outer_fold}"
            train_path, test_path = outer_dir / "train.parquet", outer_dir / "test.parquet"
            if not overwrite and train_path.exists() and test_path.exists():
                try:
                    for path, is_test in ((train_path, False), (test_path, True)):
                        expected = train_frame.filter((pl.col("Fold") == outer_fold) == is_test).select(
                            ID_COLUMN, "Fold", TARGET_COLUMN
                        )
                        _validate_predictions(pl.read_parquet(path), expected)
                except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                    raise ValueError(f"Invalid completed predictions in {outer_dir}; use --overwrite") from exc
                logger.info("Skipping completed %s outer fold %s", model, outer_fold)
            else:
                pending[model].append(outer_fold)

    save_dir.mkdir(parents=True, exist_ok=True)
    if not metadata_path.exists():
        _write_parquet(folds_path, folds)
        _write_json(metadata_path, metadata)

    for model in selected_models:
        trainer_class = MODEL_TRAINER_MAP[model]
        model_dir = save_dir / model / trainer_class.model_version
        model_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            # Invalidate old pairs before replacing their parameter snapshot, including after interruption.
            for outer_fold in range(5):
                for name in ("train.parquet", "test.parquet"):
                    (model_dir / f"outer_{outer_fold}" / name).unlink(missing_ok=True)
        if overwrite or not (model_dir / "params.json").exists():
            _write_json(model_dir / "params.json", parameters[model])

        for outer_fold in pending[model]:
            logger.info("Generating %s/%s outer fold %s", model, trainer_class.model_version, outer_fold)
            inner_predictions = []

            for inner_fold in range(5):
                if inner_fold == outer_fold:
                    continue
                logger.info("Fitting %s outer fold %s inner fold %s", model, outer_fold, inner_fold)
                inner_predictions.append(
                    _predict_partition(
                        trainer_class=trainer_class,
                        params=parameters[model],
                        train=train_frame.filter(~pl.col("Fold").is_in([outer_fold, inner_fold])),
                        test=train_frame.filter(pl.col("Fold") == inner_fold),
                    )
                )

            expected_train = train_frame.filter(pl.col("Fold") != outer_fold).select(ID_COLUMN, "Fold", TARGET_COLUMN)
            inner_frame = expected_train.join(
                pl.concat(inner_predictions).select(ID_COLUMN, "Probability"),
                on=ID_COLUMN,
                how="left",
                validate="1:1",
                maintain_order="left",
            )
            _validate_predictions(inner_frame, expected_train)
            outer_frame = _predict_partition(
                trainer_class=trainer_class,
                params=parameters[model],
                train=train_frame.filter(pl.col("Fold") != outer_fold),
                test=train_frame.filter(pl.col("Fold") == outer_fold),
            )

            outer_dir = model_dir / f"outer_{outer_fold}"
            outer_dir.mkdir(parents=True, exist_ok=True)
            _write_parquet(outer_dir / "train.parquet", inner_frame)
            _write_parquet(outer_dir / "test.parquet", outer_frame)

            logger.info("Saved %s outer fold %s", model, outer_fold)
