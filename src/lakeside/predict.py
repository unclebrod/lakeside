"""Fit a selected trainer and write booking cancellation predictions for submission."""

import polars as pl

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_test, load_train
from lakeside.models.registry import ENSEMBLE_TRAINER_MAP, MODEL_TRAINER_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.types import ModelType


def run_predict(*, model: ModelType = "xgb", use_best_params: bool = True) -> None:
    """Fit the selected trainer and save test-set predictions in the competition submission format."""
    train_frame = load_train()
    test_frame = load_test()

    X_train = train_frame.drop(TARGET_COLUMN)
    y_train = train_frame[TARGET_COLUMN]

    if "ensemble" in model:
        if model not in ENSEMBLE_TRAINER_MAP:
            raise ValueError(f"Unknown ensemble model: {model}")

        prediction_frame = X_train.select(ID_COLUMN, TARGET_COLUMN)

        # We need to get predictions for all models, then ensemble on top of this
        for model, trainer_cls in MODEL_TRAINER_MAP.items():
            trainer = trainer_cls(use_best_params=use_best_params)
            trainer.fit(train_frame.drop(TARGET_COLUMN), train_frame[TARGET_COLUMN])
            predictions = trainer.predict_proba(test_frame)
            prediction_frame = prediction_frame.with_columns(pl.Series(name=model, values=predictions))

        ensemble_trainer = ENSEMBLE_TRAINER_MAP[model](use_best_params=use_best_params)
        ensemble_trainer.fit(
            X=prediction_frame.drop(TARGET_COLUMN),
            y=prediction_frame[TARGET_COLUMN],
        )
        predictions = ensemble_trainer.predict(prediction_frame)

    else:
        if model not in MODEL_TRAINER_MAP:
            raise ValueError(f"Unknown model: {model}")

        # Here, there's a simple 1-to-1 relationship between a model and its outputs
        trainer_class = MODEL_TRAINER_MAP[model]
        trainer = trainer_class(use_best_params=use_best_params)
        train_frame = load_train()
        test_frame = load_test()
        trainer.fit(X_train, y_train)
        predictions = trainer.predict(test_frame)

    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)
    submission = test_frame.select(ID_COLUMN).with_columns(pl.Series(name=TARGET_COLUMN, values=predictions))
    submission.write_csv(save_dir / "submission.csv")
