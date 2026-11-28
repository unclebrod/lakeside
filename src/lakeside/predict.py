"""Fit a trainer and write competition predictions."""

import polars as pl

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_test, load_train
from lakeside.models.registry import MODEL_TRAINER_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.types import ModelType


def run_predict(*, model: ModelType = "xgb", use_best_params: bool = True) -> None:
    trainer_class = MODEL_TRAINER_MAP.get(model)

    if trainer_class is None:
        raise ValueError(f"Unknown model: {model}")

    trainer = trainer_class(use_best_params=use_best_params)
    train_frame = load_train()
    test_frame = load_test()
    trainer.fit(train_frame.drop(TARGET_COLUMN), train_frame[TARGET_COLUMN])
    predictions = trainer.predict(test_frame)

    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)
    submission = test_frame.select(ID_COLUMN).with_columns(pl.Series(name=TARGET_COLUMN, values=predictions))
    submission.write_csv(save_dir / "submission.csv")
