"""Fit a selected trainer and write booking cancellation predictions for submission."""

import json
from typing import cast

import polars as pl

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_oof_predictions, load_test, load_train
from lakeside.models.registry import ENSEMBLE_TRAINER_MAP, MODEL_TRAINER_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.types import EnsembleModelType, ModelType


def run_predict(
    *,
    model: ModelType = "xgb",
    use_best_params: bool = True,
    run_name: str = "oof_v1",
) -> None:
    """Fit a base or OOF-trained ensemble classifier and save competition submission predictions."""
    train_frame = load_train()
    test_frame = load_test()
    X_train = train_frame.drop(TARGET_COLUMN)
    y_train = train_frame[TARGET_COLUMN]

    if model in ENSEMBLE_TRAINER_MAP:
        ensemble_trainer_class = ENSEMBLE_TRAINER_MAP[cast(EnsembleModelType, model)]
        ensemble_train_frame = train_frame.select(ID_COLUMN, TARGET_COLUMN)
        ensemble_test_frame = test_frame.select(ID_COLUMN)
        base_params = {}

        # Each booking appears once across the outer test files; inner training files contain duplicates.
        for base_model, base_trainer_class in MODEL_TRAINER_MAP.items():
            oof_parts: list[pl.DataFrame] = []
            for fold in range(5):
                part_frame = load_oof_predictions(
                    run_name=run_name,
                    model=base_model,
                    version=base_trainer_class.model_version,
                    fold=fold,
                    role="test",
                )
                if not (part_frame["Fold"] == fold).all():
                    raise ValueError(f"Incorrect outer fold in OOF predictions for {base_model}")
                oof_parts.append(part_frame)
            oof_frame = pl.concat(oof_parts)
            if oof_frame.height != train_frame.height or oof_frame[ID_COLUMN].n_unique() != train_frame.height:
                raise ValueError(f"OOF booking coverage does not match training data for {base_model}")
            aligned_frame = train_frame.select(ID_COLUMN, TARGET_COLUMN).join(
                oof_frame,
                on=ID_COLUMN,
                how="left",
                validate="1:1",
                maintain_order="left",
                suffix="_oof",
            )
            if (
                aligned_frame["Probability"].null_count()
                or aligned_frame[f"{TARGET_COLUMN}_oof"].null_count()
                or not aligned_frame[TARGET_COLUMN].equals(aligned_frame[f"{TARGET_COLUMN}_oof"])
                or not aligned_frame["Probability"].is_finite().all()
            ):
                raise ValueError(f"OOF probabilities or labels do not match training data for {base_model}")
            ensemble_train_frame = ensemble_train_frame.with_columns(aligned_frame["Probability"].alias(base_model))

            # Refit the same saved base configuration that generated the OOF features.
            params_path = OUTPUT_DIR / "oof" / run_name / base_model / base_trainer_class.model_version / "params.json"
            with params_path.open(encoding="utf-8") as file:
                base_params[base_model] = json.load(file)

        ensemble_trainer = ensemble_trainer_class(use_best_params=use_best_params)
        ensemble_trainer.fit(ensemble_train_frame.drop(TARGET_COLUMN), ensemble_train_frame[TARGET_COLUMN])

        for base_model, base_trainer_class in MODEL_TRAINER_MAP.items():
            trainer = base_trainer_class(use_best_params=False).set_params(base_params[base_model])
            trainer.fit(X_train, y_train)
            ensemble_test_frame = ensemble_test_frame.with_columns(
                pl.Series(name=base_model, values=trainer.predict_proba(test_frame)[:, 1])
            )

        predictions = ensemble_trainer.predict(ensemble_test_frame)

    else:
        trainer_class = MODEL_TRAINER_MAP.get(model)

        if trainer_class is None:
            raise ValueError(f"Unknown model: {model}")

        trainer = trainer_class(use_best_params=use_best_params)
        trainer.fit(X_train, y_train)
        predictions = trainer.predict(test_frame)

    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)
    submission = test_frame.select(ID_COLUMN).with_columns(pl.Series(name=TARGET_COLUMN, values=predictions))
    submission.write_csv(save_dir / "submission.csv")
