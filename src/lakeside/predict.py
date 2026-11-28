"""predict.py"""

import json
import logging

import numpy as np
import polars as pl
from sklearn.base import clone

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_test, load_train
from lakeside.models.common import MODEL_PIPELINE_MAP, ModelType
from lakeside.paths import OUTPUT_DIR
from lakeside.tune import TUNE_CONFIG_MAP

logger = logging.getLogger(__name__)


def run_predict(
    *,
    model: ModelType = "xgb",
    use_best_params: bool = True,
) -> None:
    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_train()
    test_frame = load_test()

    X_train = train_frame.drop(TARGET_COLUMN)
    y_train = train_frame[TARGET_COLUMN]
    X_test = test_frame

    template = MODEL_PIPELINE_MAP.get(model)
    if template is None:
        raise ValueError(f"Unknown model: {model}")
    pipeline = clone(template)
    epochs: int | None = None

    if use_best_params:
        tune_config = TUNE_CONFIG_MAP[model]
        best_params_path = OUTPUT_DIR / model / tune_config.tune_version / "best_params.json"
        if best_params_path.exists():
            with best_params_path.open() as f:
                best_params = json.load(f)
            logger.info("Loaded best parameters from %s", best_params_path)

            if model == "mlp":
                # MLP best parameters need some slight adjustments
                epochs = int(best_params.pop("best_epoch"))
                best_params["hidden_layer_sizes"] = tuple(best_params["hidden_layer_sizes"])

            pipeline.set_params(
                **{f"model__{name}" if "__" not in name else name: value for name, value in best_params.items()}
            )

    if model == "mlp" and epochs is not None:
        preprocessor = pipeline[:-1]
        estimator = pipeline.named_steps["model"]

        X_transformed = preprocessor.fit_transform(X_train, y_train)
        targets = y_train.to_numpy()
        classes = np.unique(targets)

        for _ in range(epochs):
            estimator.partial_fit(
                X_transformed,
                targets,
                classes=classes,
            )

    else:
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    # Write submissions
    submission = test_frame.select(ID_COLUMN).with_columns(pl.Series(name=TARGET_COLUMN, values=y_pred))
    submission.write_csv(save_dir / "submission.csv")
