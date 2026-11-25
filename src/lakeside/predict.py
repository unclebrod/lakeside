"""predict.py"""

import json
import logging

import polars as pl

from lakeside.constants import ID_COLUMN, TARGET_COLUMN
from lakeside.loading import load_test, load_train
from lakeside.models.common import MODEL_PIPELINE_MAP
from lakeside.paths import OUTPUT_DIR
from lakeside.tune import TUNE_CONFIG_MAP

logger = logging.getLogger(__name__)


def run_predict(
    *,
    model: str = "xgb",
    use_best_params: bool = True,
) -> None:
    save_dir = OUTPUT_DIR / model
    save_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_train()
    test_frame = load_test()

    X_train = train_frame.drop(TARGET_COLUMN)
    y_train = train_frame[TARGET_COLUMN]
    X_test = test_frame

    pipeline = MODEL_PIPELINE_MAP.get(model)
    if pipeline is None:
        raise ValueError(f"Unknown model: {model}")

    if use_best_params:
        tune_config = TUNE_CONFIG_MAP[model]
        best_params_path = OUTPUT_DIR / model / tune_config.tune_version / "best_params.json"
        if best_params_path.exists():
            with best_params_path.open() as f:
                best_params = json.load(f)
            logger.info("Loaded best parameters from %s", best_params_path)
            pipeline.set_params(
                **{f"model__{name}" if "__" not in name else name: value for name, value in best_params.items()}
            )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Write submissions
    submission = test_frame.select(ID_COLUMN).with_columns(pl.Series(name=TARGET_COLUMN, values=y_pred))
    submission.write_csv(save_dir / "submission.csv")
