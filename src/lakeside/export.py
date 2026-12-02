"""Prepare notebook data, saved parameters, and plots for browser publication."""

import json
import logging
import shutil
from typing import Any

from lakeside.models.registry import ENSEMBLE_TRAINER_MAP, MODEL_TRAINER_MAP
from lakeside.paths import DATA_DIR, OUTPUT_DIR, ROOT_DIR

logger = logging.getLogger(__name__)


def run_export() -> None:
    """Copy notebook resources and consolidate saved parameters into public/."""
    public_dir = ROOT_DIR / "public"
    sources = {
        "train.csv": DATA_DIR / "train.csv",
        "test.csv": DATA_DIR / "test.csv",
        "ensemble_lr/coefficients.csv": OUTPUT_DIR / "ensemble_lr/coefficients.csv",
        "ensemble_xgb/feature_importances.csv": OUTPUT_DIR / "ensemble_xgb/feature_importances.csv",
    }
    for model in ("ensemble_lr", "ensemble_xgb"):
        for plot in ("beeswarm", "bar"):
            filename = f"{model}/{plot}.png"
            sources[filename] = OUTPUT_DIR / filename

    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(f"Required notebook export resource is missing: {source}")

    parameter_files: dict[str, str] = {}
    for filename, registry in (
        ("model_params.json", MODEL_TRAINER_MAP),
        ("ensemble_params.json", ENSEMBLE_TRAINER_MAP),
    ):
        parameters: dict[str, Any] = {}
        for name, trainer in registry.items():
            source = OUTPUT_DIR / name / trainer.model_version / "best_params.json"
            if not source.is_file():
                raise FileNotFoundError(f"Required saved parameters are missing: {source}")
            try:
                params = json.loads(source.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid saved parameter JSON: {source}") from error
            if not isinstance(params, dict):
                raise ValueError(f"Saved parameters must be a JSON object: {source}")
            try:
                json.dumps(params, allow_nan=False)
            except ValueError as error:
                raise ValueError(f"Saved parameters contain non-finite values: {source}") from error
            parameters[name] = params
        parameter_files[filename] = json.dumps(parameters, indent=2, allow_nan=False) + "\n"

    public_dir.mkdir(parents=True, exist_ok=True)
    for filename, source in sources.items():
        destination = public_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        logger.info("Copied notebook resource to %s", destination)
    for filename, contents in parameter_files.items():
        destination = public_dir / filename
        destination.write_text(contents, encoding="utf-8")
        logger.info("Exported saved parameters to %s", destination)
