"""common.py"""

from typing import Literal

from lakeside.models.lr import LR_PIPELINE
from lakeside.models.xgb import XGB_PIPELINE

type ModelType = Literal[
    "lr",
    "xgb",
]
MODEL_PIPELINE_MAP: dict[ModelType, object] = {
    "lr": LR_PIPELINE,
    "xgb": XGB_PIPELINE,
}
