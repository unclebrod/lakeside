"""common.py"""

from typing import Literal

from lakeside.models.hgb import HGB_PIPELINE
from lakeside.models.knn import KNN_PIPELINE
from lakeside.models.lr import LR_PIPELINE
from lakeside.models.rf import RF_PIPELINE
from lakeside.models.xgb import XGB_PIPELINE

type ModelType = Literal[
    "lr",  # logistic regression
    "xgb",  # extreme gradient boosting
    "knn",  # k-nearest neighbors
    "rf",  # random forest
    "hgb",  # histogram-based gradient boosting
]
MODEL_PIPELINE_MAP: dict[ModelType, object] = {
    "lr": LR_PIPELINE,
    "xgb": XGB_PIPELINE,
    "knn": KNN_PIPELINE,
    "rf": RF_PIPELINE,
    "hgb": HGB_PIPELINE,
}
