"""common.py"""

from typing import Literal

from lakeside.models.extra import EXTRA_PIPELINE
from lakeside.models.mlp import MLP_PIPELINE
from lakeside.models.hgb import HGB_PIPELINE
from lakeside.models.knn import KNN_PIPELINE
from lakeside.models.lr import LR_PIPELINE
from lakeside.models.lr_trees import LR_TREES_PIPELINE
from lakeside.models.rf import RF_PIPELINE
from lakeside.models.xgb import XGB_PIPELINE

type ModelType = Literal[
    "lr",  # logistic regression
    "xgb",  # extreme gradient boosting
    "knn",  # k-nearest neighbors
    "rf",  # random forest
    "hgb",  # histogram-based gradient boosting
    "extra",  # extra trees classifier
    "lr_trees",  # logistic regression with random trees embedding
    "mlp",  # multi-layer perceptron
]
MODEL_PIPELINE_MAP: dict[ModelType, object] = {
    "lr": LR_PIPELINE,
    "xgb": XGB_PIPELINE,
    "knn": KNN_PIPELINE,
    "rf": RF_PIPELINE,
    "hgb": HGB_PIPELINE,
    "extra": EXTRA_PIPELINE,
    "lr_trees": LR_TREES_PIPELINE,
    "mlp": MLP_PIPELINE,
}
