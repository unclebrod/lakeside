"""common.py"""

from typing import Literal

from lakeside.models.ada import ADA_PIPELINE
from lakeside.models.cat import CAT_PIPELINE
from lakeside.models.extra import EXTRA_PIPELINE
from lakeside.models.hgb import HGB_PIPELINE
from lakeside.models.knn import KNN_PIPELINE
from lakeside.models.lda import LDA_PIPELINE
from lakeside.models.lgbm import LGBM_PIPELINE
from lakeside.models.lr import LR_PIPELINE
from lakeside.models.lr_trees import LR_TREES_PIPELINE
from lakeside.models.mlp import MLP_PIPELINE
from lakeside.models.nb import NB_PIPELINE
from lakeside.models.qda import QDA_PIPELINE
from lakeside.models.rf import RF_PIPELINE
from lakeside.models.xgb import XGB_PIPELINE

type ModelType = Literal[
    "ada",  # adaptive boosting
    "cat",  # catboost classifier
    "extra",  # extra trees classifier
    "hgb",  # histogram-based gradient boosting
    "knn",  # k-nearest neighbors
    "lda",  # linear discriminant analysis
    "lgbm",  # light gradient boosting machine
    "lr",  # logistic regression
    "lr_trees",  # logistic regression with random trees embedding
    "mlp",  # multi-layer perceptron
    "nb",  # naive bayes
    "qda",  # quadratic discriminant analysis
    "rf",  # random forest
    "xgb",  # extreme gradient boosting
]
MODEL_PIPELINE_MAP: dict[ModelType, object] = {
    "ada": ADA_PIPELINE,
    "cat": CAT_PIPELINE,
    "extra": EXTRA_PIPELINE,
    "hgb": HGB_PIPELINE,
    "knn": KNN_PIPELINE,
    "lgbm": LGBM_PIPELINE,
    "lr": LR_PIPELINE,
    "lda": LDA_PIPELINE,
    "lr_trees": LR_TREES_PIPELINE,
    "mlp": MLP_PIPELINE,
    "qda": QDA_PIPELINE,
    "nb": NB_PIPELINE,
    "rf": RF_PIPELINE,
    "xgb": XGB_PIPELINE,
}
