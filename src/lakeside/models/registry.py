"""Map model identifiers to their pipeline templates and trainer classes."""

from sklearn.pipeline import Pipeline

from lakeside.models.ada import ADA_PIPELINE, AdaTrainer
from lakeside.models.cat import CAT_PIPELINE, CatTrainer
from lakeside.models.ensemble_lr import EnsembleLRTrainer
from lakeside.models.ensemble_lr_poly import EnsembleLRPolyTrainer
from lakeside.models.ensemble_mean import EnsembleMeanTrainer
from lakeside.models.ensemble_voting import EnsembleVotingTrainer
from lakeside.models.ensemble_xgb import EnsembleXGBTrainer
from lakeside.models.extra import EXTRA_PIPELINE, ExtraTrainer
from lakeside.models.hgb import HGB_PIPELINE, HGBTrainer
from lakeside.models.knn import KNN_PIPELINE, KNNTrainer
from lakeside.models.knn_power import KNN_POWER_PIPELINE, KNNPowerTrainer
from lakeside.models.lda import LDA_PIPELINE, LDATrainer
from lakeside.models.lgbm import LGBM_PIPELINE, LGBMTrainer
from lakeside.models.lr import LR_PIPELINE, LRTrainer
from lakeside.models.lr_poly import LR_POLY_PIPELINE, LRPolyTrainer
from lakeside.models.lr_power import LR_POWER_PIPELINE, LRPowerTrainer
from lakeside.models.lr_rbf import LR_RBF_PIPELINE, LRRBFTrainer
from lakeside.models.lr_spline import LR_SPLINE_PIPELINE, LRSplineTrainer
from lakeside.models.lr_trees import LR_TREES_PIPELINE, LRTreesTrainer
from lakeside.models.mlp import MLP_PIPELINE, MLPTrainer
from lakeside.models.nb import NB_PIPELINE, NBTrainer
from lakeside.models.qda import QDA_PIPELINE, QDATrainer
from lakeside.models.rf import RF_PIPELINE, RFTrainer
from lakeside.models.xgb import XGB_PIPELINE, XGBTrainer
from lakeside.trainer import Trainer
from lakeside.types import EnsembleModelType, ModelType

MODEL_PIPELINE_MAP: dict[ModelType, Pipeline] = {
    "ada": ADA_PIPELINE,
    "cat": CAT_PIPELINE,
    "extra": EXTRA_PIPELINE,
    "hgb": HGB_PIPELINE,
    "knn": KNN_PIPELINE,
    "knn_power": KNN_POWER_PIPELINE,
    "lda": LDA_PIPELINE,
    "lgbm": LGBM_PIPELINE,
    "lr": LR_PIPELINE,
    "lr_poly": LR_POLY_PIPELINE,
    "lr_power": LR_POWER_PIPELINE,
    "lr_rbf": LR_RBF_PIPELINE,
    "lr_spline": LR_SPLINE_PIPELINE,
    "lr_trees": LR_TREES_PIPELINE,
    "mlp": MLP_PIPELINE,
    "qda": QDA_PIPELINE,
    "nb": NB_PIPELINE,
    "rf": RF_PIPELINE,
    "xgb": XGB_PIPELINE,
}


MODEL_TRAINER_MAP: dict[ModelType, type[Trainer]] = {
    "ada": AdaTrainer,
    "cat": CatTrainer,
    "extra": ExtraTrainer,
    "hgb": HGBTrainer,
    "knn": KNNTrainer,
    "knn_power": KNNPowerTrainer,
    "lda": LDATrainer,
    "lgbm": LGBMTrainer,
    "lr": LRTrainer,
    "lr_poly": LRPolyTrainer,
    "lr_power": LRPowerTrainer,
    "lr_rbf": LRRBFTrainer,
    "lr_spline": LRSplineTrainer,
    "lr_trees": LRTreesTrainer,
    "mlp": MLPTrainer,
    "nb": NBTrainer,
    "qda": QDATrainer,
    "rf": RFTrainer,
    "xgb": XGBTrainer,
}

ENSEMBLE_TRAINER_MAP: dict[EnsembleModelType, type[Trainer]] = {
    "ensemble_lr": EnsembleLRTrainer,
    "ensemble_lr_poly": EnsembleLRPolyTrainer,
    "ensemble_mean": EnsembleMeanTrainer,
    "ensemble_voting": EnsembleVotingTrainer,
    "ensemble_xgb": EnsembleXGBTrainer,
}
