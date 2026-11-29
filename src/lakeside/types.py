"""Define the supported model identifiers used across training and prediction."""

from typing import Literal

type ModelType = Literal[
    "ada",  # adaptive boosting
    "cat",  # catboost classifier
    "extra",  # extra trees classifier
    "hgb",  # histogram-based gradient boosting
    "knn",  # k-nearest neighbors
    "knn_power",  # k-nearest neighbors with power-transformed features
    "lda",  # linear discriminant analysis
    "lgbm",  # light gradient boosting machine
    "lr",  # logistic regression
    "lr_poly",  # logistic regression with polynomial features
    "lr_power",  # logistic regression with power-transformed features
    "lr_rbf",  # logistic regression with RBF kernel approximation
    "lr_spline",  # logistic regression with spline features
    "lr_trees",  # logistic regression with random trees embedding
    "mlp",  # multi-layer perceptron
    "nb",  # naive bayes
    "qda",  # quadratic discriminant analysis
    "rf",  # random forest
    "xgb",  # extreme gradient boosting
    ## Ensemble models
    "ensemble_lr",  # logistic regression ensemble
    "ensemble_lr_poly",  # logistic regression ensemble with polynomial features
    "ensemble_mean",  # mean classifier
    "ensemble_voting",  # majority voting ensemble
    "ensemble_xgb",  # extreme gradient boosting ensemble
]
type EnsembleModelType = Literal[
    "ensemble_lr",  # logistic regression ensemble
    "ensemble_lr_poly",  # logistic regression ensemble with polynomial features
    "ensemble_mean",  # mean classifier
    "ensemble_voting",  # majority voting ensemble
    "ensemble_xgb",  # extreme gradient boosting ensemble
]
