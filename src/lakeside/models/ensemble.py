"""Ensemble model columns."""

from sklearn.compose import ColumnTransformer

ENSEMBLE_COLUMNS = [
    "ada",
    "cat",
    "extra",
    "hgb",
    "knn",
    "knn_power",
    "lda",
    "lgbm",
    "lr",
    "lr_poly",
    "lr_power",
    "lr_rbf",
    "lr_spline",
    "lr_trees",
    "mlp",
    "nb",
    "qda",
    "rf",
    "xgb",
]
ENSEMBLE_COLUMN_SELECTOR = ColumnTransformer(
    transformers=[("features", "passthrough", ENSEMBLE_COLUMNS)],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")
