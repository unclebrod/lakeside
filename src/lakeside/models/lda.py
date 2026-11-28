"""Configure features, training, and tuning for linear discriminant analysis."""

from typing import Any, ClassVar

import numpy as np
from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.types import ModelType

LDA_FEATURE_COLUMNS = [
    "RoomRateUSD",
    "PartySize",
    "Nights",
    "SpecialRequests",
    "PriorStays",
    "PriorCancellations",
    "LeadTimeDaysLog",
]
LDA_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            LDA_FEATURE_COLUMNS,
        ),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
LDA_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("preprocess", LDA_PREPROCESSOR),
        (
            "model",
            LinearDiscriminantAnalysis(
                shrinkage=0.3061224489795918,
                solver="lsqr",
                priors=None,
                n_components=None,
                store_covariance=False,
            ),
        ),
    ]
)


class LDATrainer(Trainer):
    """Fit and predict using the pipeline for linear discriminant analysis."""

    model_name: ClassVar[ModelType] = "lda"
    model_version: ClassVar[str] = "lda_v1"
    pipeline_template: ClassVar[Pipeline] = LDA_PIPELINE


def lda_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for linear discriminant analysis."""
    _ = seed
    shrinkage_choices: list[str | float | None] = [None, "auto"]
    shrinkage_choices.extend(np.linspace(0.0, 1.0, 50).tolist())
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["lsqr"]),
        "priors": trial.suggest_categorical("priors", [None]),
        "n_components": trial.suggest_categorical("n_components", [None]),
        "store_covariance": trial.suggest_categorical("store_covariance", [False]),
        # Hyperparameters to be tuned by Optuna
        "shrinkage": trial.suggest_categorical("shrinkage", shrinkage_choices),
    }
