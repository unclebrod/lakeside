"""Configure features, training, and tuning for quadratic discriminant analysis."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.types import ModelType

QDA_FEATURE_COLUMNS = [
    "RoomRateUSD",
    "PartySize",
    "Nights",
    "SpecialRequests",
    "PriorStays",
    "PriorCancellations",
    "LeadTimeDaysLog",
]
QDA_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            QDA_FEATURE_COLUMNS,
        ),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
QDA_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("preprocess", QDA_PREPROCESSOR),
        (
            "model",
            QuadraticDiscriminantAnalysis(
                reg_param=0.9994764134340203,
                solver="svd",
                shrinkage=None,
                priors=None,
                store_covariance=False,
                tol=0.0001,
            ),
        ),
    ]
)


class QDATrainer(Trainer):
    """Fit and predict using the pipeline for quadratic discriminant analysis."""

    model_name: ClassVar[ModelType] = "qda"
    model_version: ClassVar[str] = "qda_v1"
    pipeline_template: ClassVar[Pipeline] = QDA_PIPELINE


def qda_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for quadratic discriminant analysis."""
    _ = seed
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["svd"]),
        "shrinkage": trial.suggest_categorical("shrinkage", [None]),
        "priors": trial.suggest_categorical("priors", [None]),
        "store_covariance": trial.suggest_categorical("store_covariance", [False]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        # Hyperparameters to be tuned by Optuna
        "reg_param": trial.suggest_float("reg_param", 0.0, 1.0),
    }
