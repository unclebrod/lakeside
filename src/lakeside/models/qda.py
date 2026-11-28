"""qda.py"""

from typing import ClassVar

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
    """Full-data trainer for qda."""

    model_name: ClassVar[ModelType] = "qda"
    model_version: ClassVar[str] = "qda_v1"
    pipeline_template: ClassVar[Pipeline] = QDA_PIPELINE
