"""lda.py"""

from typing import ClassVar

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
    """Full-data trainer for lda."""

    model_name: ClassVar[ModelType] = "lda"
    model_version: ClassVar[str] = "lda_v1"
    pipeline_template: ClassVar[Pipeline] = LDA_PIPELINE
