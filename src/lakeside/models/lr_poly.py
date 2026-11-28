"""Configure features, training, and tuning for logistic regression with polynomial features."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

LR_POLY_FEATURE_COLUMNS = [
    "Channel",
    "DepositType",
    "RoomRateUSD",
    "PartySize",
    "Nights",
    "ArrivalMonth",
    "IsWeekendStay",
    "SpecialRequests",
    "LoyaltyTier",
    "PriorStays",
    "PriorCancellations",
    "GuestRegion",
    "ParkingRequested",
    "ArrivalSeason",
    "LeadTimeDaysLog",
    "BookingRoom",
    "SpecialRequestsPerPerson",
    "RoomRateUSDPerPerson",
    "TotalGuestNights",
    "PriorStaysWithoutCancellations",
    "TotalRoomRateUSD",
    "TotalRoomRateUSDPerPerson",
    "DepositTypeNull",
    "RoomRateUSDNull",
    "SpecialRequestsNull",
    "LoyaltyTierNull",
    "AnyPriorStay",
    "AnyPriorCancellation",
    "BoundedHistoryScore",
    "MissingFieldCount",
    "SingleRoomReservation",
]
LR_POLY_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
LR_POLY_BINARY_COLUMNS = [
    "IsWeekendStay",
    "ParkingRequested",
    "DepositTypeNull",
    "RoomRateUSDNull",
    "SpecialRequestsNull",
    "LoyaltyTierNull",
    "AnyPriorStay",
    "AnyPriorCancellation",
    "SingleRoomReservation",
]
LR_POLY_NUMERIC_COLUMNS = [
    column
    for column in LR_POLY_FEATURE_COLUMNS
    if column not in LR_POLY_CATEGORICAL_COLUMNS and column not in LR_POLY_BINARY_COLUMNS
]
LR_POLY_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("input_scale", StandardScaler()),
                    ("poly", PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)),
                    ("output_scale", StandardScaler()),
                ]
            ),
            LR_POLY_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            LR_POLY_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", LR_POLY_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
LR_POLY_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", LR_POLY_PREPROCESSOR),
        (
            "model",
            LogisticRegression(
                C=0.031091923736533255,
                fit_intercept=True,
                random_state=42,
                solver="saga",
                l1_ratio=0.9492510563908461,
                class_weight=None,
                max_iter=5000,
                tol=0.0001,
            ),
        ),
    ]
)


class LRPolyTrainer(Trainer):
    """Fit and predict using the pipeline for logistic regression with polynomial features."""

    model_name: ClassVar[ModelType] = "lr_poly"
    model_version: ClassVar[str] = "lr_poly_v2"
    pipeline_template: ClassVar[Pipeline] = LR_POLY_PIPELINE


def lr_poly_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for logistic regression with polynomial features."""
    return {
        # Static logistic parameters
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "tol": trial.suggest_categorical("tol", [1e-4]),
        # Logistic regularization
        "C": trial.suggest_float("C", 1e-6, 1e3, log=True),
        # Polynomial representation
        "preprocess__numeric__poly__degree": trial.suggest_int("preprocess__numeric__poly__degree", 2, 4),
        "preprocess__numeric__poly__interaction_only": trial.suggest_categorical(
            "preprocess__numeric__poly__interaction_only",
            [True, False],
        ),
        "preprocess__numeric__poly__include_bias": trial.suggest_categorical(
            "preprocess__numeric__poly__include_bias", [False]
        ),
    }
