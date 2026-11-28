"""Configure features, training, and tuning for nearest neighbors with power transformations."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

KNN_POWER_FEATURE_COLUMNS = [
    "Channel",
    "LeadTimeDays",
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
    "LeadTimeDaysAndNights",
    "PriorStaysWithoutCancellations",
    "TotalRoomRateUSD",
    "TotalRoomRateUSDPerPerson",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
    "DepositTypeNull",
    "RoomRateUSDNull",
    "SpecialRequestsNull",
    "LoyaltyTierNull",
    "AnyPriorStay",
    "AnyPriorCancellation",
    "BoundedHistoryScore",
    "MissingFieldCount",
    "ReservationRoomCount",
    "ReservationMeanRate",
    "ReservationMaxRate",
    "ReservationMinRate",
    "SingleRoomReservation",
    "ReservationMeanLeadTimeDays",
    "TotalBookedGuests",
    "TotalRoomNights",
    "RateMinusReservationMean",
    "LeadTimeMinusReservationMean",
]
KNN_POWER_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
KNN_POWER_BINARY_COLUMNS = [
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
KNN_POWER_NUMERIC_COLUMNS = [
    column
    for column in KNN_POWER_FEATURE_COLUMNS
    if column not in KNN_POWER_CATEGORICAL_COLUMNS and column not in KNN_POWER_BINARY_COLUMNS
]
KNN_POWER_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
                ]
            ),
            KNN_POWER_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            KNN_POWER_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", KNN_POWER_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
KNN_POWER_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", KNN_POWER_PREPROCESSOR),
        (
            "model",
            KNeighborsClassifier(
                n_neighbors=147,
                metric="minkowski",
                weights="distance",
                algorithm="ball_tree",
                p=1,
            ),
        ),
    ]
)


class KNNPowerTrainer(Trainer):
    """Fit and predict using the pipeline for nearest neighbors with power transformations."""

    model_name: ClassVar[ModelType] = "knn_power"
    model_version: ClassVar[str] = "knn_power_v1"
    pipeline_template: ClassVar[Pipeline] = KNN_POWER_PIPELINE


def knn_power_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for nearest neighbors with power transformations."""
    _ = seed
    return {
        # Static parameters that are not tuned
        "metric": trial.suggest_categorical("metric", ["minkowski"]),
        # Hyperparameters to be tuned by Optuna
        "n_neighbors": trial.suggest_int("n_neighbors", 1, 1_000, log=True),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "algorithm": trial.suggest_categorical("algorithm", ["ball_tree", "kd_tree", "brute"]),
        "p": trial.suggest_categorical("p", [1, 1.5, 2, 3]),
        # Power transformation parameters
        "preprocess__numeric__power__method": trial.suggest_categorical(
            "preprocess__numeric__power__method", ["yeo-johnson"]
        ),
        "preprocess__numeric__power__standardize": trial.suggest_categorical(
            "preprocess__numeric__power__standardize", [True]
        ),
    }
