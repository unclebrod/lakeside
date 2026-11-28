"""Configure features, training, and tuning for nearest neighbors."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

KNN_FEATURE_COLUMNS = [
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
KNN_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
KNN_BINARY_COLUMNS = [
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
KNN_NUMERIC_COLUMNS = [
    column
    for column in KNN_FEATURE_COLUMNS
    if column not in KNN_CATEGORICAL_COLUMNS and column not in KNN_BINARY_COLUMNS
]
KNN_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            KNN_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            KNN_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", KNN_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
KNN_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", KNN_PREPROCESSOR),
        (
            "model",
            KNeighborsClassifier(
                n_neighbors=140,
                metric="minkowski",
                weights="distance",
                algorithm="brute",
                p=1,
            ),
        ),
    ]
)


class KNNTrainer(Trainer):
    """Fit and predict using the pipeline for nearest neighbors."""

    model_name: ClassVar[ModelType] = "knn"
    model_version: ClassVar[str] = "knn_v1"
    pipeline_template: ClassVar[Pipeline] = KNN_PIPELINE


def knn_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for nearest neighbors."""
    _ = seed
    return {
        # Static parameters that are not tuned
        "metric": trial.suggest_categorical("metric", ["minkowski"]),
        # Hyperparameters to be tuned by Optuna
        "n_neighbors": trial.suggest_int("n_neighbors", 1, 1_000, log=True),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "algorithm": trial.suggest_categorical("algorithm", ["ball_tree", "kd_tree", "brute"]),
        "p": trial.suggest_categorical("p", [1, 1.5, 2, 3]),
    }
