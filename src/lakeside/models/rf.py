"""Configure features, training, and tuning for random forest classification."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

RF_FEATURE_COLUMNS = [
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
    "RateMinusMonthChannelMedianRate",
    "RateMinusMonthGuestRegionMedianRate",
    "RateMinusMonthDepositTypeMedianRate",
    "RateMinusMonthLoyaltyTierMedianRate",
    "RateMinusDepositTypeChannelMedianRate",
    "RateMinusDepositTypeGuestRegionMedianRate",
    "RateMinusDepositTypeLoyaltyTierMedianRate",
    "RateMinusLoyaltyTierChannelMedianRate",
    "RateMinusLoyaltyTierGuestRegionMedianRate",
    "RateMinusChannelGuestRegionMedianRate",
    "RateMinusMonthMedianRate",
    "RateMinusChannelMedianRate",
    "RateMinusDepositTypeMedianRate",
    "RateMinusLoyaltyTierMedianRate",
    "RateMinusGuestRegionMedianRate",
    "LeadTimeDaysMinusMonthChannelMedianLeadTimeDays",
    "LeadTimeDaysMinusMonthGuestRegionMedianLeadTimeDays",
    "LeadTimeDaysMinusMonthDepositTypeMedianLeadTimeDays",
    "LeadTimeDaysMinusMonthLoyaltyTierMedianLeadTimeDays",
    "LeadTimeDaysMinusDepositTypeChannelMedianLeadTimeDays",
    "LeadTimeDaysMinusDepositTypeGuestRegionMedianLeadTimeDays",
    "LeadTimeDaysMinusDepositTypeLoyaltyTierMedianLeadTimeDays",
    "LeadTimeDaysMinusLoyaltyTierChannelMedianLeadTimeDays",
    "LeadTimeDaysMinusLoyaltyTierGuestRegionMedianLeadTimeDays",
    "LeadTimeDaysMinusChannelGuestRegionMedianLeadTimeDays",
    "LeadTimeDaysMinusMonthMedianLeadTimeDays",
    "LeadTimeDaysMinusChannelMedianLeadTimeDays",
    "LeadTimeDaysMinusDepositTypeMedianLeadTimeDays",
    "LeadTimeDaysMinusLoyaltyTierMedianLeadTimeDays",
    "LeadTimeDaysMinusGuestRegionMedianLeadTimeDays",
]
RF_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
RF_BINARY_COLUMNS = [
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
RF_NUMERIC_COLUMNS = [
    column for column in RF_FEATURE_COLUMNS if column not in RF_CATEGORICAL_COLUMNS and column not in RF_BINARY_COLUMNS
]
RF_PREPROCESSOR = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", RF_NUMERIC_COLUMNS),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            RF_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", RF_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
RF_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", RF_PREPROCESSOR),
        (
            "model",
            RandomForestClassifier(
                n_estimators=1000,
                max_depth=12,
                random_state=42,
                n_jobs=-1,
                class_weight=None,
                criterion="gini",
                min_samples_leaf=3,
                min_samples_split=36,
                max_features=0.5,
                max_samples=0.8451799754078488,
            ),
        ),
    ]
)


class RFTrainer(Trainer):
    """Fit and predict using the pipeline for random forest classification."""

    model_name: ClassVar[ModelType] = "rf"
    model_version: ClassVar[str] = "rf_v1"
    pipeline_template: ClassVar[Pipeline] = RF_PIPELINE


def rf_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for random forest classification."""
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "n_estimators": trial.suggest_categorical("n_estimators", [1_000]),
        "n_jobs": trial.suggest_categorical("n_jobs", [-1]),
        # Hyperparameters to be tuned by Optuna
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
        "max_depth": trial.suggest_categorical("max_depth", [8, 12, 20, 30, 50]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
        "min_samples_split": trial.suggest_int("min_samples_split", 10, 100, log=True),
        "max_features": trial.suggest_categorical("max_features", [None, 0.2, 0.5, 0.8, 1.0]),
        "max_samples": trial.suggest_float("max_samples", 0.7, 1.0),
    }
