"""Configure features, training, and tuning for logistic regression with power transformations."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

LR_POWER_FEATURE_COLUMNS = [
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
LR_POWER_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
LR_POWER_BINARY_COLUMNS = [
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
LR_POWER_NUMERIC_COLUMNS = [
    column
    for column in LR_POWER_FEATURE_COLUMNS
    if column not in LR_POWER_CATEGORICAL_COLUMNS and column not in LR_POWER_BINARY_COLUMNS
]
LR_POWER_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
                ]
            ),
            LR_POWER_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            LR_POWER_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", LR_POWER_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
LR_POWER_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", LR_POWER_PREPROCESSOR),
        (
            "model",
            LogisticRegression(
                C=0.5160705092886094,
                fit_intercept=True,
                random_state=42,
                max_iter=5000,
                solver="saga",
                class_weight=None,
                l1_ratio=0.1791029390095232,
            ),
        ),
    ]
)


class LRPowerTrainer(Trainer):
    """Fit and predict using the pipeline for logistic regression with power transformations."""

    model_name: ClassVar[ModelType] = "lr_power"
    model_version: ClassVar[str] = "lr_power_v1"
    pipeline_template: ClassVar[Pipeline] = LR_POWER_PIPELINE


def lr_power_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for logistic regression with power transformations."""
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        # Hyperparameters to be tuned by Optuna
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        # Power transformation parameters
        "preprocess__numeric__power__method": trial.suggest_categorical(
            "preprocess__numeric__power__method", ["yeo-johnson"]
        ),
        "preprocess__numeric__power__standardize": trial.suggest_categorical(
            "preprocess__numeric__power__standardize", [True]
        ),
    }
