"""Configure features, training, and tuning for logistic regression with spline features."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

LR_SPLINE_FEATURE_COLUMNS = [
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
LR_SPLINE_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
LR_SPLINE_BINARY_COLUMNS = [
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
# Counts, identifiers, and existing cyclic coordinates retain linear effects.
LR_SPLINE_NUMERIC_COLUMNS = [
    "PartySize",
    "Nights",
    "SpecialRequests",
    "PriorStays",
    "PriorCancellations",
    "BookingRoom",
    "TotalGuestNights",
    "PriorStaysWithoutCancellations",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
    "MissingFieldCount",
    "ReservationRoomCount",
    "TotalBookedGuests",
    "TotalRoomNights",
]
# Expand every remaining continuous numeric feature, including ratios and deltas.
LR_SPLINE_COLUMNS = [
    column
    for column in LR_SPLINE_FEATURE_COLUMNS
    if column not in LR_SPLINE_CATEGORICAL_COLUMNS
    and column not in LR_SPLINE_BINARY_COLUMNS
    and column not in LR_SPLINE_NUMERIC_COLUMNS
]
SPLINE_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "spline",
            Pipeline(
                [
                    (
                        "impute",
                        SimpleImputer(
                            strategy="mean",
                            keep_empty_features=True,
                        ),
                    ),
                    (
                        "basis",
                        SplineTransformer(
                            degree=2,
                            n_knots=8,
                            knots="quantile",
                            include_bias=False,
                            extrapolation="constant",
                            sparse_output=False,
                        ),
                    ),
                ]
            ),
            LR_SPLINE_COLUMNS,
        ),
        (
            "numeric",
            Pipeline(
                [
                    (
                        "impute",
                        SimpleImputer(
                            strategy="mean",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scale", StandardScaler()),
                ]
            ),
            LR_SPLINE_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(
                drop=None,
                handle_unknown="ignore",
                sparse_output=False,
            ),
            LR_SPLINE_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", LR_SPLINE_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
LR_SPLINE_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", SPLINE_PREPROCESSOR),
        (
            "model",
            LogisticRegression(
                C=0.16514070720070806,
                fit_intercept=True,
                random_state=42,
                solver="saga",
                l1_ratio=0.8354985083051002,
                max_iter=5000,
                class_weight=None,
            ),
        ),
    ]
)


class LRSplineTrainer(Trainer):
    """Fit and predict using the pipeline for logistic regression with spline features."""

    model_name: ClassVar[ModelType] = "lr_spline"
    model_version: ClassVar[str] = "lr_spline_v1"
    pipeline_template: ClassVar[Pipeline] = LR_SPLINE_PIPELINE


def lr_spline_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for logistic regression with spline features."""
    return {
        # Logistic regression
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "solver": trial.suggest_categorical("solver", ["saga"]),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.5, 1.0),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "class_weight": trial.suggest_categorical("class_weight", [None]),
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        # Spline representation
        "preprocess__spline__basis__n_knots": trial.suggest_int("preprocess__spline__basis__n_knots", 3, 12),
        "preprocess__spline__basis__degree": trial.suggest_int("preprocess__spline__basis__degree", 2, 6),
        "preprocess__spline__basis__knots": trial.suggest_categorical("preprocess__spline__basis__knots", ["quantile"]),
        "preprocess__spline__basis__include_bias": trial.suggest_categorical(
            "preprocess__spline__basis__include_bias", [False]
        ),
        "preprocess__spline__basis__extrapolation": trial.suggest_categorical(
            "preprocess__spline__basis__extrapolation",
            ["constant", "linear"],
        ),
    }
