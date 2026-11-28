"""lr_spline.py"""

from typing import ClassVar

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
    """Full-data trainer for lr_spline."""

    model_name: ClassVar[ModelType] = "lr_spline"
    model_version: ClassVar[str] = "lr_spline_v1"
    pipeline_template: ClassVar[Pipeline] = LR_SPLINE_PIPELINE
