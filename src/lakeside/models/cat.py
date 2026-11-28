"""cat.py"""

from typing import ClassVar

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from lakeside.engineer import add_reservation_context, cast_cats_to_string, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

CAT_FEATURE_COLUMNS = [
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
CAT_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
CAT_BINARY_COLUMNS = [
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
CAT_NUMERIC_COLUMNS = [
    column
    for column in CAT_FEATURE_COLUMNS
    if column not in CAT_CATEGORICAL_COLUMNS and column not in CAT_BINARY_COLUMNS
]
CAT_PREPROCESSOR = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", CAT_NUMERIC_COLUMNS),
        (
            "categorical",
            SimpleImputer(
                missing_values=None,
                strategy="constant",
                fill_value="__MISSING__",
            ),
            CAT_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", CAT_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")
CAT_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        (
            "cast_cats_to_string",
            FunctionTransformer(cast_cats_to_string, kw_args={"categorical_columns": CAT_CATEGORICAL_COLUMNS}),
        ),
        ("preprocess", CAT_PREPROCESSOR),
        (
            "model",
            CatBoostClassifier(
                iterations=429,
                depth=6,
                random_seed=42,
                cat_features=tuple(CAT_CATEGORICAL_COLUMNS),
                task_type="CPU",
                loss_function="Logloss",
                eval_metric="Logloss",
                grow_policy="SymmetricTree",
                use_best_model=False,
                bootstrap_type="Bayesian",
                thread_count=-1,
                allow_writing_files=False,
                verbose=False,
                learning_rate=0.024896028075444027,
                l2_leaf_reg=11.899073369777412,
                random_strength=0.20503524399894862,
                bagging_temperature=0.5779831797423508,
                rsm=0.5170008443302527,
                border_count=254,
                one_hot_max_size=2,
            ),
        ),
    ]
)


class CatTrainer(Trainer):
    """Full-data trainer for cat."""

    model_name: ClassVar[ModelType] = "cat"
    model_version: ClassVar[str] = "cat_v1"
    pipeline_template: ClassVar[Pipeline] = CAT_PIPELINE
