"""xgb.py"""

from typing import ClassVar

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from lakeside.engineer import add_reservation_context, cast_categories, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

XGB_FEATURE_COLUMNS = [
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
XGB_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
XGB_CATEGORY_MAP = {
    "Channel": ["Direct", "OTA", "Corporate", "TravelAgent"],
    "DepositType": ["Partial", "NoDeposit", "NonRefundable"],
    "LoyaltyTier": ["Gold", "Standard", "Silver"],
    "GuestRegion": ["North", "West", "Overseas", "South", "East"],
    "ArrivalMonth": list(range(1, 13)),
    "ArrivalSeason": ["Winter", "Spring", "Summer", "Fall"],
}
XGB_COLUMN_SELECTOR = ColumnTransformer(
    transformers=[("features", "passthrough", XGB_FEATURE_COLUMNS)],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")
XGB_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("select_features", XGB_COLUMN_SELECTOR),
        (
            "cast_categories",
            FunctionTransformer(
                cast_categories,
                kw_args={"category_map": XGB_CATEGORY_MAP},
            ),
        ),
        (
            "model",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="error",
                tree_method="hist",
                enable_categorical=True,
                random_state=42,
                max_depth=2,
                subsample=0.8997151877470133,
                colsample_bytree=0.947870951704094,
                max_bin=128,
                max_cat_to_onehot=1,
                min_child_weight=0.43593761758783667,
                gamma=0.19386553702404355,
                learning_rate=0.005065733140843277,
                reg_alpha=9.055936662898043e-06,
                reg_lambda=3.803083994619519,
                n_estimators=3928,
            ),
        ),
    ]
)


class XGBTrainer(Trainer):
    """Full-data trainer for xgb."""

    model_name: ClassVar[ModelType] = "xgb"
    model_version: ClassVar[str] = "xgb_v2"
    pipeline_template: ClassVar[Pipeline] = XGB_PIPELINE
