"""hgb.py"""

from typing import ClassVar

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from lakeside.engineer import add_reservation_context, cast_categories, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

HGB_FEATURE_COLUMNS = [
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
HGB_CATEGORY_MAP = {
    "Channel": ["Direct", "OTA", "Corporate", "TravelAgent"],
    "DepositType": ["Partial", "NoDeposit", "NonRefundable"],
    "LoyaltyTier": ["Gold", "Standard", "Silver"],
    "GuestRegion": ["North", "West", "Overseas", "South", "East"],
    "ArrivalMonth": list(range(1, 13)),
    "ArrivalSeason": ["Winter", "Spring", "Summer", "Fall"],
}
HGB_COLUMN_SELECTOR = ColumnTransformer(
    transformers=[("features", "passthrough", HGB_FEATURE_COLUMNS)],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")
HGB_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("select_features", HGB_COLUMN_SELECTOR),
        (
            "cast_categories",
            FunctionTransformer(
                cast_categories,
                kw_args={"category_map": HGB_CATEGORY_MAP},
            ),
        ),
        (
            "model",
            HistGradientBoostingClassifier(
                max_iter=388,
                max_depth=None,
                random_state=42,
                loss="log_loss",
                categorical_features="from_dtype",
                early_stopping=False,
                scoring="loss",
                n_iter_no_change=100,
                tol=1e-07,
                learning_rate=0.03814187932264482,
                max_leaf_nodes=6,
                min_samples_leaf=6,
                l2_regularization=4.174867645475996,
                max_features=0.870342382473285,
                max_bins=255,
            ),
        ),
    ]
)


class HGBTrainer(Trainer):
    """Full-data trainer for hgb."""

    model_name: ClassVar[ModelType] = "hgb"
    model_version: ClassVar[str] = "hgb_v1"
    pipeline_template: ClassVar[Pipeline] = HGB_PIPELINE
