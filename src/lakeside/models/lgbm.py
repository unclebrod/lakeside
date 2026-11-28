"""lgbm.py"""

from typing import ClassVar

import polars as pl
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from lakeside.engineer import (
    add_reservation_context,
    cast_cats_to_int,
    extract_booking_id_parts,
    feature_engineer,
)
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

LGBM_FEATURE_COLUMNS = [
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
LGBM_CATEGORY_MAP = {
    "Channel": ["Direct", "OTA", "Corporate", "TravelAgent"],
    "DepositType": ["Partial", "NoDeposit", "NonRefundable"],
    "LoyaltyTier": ["Gold", "Standard", "Silver"],
    "GuestRegion": ["North", "West", "Overseas", "South", "East"],
    "ArrivalMonth": list(range(1, 13)),
    "ArrivalSeason": ["Winter", "Spring", "Summer", "Fall"],
}
LGBM_CATEGORICAL_COLUMNS = list(LGBM_CATEGORY_MAP.keys())
LGBM_COLUMN_SELECTOR = ColumnTransformer(
    transformers=[("features", "passthrough", LGBM_FEATURE_COLUMNS)],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="polars")
LGBM_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("select_features", LGBM_COLUMN_SELECTOR),
        (
            "cast_cats_to_int",
            FunctionTransformer(
                cast_cats_to_int,
                kw_args={"category_map": LGBM_CATEGORY_MAP},
            ),
        ),
        (
            "model",
            LGBMClassifier(
                zero_as_missing=False,
                random_state=42,
                objective="binary",
                boosting_type="gbdt",
                metric="binary_logloss",
                n_estimators=956,
                first_metric_only=True,
                max_depth=-1,
                n_jobs=-1,
                verbosity=-1,
                subsample_freq=1,
                learning_rate=0.009748702808358682,
                num_leaves=10,
                min_child_samples=10,
                subsample=0.7497910836028688,
                colsample_bytree=0.7270905670940792,
                reg_alpha=2.387701978094045e-07,
                reg_lambda=0.012657927197658429,
                min_split_gain=0.8542848713566802,
                max_bin=255,
                cat_smooth=1.224839497199634e-05,
                cat_l2=0.0002817027332691769,
            ),
        ),
    ]
)


class LGBMTrainer(Trainer):
    """Full-data trainer for lgbm."""

    model_name: ClassVar[ModelType] = "lgbm"
    model_version: ClassVar[str] = "lgbm_v3"
    pipeline_template: ClassVar[Pipeline] = LGBM_PIPELINE

    def _fit_pipeline(self, X: pl.DataFrame, y: pl.Series) -> None:
        self.pipeline.fit(X, y, model__categorical_feature=LGBM_CATEGORICAL_COLUMNS)
