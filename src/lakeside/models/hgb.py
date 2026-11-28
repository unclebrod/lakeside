"""Configure features, training, and tuning for histogram gradient boosting."""

from typing import Any, ClassVar

import polars as pl
from optuna.trial import BaseTrial
from sklearn import config_context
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
    """Fit and predict using the pipeline for histogram gradient boosting."""

    model_name: ClassVar[ModelType] = "hgb"
    model_version: ClassVar[str] = "hgb_v1"
    pipeline_template: ClassVar[Pipeline] = HGB_PIPELINE

    def _fit_pipeline(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        *,
        X_val: pl.DataFrame | None = None,
        y_val: pl.Series | None = None,
    ) -> None:
        if X_val is None or y_val is None:
            super()._fit_pipeline(X, y)
            return
        with config_context(enable_metadata_routing=True):
            self.pipeline.set_params(transform_input=["X_val"])
            self.pipeline.named_steps["model"].set_fit_request(X_val=True, y_val=True)
            self.pipeline.fit(X, y, X_val=X_val, y_val=y_val)
        self.n_estimators_ = self.pipeline.named_steps["model"].n_iter_


def hgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for histogram gradient boosting."""
    return {
        # Static parameters that are not tuned
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "loss": trial.suggest_categorical("loss", ["log_loss"]),
        "categorical_features": trial.suggest_categorical("categorical_features", ["from_dtype"]),
        "early_stopping": trial.suggest_categorical("early_stopping", [True]),
        "scoring": trial.suggest_categorical("scoring", ["loss"]),
        "max_iter": trial.suggest_categorical("max_iter", [5_000]),
        "n_iter_no_change": trial.suggest_categorical("n_iter_no_change", [100]),
        "tol": trial.suggest_categorical("tol", [1e-7]),
        "max_depth": trial.suggest_categorical("max_depth", [None]),
        # Hyperparameters to be tuned by Optuna
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 3, 20, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1.0, 100.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.8, 1.0),
        "max_bins": trial.suggest_categorical("max_bins", [128, 255]),
    }
