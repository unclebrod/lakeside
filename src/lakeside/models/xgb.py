"""Configure features, training, and tuning for XGBoost."""

from typing import Any, ClassVar

import polars as pl
from optuna.trial import BaseTrial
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
    """Fit and predict using the pipeline for XGBoost."""

    model_name: ClassVar[ModelType] = "xgb"
    model_version: ClassVar[str] = "xgb_v2"
    pipeline_template: ClassVar[Pipeline] = XGB_PIPELINE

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
        preprocessor = self.pipeline[:-1]
        estimator = self.pipeline.named_steps["model"]
        X_train_transformed = preprocessor.fit_transform(X, y)
        X_val_transformed = preprocessor.transform(X_val)
        estimator.fit(X_train_transformed, y, eval_set=[(X_val_transformed, y_val)], verbose=False)
        self.n_estimators_ = estimator.best_iteration + 1


def xgb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for XGBoost."""
    return {
        # Static parameters that are not tuned
        "n_estimators": 10_000,
        "early_stopping_rounds": 100,
        "random_state": trial.suggest_categorical("random_state", [seed]),
        "objective": trial.suggest_categorical("objective", ["binary:logistic"]),
        "tree_method": trial.suggest_categorical("tree_method", ["hist"]),
        "enable_categorical": trial.suggest_categorical("enable_categorical", [True]),
        "eval_metric": ["error", "logloss"],  # records both, but will stop on log loss
        # Hyperparameters to be tuned by Optuna
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "subsample": trial.suggest_float("subsample", 0.8, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.8, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [96, 128, 160]),
        "max_cat_to_onehot": trial.suggest_categorical("max_cat_to_onehot", [1, 4]),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.01, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.5, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 0.1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100.0, log=True),
    }
