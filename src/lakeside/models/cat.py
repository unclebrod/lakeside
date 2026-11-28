"""Configure features, training, and tuning for CatBoost."""

from typing import Any, ClassVar

import polars as pl
from catboost import CatBoostClassifier
from optuna.trial import BaseTrial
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
    """Fit and predict using the pipeline for CatBoost."""

    model_name: ClassVar[ModelType] = "cat"
    model_version: ClassVar[str] = "cat_v1"
    pipeline_template: ClassVar[Pipeline] = CAT_PIPELINE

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
        estimator.fit(X_train_transformed, y, eval_set=(X_val_transformed, y_val.to_numpy()), verbose=False)
        self.n_estimators_ = estimator.get_best_iteration() + 1


def cat_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for CatBoost."""
    return {
        # Static parameters that are not tuned
        "random_seed": trial.suggest_categorical("random_seed", [seed]),
        "task_type": trial.suggest_categorical("task_type", ["CPU"]),
        "loss_function": trial.suggest_categorical("loss_function", ["Logloss"]),
        "eval_metric": trial.suggest_categorical("eval_metric", ["Logloss"]),
        "grow_policy": trial.suggest_categorical("grow_policy", ["SymmetricTree"]),
        "iterations": trial.suggest_categorical("iterations", [10_000]),
        "early_stopping_rounds": trial.suggest_categorical("early_stopping_rounds", [100]),
        "use_best_model": trial.suggest_categorical("use_best_model", [True]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian"]),
        "thread_count": trial.suggest_categorical("thread_count", [-1]),
        "allow_writing_files": trial.suggest_categorical("allow_writing_files", [False]),
        "verbose": trial.suggest_categorical("verbose", [False]),
        # Hyperparameters to be tuned by Optuna
        "depth": trial.suggest_int("depth", 2, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.0001, 1.0, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
        "rsm": trial.suggest_float("rsm", 0.5, 1.0),
        "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 4, 8, 16]),
    }
