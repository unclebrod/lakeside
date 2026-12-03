"""Configure features, training, and tuning for multilayer perceptron classification."""

from copy import deepcopy
from typing import Any, ClassVar, Self

import numpy as np
import polars as pl
from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.transformers import RelativePriceTransformer
from lakeside.types import ModelType

MLP_FEATURE_COLUMNS = [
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
MLP_CATEGORICAL_COLUMNS = [
    "Channel",
    "DepositType",
    "LoyaltyTier",
    "GuestRegion",
    "ArrivalMonth",
    "ArrivalSeason",
]
# Leave binary indicators on their original 0/1 scale, like the one-hot columns.
MLP_BINARY_COLUMNS = [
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
MLP_NUMERIC_COLUMNS = [
    column
    for column in MLP_FEATURE_COLUMNS
    if column not in MLP_CATEGORICAL_COLUMNS and column not in MLP_BINARY_COLUMNS
]
MLP_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            MLP_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
            MLP_CATEGORICAL_COLUMNS,
        ),
        ("binary", "passthrough", MLP_BINARY_COLUMNS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
MLP_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("relative_price", RelativePriceTransformer()),
        ("preprocess", MLP_PREPROCESSOR),
        (
            "model",
            MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="tanh",
                solver="adam",
                max_iter=91,
                random_state=42,
                early_stopping=False,
                shuffle=True,
                alpha=0.13754575080437065,
                learning_rate_init=0.0004236442776509794,
                batch_size=64,
            ),
        ),
    ]
)


class MLPTrainer(Trainer):
    """Fit and predict using the pipeline for multilayer perceptron classification."""

    model_name: ClassVar[ModelType] = "mlp"
    model_version: ClassVar[str] = "mlp_v1"
    pipeline_template: ClassVar[Pipeline] = MLP_PIPELINE

    def set_params(self, params: dict[str, Any]) -> Self:
        """Normalize saved epoch and layer settings, apply parameters, and return this trainer."""
        params = dict(params)
        if "best_epoch" in params:
            params["max_iter"] = int(params.pop("best_epoch"))
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        return super().set_params(params)

    def _fit_pipeline(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        *,
        X_val: pl.DataFrame | None = None,
        y_val: pl.Series | None = None,
    ) -> None:
        if X_val is not None and y_val is not None:
            self._fit_with_validation(X, y, X_val, y_val)
            return
        preprocessor = self.pipeline[:-1]
        estimator = self.pipeline.named_steps["model"]
        X_transformed = preprocessor.fit_transform(X, y)
        targets = y.to_numpy()
        classes = np.unique(targets)
        for _ in range(estimator.max_iter):
            estimator.partial_fit(X_transformed, targets, classes=classes)

    def _fit_with_validation(
        self,
        X: pl.DataFrame,
        y: pl.Series,
        X_val: pl.DataFrame,
        y_val: pl.Series,
        *,
        max_epochs: int = 1_000,
        patience: int = 30,
        min_delta: float = 1e-4,
    ) -> None:
        preprocessor = self.pipeline[:-1]
        estimator = self.pipeline.named_steps["model"]

        X_train = preprocessor.fit_transform(X, y)
        X_val_transformed = preprocessor.transform(X_val)

        y_train = y.to_numpy()
        y_val_array = y_val.to_numpy()
        classes = np.unique(y_train)

        best_loss = float("inf")
        patience_reference = float("inf")
        best_estimator = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(1, max_epochs + 1):
            estimator.partial_fit(
                X_train,
                y_train,
                classes=classes,
            )

            probabilities = estimator.predict_proba(X_val_transformed)
            val_loss = log_loss(
                y_val_array,
                probabilities,
                labels=estimator.classes_,
            )

            if not np.isfinite(val_loss):
                raise ValueError("Non-finite MLP validation loss")

            # Preserve the actual best model, including small improvements.
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_estimator = deepcopy(estimator)

            # Reset patience only after a meaningful improvement.
            if val_loss < patience_reference - min_delta:
                patience_reference = val_loss
                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= patience:
                break

        self.pipeline.set_params(model=best_estimator)
        self.best_epoch_ = best_epoch


def mlp_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for multilayer perceptron classification."""
    n_layers = trial.suggest_int("n_layers", 1, 3)
    return {
        # Static parameters that are not tuned
        "solver": trial.suggest_categorical("solver", ["adam"]),
        "early_stopping": trial.suggest_categorical("early_stopping", [False]),
        "shuffle": trial.suggest_categorical("shuffle", [True]),
        "random_state": trial.suggest_categorical("random_state", [seed]),
        # Hyperparameters to be tuned by Optuna
        "hidden_layer_sizes": tuple(
            trial.suggest_categorical(f"units_layer_{i}", [32, 64, 128]) for i in range(n_layers)
        ),
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
        "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
    }
