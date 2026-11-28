"""Configure features, training, and tuning for Gaussian naive Bayes."""

from typing import Any, ClassVar

from optuna.trial import BaseTrial
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer
from lakeside.trainer import Trainer
from lakeside.types import ModelType

NB_FEATURE_COLUMNS = [
    "RoomRateUSD",
    "PartySize",
    "Nights",
    "IsWeekendStay",
    "SpecialRequests",
    "PriorStays",
    "PriorCancellations",
    "ParkingRequested",
    "LeadTimeDaysLog",
    "BookingRoom",
    "SpecialRequestsPerPerson",
    "RoomRateUSDPerPerson",
    "TotalGuestNights",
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
]
NB_PREPROCESSOR = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            NB_FEATURE_COLUMNS,
        ),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
).set_output(transform="polars")
NB_PIPELINE = Pipeline(
    [
        ("extract_booking_id_parts", FunctionTransformer(extract_booking_id_parts)),
        ("feature_engineer", FunctionTransformer(feature_engineer)),
        ("reservation_context", FunctionTransformer(add_reservation_context)),
        ("preprocess", NB_PREPROCESSOR),
        ("model", GaussianNB(var_smoothing=0.13254884206451145, priors=None)),
    ]
)


class NBTrainer(Trainer):
    """Fit and predict using the pipeline for Gaussian naive Bayes."""

    model_name: ClassVar[ModelType] = "nb"
    model_version: ClassVar[str] = "nb_v2"
    pipeline_template: ClassVar[Pipeline] = NB_PIPELINE


def nb_params(trial: BaseTrial, seed: int) -> dict[str, Any]:
    """Suggest Optuna parameters for Gaussian naive Bayes."""
    _ = seed
    return {
        # Static parameters that are not tuned
        "priors": trial.suggest_categorical("priors", [None]),
        # Hyperparameters to be tuned by Optuna
        "var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1.0, log=True),
    }
