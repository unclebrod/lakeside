"""nb.py"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from lakeside.engineer import add_reservation_context, extract_booking_id_parts, feature_engineer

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
NB_PARAMS = {
    "var_smoothing": 1e-9,
}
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
        ("model", GaussianNB(**NB_PARAMS)),
    ]
)
