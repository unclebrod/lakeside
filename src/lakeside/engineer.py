"""Derive booking features, reservation summaries, and categorical representations."""

import math

import polars as pl


def extract_booking_id_parts(frame: pl.DataFrame) -> pl.DataFrame:
    """Extract the booking prefix, reservation identifier, and room number from BookingId."""
    return (
        frame.with_columns(
            # Booking ID is formatted like `B-<reservation>-<room>`
            # Rooms in the same reservation share the middle number
            __booking_id_split=pl.col("BookingId").str.split("-")
        )
        .with_columns(
            BookingLetter=pl.col("__booking_id_split").list.get(0, null_on_oob=True).cast(pl.Utf8),
            BookingReservation=pl.col("__booking_id_split").list.get(1, null_on_oob=True).cast(pl.Utf8),
            BookingRoom=pl.col("__booking_id_split").list.get(2, null_on_oob=True).cast(pl.Int64),
        )
        .drop("__booking_id_split")
    )


def feature_engineer(frame: pl.DataFrame) -> pl.DataFrame:
    """Add booking ratios, totals, cyclic month features, history measures, and missing-value indicators."""
    month_angle = (pl.col("ArrivalMonth") - 1) * (2 * math.pi / 12)
    return frame.with_columns(
        LeadTimeDaysLog=pl.col("LeadTimeDays").log1p(),
        ArrivalSeason=pl.when(pl.col("ArrivalMonth").is_in([1, 2, 3]))
        .then(pl.lit("Winter"))
        .when(pl.col("ArrivalMonth").is_in([4, 5, 6]))
        .then(pl.lit("Spring"))
        .when(pl.col("ArrivalMonth").is_in([7, 8, 9]))
        .then(pl.lit("Summer"))
        .otherwise(pl.lit("Fall")),
        SpecialRequestsPerPerson=pl.col("SpecialRequests") / pl.col("PartySize"),
        RoomRateUSDPerPerson=pl.col("RoomRateUSD") / pl.col("PartySize"),
        TotalRoomRateUSD=pl.col("RoomRateUSD") * pl.col("Nights"),
        TotalGuestNights=pl.col("Nights") * pl.col("PartySize"),
        LeadTimeDaysAndNights=pl.col("LeadTimeDays") + pl.col("Nights"),
        PriorStaysWithoutCancellations=pl.col("PriorStays") - pl.col("PriorCancellations"),
        ArrivalMonthSin=month_angle.sin(),
        ArrivalMonthCos=month_angle.cos(),
        DepositTypeNull=pl.col("DepositType").is_null().cast(pl.Int8),
        RoomRateUSDNull=pl.col("RoomRateUSD").is_null().cast(pl.Int8),
        SpecialRequestsNull=pl.col("SpecialRequests").is_null().cast(pl.Int8),
        LoyaltyTierNull=pl.col("LoyaltyTier").is_null().cast(pl.Int8),
        AnyPriorStay=(pl.col("PriorStays") > 0).cast(pl.Int8),
        AnyPriorCancellation=(pl.col("PriorCancellations") > 0).cast(pl.Int8),
        BoundedHistoryScore=pl.col("PriorCancellations")
        / (pl.sum_horizontal("PriorStays", "PriorCancellations", pl.lit(1))),
    ).with_columns(
        TotalRoomRateUSDPerPerson=pl.col("TotalRoomRateUSD") / pl.col("PartySize"),
        MissingFieldCount=pl.sum_horizontal(
            "DepositTypeNull", "RoomRateUSDNull", "SpecialRequestsNull", "LoyaltyTierNull"
        ),
    )


def add_reservation_context(frame: pl.DataFrame) -> pl.DataFrame:
    """Add reservation summaries and room-level deviations using rows in the supplied frame."""
    return frame.with_columns(
        ReservationRoomCount=pl.col("BookingReservation").len().over("BookingReservation"),
        ReservationMeanRate=pl.col("RoomRateUSD").mean().over("BookingReservation"),
        ReservationMaxRate=pl.col("RoomRateUSD").max().over("BookingReservation"),
        ReservationMinRate=pl.col("RoomRateUSD").min().over("BookingReservation"),
        ReservationMeanLeadTimeDays=pl.col("LeadTimeDays").mean().over("BookingReservation"),
        TotalBookedGuests=pl.col("PartySize").sum().over("BookingReservation"),
        TotalRoomNights=pl.col("Nights").sum().over("BookingReservation"),
    ).with_columns(
        SingleRoomReservation=(pl.col("ReservationRoomCount") == 1).cast(pl.Int8),
        RateMinusReservationMean=pl.col("RoomRateUSD") - pl.col("ReservationMeanRate"),
        LeadTimeMinusReservationMean=pl.col("LeadTimeDays") - pl.col("ReservationMeanLeadTimeDays"),
    )


def cast_categories(frame: pl.DataFrame, category_map: dict[str, list]) -> pl.DataFrame:
    """Cast selected columns to string-backed enums with explicitly ordered categories."""
    return frame.with_columns(
        pl.col(column).cast(pl.String).cast(pl.Enum([str(value) for value in categories]))
        for column, categories in category_map.items()
    )


def cast_cats_to_string(frame: pl.DataFrame, categorical_columns: list[str]) -> pl.DataFrame:
    """Cast the specified categorical columns to strings while preserving nulls."""
    return frame.with_columns(pl.col(column).cast(pl.String) for column in categorical_columns)


def cast_cats_to_int(frame: pl.DataFrame, category_map: dict[str, list]) -> pl.DataFrame:
    """Encode selected categories as Int32 codes using the supplied category order."""
    return frame.with_columns(
        pl.col(column).cast(pl.String).cast(pl.Enum([str(value) for value in categories])).to_physical().cast(pl.Int32)
        for column, categories in category_map.items()
    )
