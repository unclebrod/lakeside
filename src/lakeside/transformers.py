"""Learn grouped price and lead-time medians for relative booking features."""

from typing import Self

import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin


class RelativePriceTransformer(BaseEstimator, TransformerMixin):
    """Learn grouped medians and derive relative room-rate and lead-time features."""

    def fit(self, X: pl.DataFrame, y: pl.Series | None = None) -> Self:
        """Learn room-rate and lead-time medians for individual categories and category pairs."""
        self.month_by_channel_ = X.group_by("ArrivalMonth", "Channel").agg(
            MonthChannelMedianRate=pl.col("RoomRateUSD").median(),
            MonthChannelMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.month_by_deposit_type_ = X.group_by("ArrivalMonth", "DepositType").agg(
            MonthDepositTypeMedianRate=pl.col("RoomRateUSD").median(),
            MonthDepositTypeMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.month_by_loyalty_tier_ = X.group_by("ArrivalMonth", "LoyaltyTier").agg(
            MonthLoyaltyTierMedianRate=pl.col("RoomRateUSD").median(),
            MonthLoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.month_by_guest_region_ = X.group_by("ArrivalMonth", "GuestRegion").agg(
            MonthGuestRegionMedianRate=pl.col("RoomRateUSD").median(),
            MonthGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.deposit_type_by_channel_ = X.group_by("DepositType", "Channel").agg(
            DepositTypeChannelMedianRate=pl.col("RoomRateUSD").median(),
            DepositTypeChannelMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.deposit_type_by_loyalty_tier_ = X.group_by("DepositType", "LoyaltyTier").agg(
            DepositTypeLoyaltyTierMedianRate=pl.col("RoomRateUSD").median(),
            DepositTypeLoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.deposit_type_by_guest_region_ = X.group_by("DepositType", "GuestRegion").agg(
            DepositTypeGuestRegionMedianRate=pl.col("RoomRateUSD").median(),
            DepositTypeGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.loyalty_tier_by_channel_ = X.group_by("LoyaltyTier", "Channel").agg(
            LoyaltyTierChannelMedianRate=pl.col("RoomRateUSD").median(),
            LoyaltyTierChannelMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.loyalty_tier_by_guest_region_ = X.group_by("LoyaltyTier", "GuestRegion").agg(
            LoyaltyTierGuestRegionMedianRate=pl.col("RoomRateUSD").median(),
            LoyaltyTierGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.channel_by_guest_region_ = X.group_by("Channel", "GuestRegion").agg(
            ChannelGuestRegionMedianRate=pl.col("RoomRateUSD").median(),
            ChannelGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.month_ = X.group_by("ArrivalMonth").agg(
            MonthMedianRate=pl.col("RoomRateUSD").median(),
            MonthMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.channel_ = X.group_by("Channel").agg(
            ChannelMedianRate=pl.col("RoomRateUSD").median(),
            ChannelMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.deposit_type_ = X.group_by("DepositType").agg(
            DepositTypeMedianRate=pl.col("RoomRateUSD").median(),
            DepositTypeMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.loyalty_tier_ = X.group_by("LoyaltyTier").agg(
            LoyaltyTierMedianRate=pl.col("RoomRateUSD").median(),
            LoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        self.guest_region_ = X.group_by("GuestRegion").agg(
            GuestRegionMedianRate=pl.col("RoomRateUSD").median(),
            GuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays").median(),
        )
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Add deviations from fitted group medians while preserving row order and removing intermediate columns."""
        return (
            X.join(
                self.deposit_type_by_loyalty_tier_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["DepositType", "LoyaltyTier"],
            )
            .join(
                self.deposit_type_by_guest_region_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["DepositType", "GuestRegion"],
            )
            .join(
                self.deposit_type_by_channel_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["DepositType", "Channel"],
            )
            .join(
                self.loyalty_tier_by_channel_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["LoyaltyTier", "Channel"],
            )
            .join(
                self.loyalty_tier_by_guest_region_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["LoyaltyTier", "GuestRegion"],
            )
            .join(
                self.channel_by_guest_region_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["Channel", "GuestRegion"],
            )
            .join(
                self.month_by_channel_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["ArrivalMonth", "Channel"],
            )
            .join(
                self.month_by_guest_region_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["ArrivalMonth", "GuestRegion"],
            )
            .join(
                self.month_by_deposit_type_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["ArrivalMonth", "DepositType"],
            )
            .join(
                self.month_by_loyalty_tier_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["ArrivalMonth", "LoyaltyTier"],
            )
            .join(
                self.month_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["ArrivalMonth"],
            )
            .join(
                self.channel_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["Channel"],
            )
            .join(
                self.deposit_type_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["DepositType"],
            )
            .join(
                self.loyalty_tier_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["LoyaltyTier"],
            )
            .join(
                self.guest_region_,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                on=["GuestRegion"],
            )
            .with_columns(
                RateMinusMonthChannelMedianRate=pl.col("RoomRateUSD") - pl.col("MonthChannelMedianRate"),
                RateMinusMonthGuestRegionMedianRate=pl.col("RoomRateUSD") - pl.col("MonthGuestRegionMedianRate"),
                RateMinusMonthDepositTypeMedianRate=pl.col("RoomRateUSD") - pl.col("MonthDepositTypeMedianRate"),
                RateMinusMonthLoyaltyTierMedianRate=pl.col("RoomRateUSD") - pl.col("MonthLoyaltyTierMedianRate"),
                RateMinusDepositTypeChannelMedianRate=pl.col("RoomRateUSD") - pl.col("DepositTypeChannelMedianRate"),
                RateMinusDepositTypeGuestRegionMedianRate=pl.col("RoomRateUSD")
                - pl.col("DepositTypeGuestRegionMedianRate"),
                RateMinusDepositTypeLoyaltyTierMedianRate=pl.col("RoomRateUSD")
                - pl.col("DepositTypeLoyaltyTierMedianRate"),
                RateMinusLoyaltyTierChannelMedianRate=pl.col("RoomRateUSD") - pl.col("LoyaltyTierChannelMedianRate"),
                RateMinusLoyaltyTierGuestRegionMedianRate=pl.col("RoomRateUSD")
                - pl.col("LoyaltyTierGuestRegionMedianRate"),
                RateMinusChannelGuestRegionMedianRate=pl.col("RoomRateUSD") - pl.col("ChannelGuestRegionMedianRate"),
                RateMinusMonthMedianRate=pl.col("RoomRateUSD") - pl.col("MonthMedianRate"),
                RateMinusChannelMedianRate=pl.col("RoomRateUSD") - pl.col("ChannelMedianRate"),
                RateMinusDepositTypeMedianRate=pl.col("RoomRateUSD") - pl.col("DepositTypeMedianRate"),
                RateMinusLoyaltyTierMedianRate=pl.col("RoomRateUSD") - pl.col("LoyaltyTierMedianRate"),
                RateMinusGuestRegionMedianRate=pl.col("RoomRateUSD") - pl.col("GuestRegionMedianRate"),
                LeadTimeDaysMinusMonthChannelMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("MonthChannelMedianLeadTimeDays"),
                LeadTimeDaysMinusMonthGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("MonthGuestRegionMedianLeadTimeDays"),
                LeadTimeDaysMinusMonthDepositTypeMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("MonthDepositTypeMedianLeadTimeDays"),
                LeadTimeDaysMinusMonthLoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("MonthLoyaltyTierMedianLeadTimeDays"),
                LeadTimeDaysMinusDepositTypeChannelMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("DepositTypeChannelMedianLeadTimeDays"),
                LeadTimeDaysMinusDepositTypeGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("DepositTypeGuestRegionMedianLeadTimeDays"),
                LeadTimeDaysMinusDepositTypeLoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("DepositTypeLoyaltyTierMedianLeadTimeDays"),
                LeadTimeDaysMinusLoyaltyTierChannelMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("LoyaltyTierChannelMedianLeadTimeDays"),
                LeadTimeDaysMinusLoyaltyTierGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("LoyaltyTierGuestRegionMedianLeadTimeDays"),
                LeadTimeDaysMinusChannelGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("ChannelGuestRegionMedianLeadTimeDays"),
                LeadTimeDaysMinusMonthMedianLeadTimeDays=pl.col("LeadTimeDays") - pl.col("MonthMedianLeadTimeDays"),
                LeadTimeDaysMinusChannelMedianLeadTimeDays=pl.col("LeadTimeDays") - pl.col("ChannelMedianLeadTimeDays"),
                LeadTimeDaysMinusDepositTypeMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("DepositTypeMedianLeadTimeDays"),
                LeadTimeDaysMinusLoyaltyTierMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("LoyaltyTierMedianLeadTimeDays"),
                LeadTimeDaysMinusGuestRegionMedianLeadTimeDays=pl.col("LeadTimeDays")
                - pl.col("GuestRegionMedianLeadTimeDays"),
            )
            .drop(
                "MonthChannelMedianRate",
                "MonthChannelMedianLeadTimeDays",
                "MonthGuestRegionMedianRate",
                "MonthGuestRegionMedianLeadTimeDays",
                "MonthDepositTypeMedianRate",
                "MonthDepositTypeMedianLeadTimeDays",
                "MonthLoyaltyTierMedianRate",
                "MonthLoyaltyTierMedianLeadTimeDays",
                "DepositTypeChannelMedianRate",
                "DepositTypeChannelMedianLeadTimeDays",
                "DepositTypeGuestRegionMedianRate",
                "DepositTypeGuestRegionMedianLeadTimeDays",
                "DepositTypeLoyaltyTierMedianRate",
                "DepositTypeLoyaltyTierMedianLeadTimeDays",
                "LoyaltyTierChannelMedianRate",
                "LoyaltyTierChannelMedianLeadTimeDays",
                "LoyaltyTierGuestRegionMedianRate",
                "LoyaltyTierGuestRegionMedianLeadTimeDays",
                "ChannelGuestRegionMedianRate",
                "ChannelGuestRegionMedianLeadTimeDays",
                "MonthMedianRate",
                "MonthMedianLeadTimeDays",
                "ChannelMedianRate",
                "ChannelMedianLeadTimeDays",
                "DepositTypeMedianRate",
                "DepositTypeMedianLeadTimeDays",
                "LoyaltyTierMedianRate",
                "LoyaltyTierMedianLeadTimeDays",
                "GuestRegionMedianRate",
                "GuestRegionMedianLeadTimeDays",
            )
        )
