"""Load competition training, test, and submission data as Polars frames."""

import polars as pl

from lakeside.paths import DATA_DIR


def load_train() -> pl.DataFrame:
    """Read labeled booking data from train.csv into a Polars frame."""
    return pl.read_csv(DATA_DIR / "train.csv")


def load_test() -> pl.DataFrame:
    """Read unlabeled booking data from test.csv into a Polars frame."""
    return pl.read_csv(DATA_DIR / "test.csv")


def load_sample_submission() -> pl.DataFrame:
    """Read the competition submission template into a Polars frame."""
    return pl.read_csv(DATA_DIR / "sample_submission.csv")
