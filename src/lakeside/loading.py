"""loading.py"""

import polars as pl

from lakeside.paths import DATA_DIR


def load_train() -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / "train.csv")


def load_test() -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / "test.csv")


def load_sample_submission() -> pl.DataFrame:
    return pl.read_csv(DATA_DIR / "sample_submission.csv")
