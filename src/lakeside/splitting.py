"""Generate stratified cross-validation folds that keep reservations together."""

from collections.abc import Generator
from dataclasses import dataclass

import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from lakeside.constants import TARGET_COLUMN


@dataclass(slots=True, kw_only=True)
class Split[T]:
    """Hold training, test, and optional validation partitions of a single data type."""

    train: T
    test: T
    val: T | None = None


@dataclass(slots=True, kw_only=True)
class TrainTestValSplit:
    """Pair feature and target partitions with their cross-validation fold number."""

    fold: int
    X: Split[pl.DataFrame]
    y: Split[pl.Series]


def generate_train_test_val_split(
    *,
    frame: pl.DataFrame,
    seed: int,
    include_val: bool = True,
    group_column: str = "BookingReservation",
) -> Generator[TrainTestValSplit]:
    """Yield reservation-grouped stratified folds with optional inner validation partitions."""
    X = frame.drop(TARGET_COLUMN)
    y = frame[TARGET_COLUMN]

    # Outer split gives us broad train/test splits
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    # This is roughly an 80/20 split - we'll split dev again to get a validation set
    for fold, (dev_index, test_index) in enumerate(outer_cv.split(X, y, groups=X[group_column])):
        X_dev, X_test = X.gather(dev_index), X.gather(test_index)
        y_dev, y_test = y.gather(dev_index), y.gather(test_index)

        if not include_val:
            yield TrainTestValSplit(
                fold=fold,
                X=Split(train=X_dev, test=X_test, val=None),
                y=Split(train=y_dev, test=y_test, val=None),
            )
            continue

        # Then, we split the training set further for validation within the fold
        # Using about 1/8 of the dev set gives us something like a 70/10/20 split for train/val/test
        inner_cv = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + fold + 1)
        train_index, val_index = next(inner_cv.split(X_dev, y_dev, groups=X_dev[group_column]))

        X_train, X_val = X_dev.gather(train_index), X_dev.gather(val_index)
        y_train, y_val = y_dev.gather(train_index), y_dev.gather(val_index)

        yield TrainTestValSplit(
            fold=fold,
            X=Split(train=X_train, test=X_test, val=X_val),
            y=Split(train=y_train, test=y_test, val=y_val),
        )
