import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from typing import Any

    import altair as alt
    import marimo as mo
    import polars as pl

    from lakeside.loading import load_test, load_train
    from lakeside.models.registry import ENSEMBLE_TRAINER_MAP, MODEL_TRAINER_MAP
    from lakeside.paths import OUTPUT_DIR

    return (
        Any,
        ENSEMBLE_TRAINER_MAP,
        MODEL_TRAINER_MAP,
        OUTPUT_DIR,
        alt,
        load_test,
        load_train,
        mo,
        pl,
    )


@app.cell
def _(alt):
    alt.renderers.set_embed_options(theme="fivethirtyeight")  # fmt: skip


@app.cell
def _(alt, pl):
    def plot_null_count(frame: pl.DataFrame) -> alt.LayerChart:
        source = (
            frame.null_count()
            .unpivot(variable_name="Column", value_name="NullCount")
            .with_columns(PercentNull=pl.col("NullCount") / max(frame.height, 1))
        )

        base = alt.Chart(source).encode(
            x=alt.X(
                "PercentNull:Q",
                title="Missing values",
                axis=alt.Axis(format=".0%", tickCount=5),
                scale=alt.Scale(domain=[0, 1], nice=False),
            ),
            y=alt.Y(
                "Column:N",
                title=None,
                sort=alt.SortField(field="PercentNull", order="descending"),
            ),
            tooltip=[
                alt.Tooltip("Column:N", title="Column"),
                alt.Tooltip("NullCount:Q", title="Missing rows", format=","),
                alt.Tooltip("PercentNull:Q", title="Percent missing", format=".1%"),
            ],
        )

        bars = base.mark_bar()

        labels = base.mark_text(
            align="left",
            dx=5,
        ).encode(text=alt.Text("PercentNull:Q", format=".1%"))

        return (
            (bars + labels)
            .properties(
                width="container",
                height=alt.Step(24),
                title=alt.Title(
                    "Missing values by column",
                    subtitle=f"Share of {frame.height:,} rows containing null values",
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                labelFontSize=12,
                titleFontSize=12,
                domain=False,
                tickSize=0,
            )
            .configure_axisX(gridColor="#EEEEEE", titlePadding=12)
            .configure_axisY(grid=False, labelPadding=8)
        )

    return (plot_null_count,)


@app.cell
def _(alt, pl):
    def plot_correlation(frame: pl.DataFrame) -> alt.Chart:
        """Plot pairwise correlations between numeric features as a heatmap."""
        numeric = frame.select(
            "RoomRateUSD",
            "SpecialRequests",
            "LeadTimeDays",
            "PartySize",
            "Nights",
            "IsWeekendStay",
            "PriorStays",
            "PriorCancellations",
            "ParkingRequested",
            "Canceled",
        ).drop_nulls()
        columns = numeric.columns
        source = (
            numeric.corr()
            .with_columns(pl.Series("RowFeature", columns))
            .unpivot(
                index="RowFeature",
                variable_name="ColumnFeature",
                value_name="Correlation",
            )
            .with_columns(pl.col("Correlation").fill_nan(None))
        )

        return (
            alt.Chart(source)
            .mark_rect()
            .encode(
                x=alt.X(
                    "ColumnFeature:N",
                    sort=columns,
                    title=None,
                    axis=alt.Axis(labelAngle=-45, labelLimit=200),
                ),
                y=alt.Y(
                    "RowFeature:N",
                    sort=columns,
                    title=None,
                    axis=alt.Axis(labelLimit=200),
                ),
                color=alt.Color(
                    "Correlation:Q",
                    scale=alt.Scale(domain=[-1, 1], domainMid=0),
                    title="Correlation",
                ),
                tooltip=[
                    alt.Tooltip("RowFeature:N", title="Row"),
                    alt.Tooltip("ColumnFeature:N", title="Column"),
                    alt.Tooltip("Correlation:Q", format=".3f"),
                ],
            )
            .properties(
                width="container",
                height=alt.Step(30),
                title="Numeric feature correlations",
            )
            .configure_view(stroke=None)
        )

    return (plot_correlation,)


@app.cell
def _(alt, pl):
    def plot_category_cancelations(
        frame: pl.DataFrame,
        column: str,
    ) -> alt.LayerChart:
        """Plot cancellation rates by category, ordered from highest to lowest."""
        source = (
            frame.group_by(column)
            .agg(
                CancellationRate=pl.col("Canceled").mean(),
                Bookings=pl.len(),
            )
            .select(
                pl.col(column).cast(pl.String).fill_null("(Missing)").alias("Category"),
                "CancellationRate",
                "Bookings",
            )
        )

        base = alt.Chart(source).encode(
            x=alt.X(
                "CancellationRate:Q",
                title="Cancellation rate",
                scale=alt.Scale(domain=[0, 1], nice=False),
                axis=alt.Axis(format=".0%", tickCount=5),
            ),
            y=alt.Y(
                "Category:N",
                title=None,
                sort="-x",
                axis=alt.Axis(labelLimit=250),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title=column),
                alt.Tooltip("Bookings:Q", title="Bookings", format=","),
                alt.Tooltip(
                    "CancellationRate:Q",
                    title="Cancellation rate",
                    format=".1%",
                ),
            ],
        )

        bars = base.mark_bar()

        labels = base.mark_text(
            align="left",
            dx=5,
        ).encode(text=alt.Text("CancellationRate:Q", format=".1%"))

        return (
            (bars + labels)
            .properties(
                width="container",
                height=alt.Step(28),
                title=alt.Title(
                    f"Cancellation rate by {column}",
                    subtitle=f"Based on {frame.height:,} bookings",
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                domain=False,
                tickSize=0,
                labelFontSize=12,
                titleFontSize=12,
            )
            .configure_axisX(titlePadding=12)
            .configure_axisY(grid=False, labelPadding=8)
        )

    return (plot_category_cancelations,)


@app.cell
def _(alt, pl):
    def plot_categorical_distribution(
        frame: pl.DataFrame,
        column: str,
        *,
        normalize: bool = True,
    ) -> alt.Chart:
        """Compare category frequencies between stayed and canceled bookings."""
        source = (
            frame.filter(pl.col("Canceled").is_in([0, 1]))
            .select(
                Category=pl.col(column).cast(pl.String).fill_null("(Missing)"),
                Outcome=pl.when(pl.col("Canceled") == 1).then(pl.lit("Canceled")).otherwise(pl.lit("Stayed")),
            )
            .group_by("Category", "Outcome")
            .agg(Count=pl.len())
            .with_columns(
                Value=(pl.col("Count") / pl.col("Count").sum().over("Outcome") if normalize else pl.col("Count"))
            )
        )

        category_order = (
            source.group_by("Category")
            .agg(pl.col("Count").sum())
            .sort(["Count", "Category"], descending=[True, False])["Category"]
            .to_list()
        )

        return (
            alt.Chart(source)
            .mark_bar(
                cornerRadiusTopRight=3,
                cornerRadiusBottomRight=3,
            )
            .encode(
                x=alt.X(
                    "Value:Q",
                    title="Share within outcome" if normalize else "Bookings",
                    axis=alt.Axis(format=".0%" if normalize else ","),
                ),
                y=alt.Y(
                    "Category:N",
                    title=None,
                    sort=category_order,
                    axis=alt.Axis(labelLimit=250),
                ),
                yOffset=alt.YOffset(
                    "Outcome:N",
                    sort=["Stayed", "Canceled"],
                ),
                color=alt.Color(
                    "Outcome:N",
                    title="Booking outcome",
                    scale=alt.Scale(domain=["Stayed", "Canceled"]),
                ),
                tooltip=[
                    alt.Tooltip("Category:N", title=column),
                    alt.Tooltip("Outcome:N"),
                    alt.Tooltip("Count:Q", title="Bookings", format=","),
                    alt.Tooltip(
                        "Value:Q",
                        title="Share within outcome" if normalize else "Count",
                        format=".1%" if normalize else ",",
                    ),
                ],
            )
            .properties(
                width="container",
                height=alt.Step(44),
                title=alt.Title(
                    f"Distribution of {column} by booking outcome",
                    subtitle="Categories ordered by total booking count",
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                domain=False,
                tickSize=0,
                labelFontSize=12,
                titleFontSize=12,
            )
            .configure_axisX(titlePadding=12)
            .configure_axisY(grid=False, labelPadding=8)
        )

    return (plot_categorical_distribution,)


@app.cell
def _(alt, pl):
    def plot_numeric_distribution(
        frame: pl.DataFrame,
        column: str,
        *,
        normalize: bool = True,
        max_bins: int = 30,
    ) -> alt.Chart:
        """Compare shared-bin numeric histograms between booking outcomes."""
        if max_bins < 1:
            raise ValueError("max_bins must be positive.")

        valid = frame.filter(pl.col("Canceled").is_in([0, 1]))

        source = valid.select(
            Value=pl.col(column).cast(pl.Float64),
            Outcome=pl.when(pl.col("Canceled") == 1).then(pl.lit("Canceled")).otherwise(pl.lit("Stayed")),
        ).filter(pl.col("Value").is_finite())

        if source.is_empty():
            raise ValueError("No finite numeric observations to plot.")

        excluded = valid.height - source.height

        return (
            alt.Chart(source)
            # Bin before grouping so both outcomes use identical boundaries.
            .transform_bin(
                ["BinStart", "BinEnd"],
                field="Value",
                bin=alt.Bin(maxbins=max_bins),
            )
            .transform_aggregate(
                Count="count()",
                groupby=["Outcome", "BinStart", "BinEnd"],
            )
            .transform_joinaggregate(
                Total="sum(Count)",
                groupby=["Outcome"],
            )
            .transform_calculate(Height="datum.Count / datum.Total" if normalize else "datum.Count")
            .mark_bar(opacity=0.5)
            .encode(
                x=alt.X(
                    "BinStart:Q",
                    bin="binned",
                    title=column,
                ),
                x2="BinEnd:Q",
                y=alt.Y(
                    "Height:Q",
                    stack=None,
                    title="Share within outcome" if normalize else "Bookings",
                    axis=alt.Axis(format=".0%" if normalize else ","),
                ),
                color=alt.Color(
                    "Outcome:N",
                    title="Booking outcome",
                    scale=alt.Scale(domain=["Stayed", "Canceled"]),
                ),
                tooltip=[
                    alt.Tooltip("Outcome:N"),
                    alt.Tooltip("BinStart:Q", title="Bin start", format=",.2f"),
                    alt.Tooltip("BinEnd:Q", title="Bin end", format=",.2f"),
                    alt.Tooltip("Count:Q", title="Bookings", format=","),
                    alt.Tooltip(
                        "Height:Q",
                        title="Share within outcome" if normalize else "Count",
                        format=".1%" if normalize else ",",
                    ),
                ],
            )
            .properties(
                width="container",
                height=300,
                title=alt.Title(
                    f"Distribution of {column} by booking outcome",
                    subtitle=(f"{source.height:,} nonmissing, finite observations; {excluded:,} excluded"),
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                domain=False,
                tickSize=0,
                labelFontSize=12,
                titleFontSize=12,
                titlePadding=12,
            )
        )

    return (plot_numeric_distribution,)


@app.cell
def _(load_test, load_train):
    train_frame = load_train()
    test_frame = load_test()
    return test_frame, train_frame


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lakeside Booking Cancellations
    ---
    Broderick Turner
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This site provides an overview of my submission to the [Lakeside Booking Cancellations Kaggle challenge](https://www.kaggle.com/competitions/lakeside-booking-cancellations/overview). Entrants are given synthetic, tabular data with the goal of predicting which booking will be canceled. Each row in the dataset represents a reservation. The competition is scored on accuracy. This brief notebook contains:
    - 🔎 An overview of my approach to the competition
    - 📊 Visuals for exploratory data analysis and model inspection

    This notebook/site were created using [Marimo](https://marimo.io/).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Index

    - [About the Data](#1-about-the-data)
    - [Modeling Approaches](#2-references)

    ---
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #1. About the Data
    ---
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The data comes with 16 columns:

    | Column | Meaning |
    | :------ | :------- |
    BookingId |	`B-<reservation>-<room>`; rooms in the same reservation share the middle number |
    Channel | how it was booked: Direct, OTA, TravelAgent, Corporate |
    LeadTimeDays | days between booking and arrival |
    DepositType | NoDeposit, Partial, NonRefundable |
    RoomRateUSD | nightly rate |
    PartySize, Nights | guests in the room, nights booked |
    ArrivalMonth, IsWeekendStay	| when they arrive |
    SpecialRequests | count of requests made (cot, late checkout, high floor and so on) |
    LoyaltyTier | Standard, Silver, Gold |
    PriorStays, PriorCancellations | this guest's history with the group |
    GuestRegion	| where the guest lives |
    ParkingRequested |	parking space requested |
    Canceled |	the target: 1 if the booking was canceled, 0 if the guest stayed |
    """)


@app.cell(hide_code=True)
def _(mo, test_frame, train_frame):
    mo.md(rf"""
    The training dataset contains {len(train_frame)} rows. The test dataset contains {len(test_frame)}. I do all of my analysis work on the training set alone. Often in these competitions, competitors do a lot of work analyzing the test set, but I wanted to truly treat it like it was unseen data.
    """)


@app.cell
def _(plot_null_count, train_frame):
    plot_null_count(train_frame)


@app.cell
def _(plot_correlation, train_frame):
    plot_correlation(train_frame)


@app.cell
def _(mo):
    cancellation_rate_choice = mo.ui.radio(
        options=["Channel", "DepositType", "LoyaltyTier", "GuestRegion", "ArrivalMonth"],
        value="Channel",
        label="Column:",
    )
    return (cancellation_rate_choice,)


@app.cell
def _(cancellation_rate_choice, mo, plot_category_cancelations, train_frame):
    mo.hstack(
        [
            cancellation_rate_choice,
            plot_category_cancelations(frame=train_frame, column=cancellation_rate_choice.value),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell
def _(mo):
    cat_distribution_choice = mo.ui.radio(
        options=[
            "Channel",
            "DepositType",
            "LoyaltyTier",
            "GuestRegion",
            "ArrivalMonth",
            "IsWeekendStay",
            "ParkingRequested",
        ],
        value="Channel",
        label="Column:",
    )
    return (cat_distribution_choice,)


@app.cell
def _(cat_distribution_choice, mo, plot_categorical_distribution, train_frame):
    mo.hstack(
        [
            cat_distribution_choice,
            plot_categorical_distribution(frame=train_frame, column=cat_distribution_choice.value),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell
def _(mo):
    num_distribution_choice = mo.ui.radio(
        options=[
            "RoomRateUSD",
            "SpecialRequests",
            "LeadTimeDays",
            "PartySize",
            "Nights",
            "PriorStays",
            "PriorCancellations",
            "ParkingRequested",
        ],
        value="RoomRateUSD",
        label="Column:",
    )
    return (num_distribution_choice,)


@app.cell
def _(mo, num_distribution_choice, plot_numeric_distribution, train_frame):
    mo.hstack(
        [
            num_distribution_choice,
            plot_numeric_distribution(frame=train_frame, column=num_distribution_choice.value),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    I engineer a number of new features. Without enumerating all of them, they include (but are not limited to):
    - Arrival season + sin/cosines on the arrival month
    - Per person (when multiple people share a room) metrics
    - Total metrics for all people in the room (`column` * `PartySize`)
    - Null indicators
    - Prior stay/cancellation indicators
    - Aggregated values over a room (rooms which share a booking reservation)
    - Values minus global mean of value
    - Lead time / Room rate over expectation for different groupings

    The code for these is spelled out in `engineer.py`
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Modeling Approaches
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    As noted, the goal for this was to try different ensembles. In total, I explored 19 different component models. The features that went into the models depended on the type of model. For example, tree-based models saw the entirety of the engineered feature space. Quadratic discriminant analysis saw the shortest feature space given the assumptions of the model. Here's an overview of the models:

    | Model Name | Description | Best Tuning Accuracy |
    | :--------- | :---------- | :------------------- |
    | ada | AdaBoostClassifier + DecisionTreeClassifier | 0.824276 |
    | cat | CatBoostClassifier | 0.823464 |
    | extra | ExtraTreesClassifier | 0.818001 |
    | hgb | HistGradientBoostingClassifier | 0.825162 |
    | knn | KNeighborsClassifier | 0.774144 |
    | knn_power | KNeighborsClassifier + Power Transformation | 0.773627 |
    | lda | LinearDiscriminantAnalysis | 0.714708 |
    | lgbm | LGBMClassifier | 0.824276 |
    | lr | LogisticRegression | 0.799838 |
    | lr_poly | LogisticRegression + Polynomial Features | 0.789870 |
    | lr_power | LogisticRegression + Power Transformation | 0.798804 |
    | lr_rbf | LogisticRegression + Nystroem RBF Features | 0.806261 |
    | lr_spline | LogisticRegression + Spline Features | 0.807295 |
    | lr_trees | LogisticRegression + RandomTreesEmbedding | 0.818222 |
    | mlp | MLPClassifier | 0.811429 |
    | nb | GaussianNB | 0.680006 |
    | qda | QuadraticDiscriminantAnalysis | 0.712862 |
    | rf | RandomForestClassifier | 0.818517 |
    | xgb | XGBClassifier | 0.825827 |

    Tuning for the models was performed using `Optuna`. Most models were given at least 50 trials, some many more, to explore very broad hyperparameter spaces. Tuning was done by using a StratifiedGroupKFold over the booking reservation, as many of the derived features depend on being able to perform window functions over this level. Five splits were used on the training data, and for models that can make use of a validation set (such as XGBoost and MLP), the training set was then split roughly 12.5% for validation and 87.5% for training. Accuracy was the trial metric.

    The goal here was to just get in the ball park for good models since ultimately the outputs would be ensembled. Even weak learners can contribute to strong predictions.
    """)


@app.cell
def _(MODEL_TRAINER_MAP):
    models = list(MODEL_TRAINER_MAP)
    return (models,)


@app.cell
def _(Any, MODEL_TRAINER_MAP):
    def load_best_params(model: str) -> dict[str, Any]:
        trainer = MODEL_TRAINER_MAP[model]
        return trainer().load_best_params()

    return (load_best_params,)


@app.cell
def _(mo, models):
    model_choice = mo.ui.radio(
        options=models,
        value="xgb",
        label="Model:",
    )
    return (model_choice,)


@app.cell
def _(load_best_params, mo, model_choice):
    mo.hstack(
        [
            model_choice,
            mo.json(load_best_params(model_choice.value), label="Best tuned hyperparameters"),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    I ultimately tried five different ensemble approaches. Each of these ensembles used predictions from all 19 of the component models.

    | Model Name | Description | Best Tuning Accuracy |
    | :--------- | :---------- | :------------------- |
    | ensemble_lr | LogisticRegression | 0.826122 |
    | ensemble_lr_poly | LogisticRegression + Polynomial Features | 0.825679 |
    | ensemble_mean | Mean | 0.812832 |
    | ensemble_voting | Majority vote  | 0.817484 |
    | ensemble_xgb | XGBClassifier | 0.826713 |

    For tuning, we split the training data into five folds. For each fold, we set it aside for evaluating the ensemble. Using the other four folds, each component model:
    - Trained on three folds (using the best hyperparameters found from tuning) and predicted the fourth, repeating until all rows in those four folds had an out-of-fold prediction
    - Then, trained on all four folds and predicted the held-out evaluation fold

    This was repeated for all five held-out folds, saving the probabilities. This provided a clean set up to then train and compare ensembles without refitting the component models, while keeping each evaluation fold out of the fitting process that produced its ensemble's training input.

    While tuning is generally going to be rosier than true unseen predictions, what's cool here is that even simply averaging all probabilities for all models provided really strong results.
    """)


@app.cell
def _(Any, ENSEMBLE_TRAINER_MAP):
    def load_best_ensemble_params(model: str) -> dict[str, Any]:
        trainer = ENSEMBLE_TRAINER_MAP[model]
        return trainer().load_best_params()

    return (load_best_ensemble_params,)


@app.cell
def _(ENSEMBLE_TRAINER_MAP):
    ensemble_models = list(ENSEMBLE_TRAINER_MAP.keys())
    return (ensemble_models,)


@app.cell
def _(ensemble_models):
    ensemble_models


@app.cell
def _(ensemble_models, mo):
    ensemble_model_choice = mo.ui.radio(
        options=ensemble_models,
        value="ensemble_xgb",
        label="Ensemble Model:",
    )
    return (ensemble_model_choice,)


@app.cell
def _(ensemble_model_choice, load_best_ensemble_params, mo):
    mo.hstack(
        [
            ensemble_model_choice,
            mo.json(load_best_ensemble_params(ensemble_model_choice.value), label="Best tuned hyperparameters"),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Below are further inspections of the two submission models, a logistic regression and an XGBoost.

    For logistic regression, there's a plot of the coefficients. From the tuned hyperparameters, `C` is close to 1 which corresponds to strong L1 regularization (Lasso) which often shrinks coefficients to 0. We can see from the visual that the model ultimately only cares about half of the input models, with the component XGBoost model serving as the strongest anchor.

    For the XGBoost, there's plot of the various feature importance types - gain, weight, and cover. Generally, the tree-based models show up highest across these measures, but the model is ultimately able to use all of the component models in its decision making.

    For both model types, there are SHAP plots which provide an alternative view of features. They attempt to explain more directly how each input feature contributes to shifting a model's prediction away from a baseline prediction.
    """)


@app.cell
def _(OUTPUT_DIR, pl):
    def load_ensemble_lr_coefs() -> pl.DataFrame:
        return pl.read_csv(OUTPUT_DIR / "ensemble_lr/coefficients.csv")

    return (load_ensemble_lr_coefs,)


@app.cell
def _(load_ensemble_lr_coefs):
    coef_frame = load_ensemble_lr_coefs()
    return (coef_frame,)


@app.cell
def _(alt, pl):
    def plot_ensemble_coefficients(frame: pl.DataFrame) -> alt.LayerChart:
        """Plot ensemble coefficients from highest to lowest."""
        feature_order = frame.sort("Coefficient", descending=True).get_column("Feature").to_list()
        base = alt.Chart(frame).encode(
            x=alt.X(
                "Coefficient:Q",
                title="Coefficient",
                axis=alt.Axis(format=".2f", tickCount=5),
            ),
            y=alt.Y(
                "Feature:N",
                title=None,
                sort=feature_order,
                axis=alt.Axis(labelLimit=250),
            ),
            tooltip=[
                alt.Tooltip("Feature:N"),
                alt.Tooltip("Coefficient:Q", format=".4f"),
            ],
        )

        bars = base.mark_bar()
        zero = alt.Chart().mark_rule(strokeDash=[3, 3]).encode(x=alt.datum(0))

        positive_labels = (
            base.transform_filter(alt.datum.Coefficient >= 0)
            .mark_text(align="left", dx=5)
            .encode(text=alt.Text("Coefficient:Q", format=".3f"))
        )
        negative_labels = (
            base.transform_filter(alt.datum.Coefficient < 0)
            .mark_text(align="right", dx=-5)
            .encode(text=alt.Text("Coefficient:Q", format=".3f"))
        )

        return (
            (bars + zero + positive_labels + negative_labels)
            .properties(
                width="container",
                height=alt.Step(28),
                padding={"left": 45, "right": 45, "top": 10, "bottom": 5},
                title=alt.Title(
                    "Logistic regression ensemble coefficients",
                    subtitle="Positive coefficients favor cancellation; negative coefficients favor staying",
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                domain=False,
                tickSize=0,
                labelFontSize=12,
                titleFontSize=12,
            )
            .configure_axisX(titlePadding=12)
            .configure_axisY(grid=False, labelPadding=8)
        )

    return (plot_ensemble_coefficients,)


@app.cell
def _(coef_frame, plot_ensemble_coefficients):
    plot_ensemble_coefficients(coef_frame)


@app.cell
def _(OUTPUT_DIR, mo):
    def plot_shap_values(model: str, plot_type: str) -> None:
        return mo.image(src=OUTPUT_DIR / model / f"{plot_type}.png")

    return (plot_shap_values,)


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_lr", plot_type="beeswarm")


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_lr", plot_type="bar")


@app.cell
def _(OUTPUT_DIR, pl):
    def load_ensemble_xgb_importances() -> pl.DataFrame:
        return pl.read_csv(OUTPUT_DIR / "ensemble_xgb/feature_importances.csv")

    return (load_ensemble_xgb_importances,)


@app.cell
def _(load_ensemble_xgb_importances):
    importance_frame = load_ensemble_xgb_importances()
    return (importance_frame,)


@app.cell
def _(mo):
    importance_type_choice = mo.ui.radio(options=["gain", "weight", "cover"], value="gain", label="Importance Type:")
    return (importance_type_choice,)


@app.cell
def _(alt, pl):
    def plot_ensemble_importances(
        frame: pl.DataFrame,
        importance_type: str,
    ) -> alt.LayerChart:
        """Plot the selected XGBoost importance measure from highest to lowest."""
        descriptions = {
            "gain": "Average improvement from splits using each feature",
            "weight": "Number of splits using each feature",
            "cover": "Average coverage of splits using each feature",
        }

        if importance_type not in descriptions:
            raise ValueError("importance_type must be 'gain', 'weight', or 'cover'.")

        source = frame.filter(pl.col("ImportanceType") == importance_type).sort("Importance", descending=True)

        feature_order = source["Feature"].to_list()
        number_format = ",.0f" if importance_type == "weight" else ",.3f"

        base = alt.Chart(source).encode(
            x=alt.X(
                "Importance:Q",
                title=importance_type.capitalize(),
                axis=alt.Axis(format="~s", tickCount=5),
            ),
            y=alt.Y(
                "Feature:N",
                title=None,
                sort=feature_order,
                axis=alt.Axis(labelLimit=250),
            ),
            tooltip=[
                alt.Tooltip("Feature:N"),
                alt.Tooltip(
                    "Importance:Q",
                    title=importance_type.capitalize(),
                    format=number_format,
                ),
            ],
        )

        bars = base.mark_bar(
            cornerRadiusTopRight=3,
            cornerRadiusBottomRight=3,
        )

        labels = base.mark_text(
            align="left",
            dx=5,
        ).encode(text=alt.Text("Importance:Q", format=number_format))

        return (
            (bars + labels)
            .properties(
                width="container",
                height=alt.Step(28),
                padding={"left": 5, "right": 70, "top": 10, "bottom": 5},
                title=alt.Title(
                    f"XGBoost ensemble feature importance: {importance_type}",
                    subtitle=descriptions[importance_type],
                    anchor="start",
                    fontSize=18,
                    offset=15,
                ),
            )
            .configure_view(stroke=None)
            .configure_axis(
                domain=False,
                tickSize=0,
                labelFontSize=12,
                titleFontSize=12,
            )
            .configure_axisX(titlePadding=12)
            .configure_axisY(grid=False, labelPadding=8)
        )

    return (plot_ensemble_importances,)


@app.cell
def _(importance_frame, importance_type_choice, mo, plot_ensemble_importances):
    mo.hstack(
        [
            importance_type_choice,
            plot_ensemble_importances(frame=importance_frame, importance_type=importance_type_choice.value),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_xgb", plot_type="beeswarm")


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_xgb", plot_type="bar")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
