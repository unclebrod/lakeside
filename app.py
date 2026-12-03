# /// script
# requires-python = ">=3.13"
# dependencies = ["marimo>=0.26.0", "altair>=6", "polars", "numpy"]
# ///

"""Explore booking data, modeling approaches, and saved ensemble explanations."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path
    from typing import Any

    import altair as alt
    import marimo as mo
    import polars as pl

    public_location = mo.notebook_location() / "public"
    return Any, Path, alt, json, mo, pl, public_location, sys


@app.cell
def _(alt):
    _ = alt.data_transformers.disable_max_rows()


@app.cell
def _(alt, pl):
    def plot_null_count(frame: pl.DataFrame) -> alt.LayerChart:
        """Plot column missing-value percentages from highest to lowest."""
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
            color="#767676",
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
            color="#767676",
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
def _(Any, Path, json, pl, public_location, sys):
    async def load_public_bytes(filename: str) -> bytes:
        """Read a published resource from the local directory or its browser URL."""
        location = str(public_location / filename)
        if sys.platform == "emscripten":
            from pyodide.http import pyfetch

            response = await pyfetch(location)
            if not response.ok:
                raise ValueError(f"Could not load {location}: HTTP {response.status}")
            return await response.bytes()
        return Path(location).read_bytes()

    async def load_public_json(filename: str) -> dict[str, Any]:
        """Decode a published parameter JSON file."""
        return json.loads(await load_public_bytes(filename))

    async def load_public_csv(filename: str) -> pl.DataFrame:
        """Read a published CSV into a Polars frame."""
        return pl.read_csv(await load_public_bytes(filename))

    return load_public_csv, load_public_json


@app.cell
async def _(load_public_json):
    model_params = await load_public_json("model_params.json")
    ensemble_params = await load_public_json("ensemble_params.json")
    return ensemble_params, model_params


@app.cell
def _(Any, model_params):
    def load_best_params(model: str) -> dict[str, Any]:
        """Return the published best parameters for a component model."""
        return model_params[model]

    return (load_best_params,)


@app.cell
def _(Any, ensemble_params):
    def load_best_ensemble_params(model: str) -> dict[str, Any]:
        """Return the published best parameters for an ensemble model."""
        return ensemble_params[model]

    return (load_best_ensemble_params,)


@app.cell
def _(load_public_csv, pl):
    async def load_ensemble_lr_coefs() -> pl.DataFrame:
        """Load the published logistic regression ensemble coefficients."""
        return await load_public_csv("ensemble_lr/coefficients.csv")

    return (load_ensemble_lr_coefs,)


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
            .mark_text(color="#767676", align="left", dx=5)
            .encode(text=alt.Text("Coefficient:Q", format=".3f"))
        )
        negative_labels = (
            base.transform_filter(alt.datum.Coefficient < 0)
            .mark_text(color="#767676", align="right", dx=-5)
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
def _(mo, public_location):
    def plot_shap_values(model: str, plot_type: str) -> mo.Html:
        """Display a published SHAP plot for the selected ensemble."""
        return mo.image(src=str(public_location / model / f"{plot_type}.png"))

    return (plot_shap_values,)


@app.cell
def _(load_public_csv, pl):
    async def load_ensemble_xgb_importances() -> pl.DataFrame:
        """Load the published XGBoost ensemble feature importances."""
        return await load_public_csv("ensemble_xgb/feature_importances.csv")

    return (load_ensemble_xgb_importances,)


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
            color="#767676",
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
async def _(load_public_csv):
    train_frame = await load_public_csv("train.csv")
    test_frame = await load_public_csv("test.csv")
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
    This site provides an overview of my submission to the [Lakeside Booking Cancellations Kaggle
    challenge](https://www.kaggle.com/competitions/lakeside-booking-cancellations/overview). Entrants are given
    synthetic tabular data with the goal of predicting which bookings will be canceled. Each row in the dataset
    represents one room within a reservation. The competition is scored on accuracy. This brief notebook contains:
    - 🔎 An overview of the provided data
    - 📊 Visuals for exploratory data analysis
    - 📚 Model hyperparameter inspection
    - 👥 Ensemble methodology

    This notebook and site were created using [marimo](https://marimo.io/).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.outline(label="Index")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 1. About the Data
    ---
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The training data contains 16 columns:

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
    The training dataset contains {len(train_frame)} rows. The test dataset contains {len(test_frame)} rows. I do
    all of my exploratory analysis on the training set alone. Competitors often analyze the test set in these
    competitions, but I wanted to treat it as unseen data.

    I engineer a number of new features, including:

    - Arrival season and sine/cosine encodings of the arrival month
    - Per-person metrics for bookings where multiple guests share a room
    - Total room costs and guest-night counts
    - Missing-value indicators
    - Indicators of prior stays and cancellations
    - Summaries across rooms in the same reservation
    - Room-rate and lead-time differences from reservation means
    - Room-rate and lead-time differences from medians within category groupings

    These transformations are defined in `engineer.py` and `transformers.py`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Exploratory Data Analysis
    ---
    Visuals to explore data missingness, distributions of features, and relationships between the features and the
    target variable.
    """)


@app.cell
def _(mo, plot_null_count, train_frame):
    mo.ui.altair_chart(plot_null_count(train_frame), chart_selection=False, legend_selection=False)


@app.cell
def _(mo, plot_correlation, train_frame):
    mo.ui.altair_chart(plot_correlation(train_frame), chart_selection=False, legend_selection=False)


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
            mo.ui.altair_chart(
                plot_category_cancelations(frame=train_frame, column=cancellation_rate_choice.value),
                chart_selection=False,
                legend_selection=False,
            ),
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
            mo.ui.altair_chart(
                plot_categorical_distribution(frame=train_frame, column=cat_distribution_choice.value),
                chart_selection=False,
                legend_selection=False,
            ),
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
            mo.ui.altair_chart(
                plot_numeric_distribution(frame=train_frame, column=num_distribution_choice.value),
                chart_selection=False,
                legend_selection=False,
            ),
        ],
        widths=[1, 4],
        align="start",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 3. Modeling Approaches
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Component Models

    As noted, my goal was to try different ensembles. In total, I explored 19 component models. The input features
    depended on the model type. For example, tree-based models used the full engineered feature space, while
    quadratic discriminant analysis used a smaller feature set to better suit its assumptions. Here's an overview of
    the models:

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

    I tuned the models using Optuna. Most models were given at least 50 trials, and some many more, to explore broad
    hyperparameter spaces. I used `StratifiedGroupKFold` with five folds, grouping by reservation so that rooms
    booked together stayed in the same fold. For models using early-stopping validation, such as XGBoost and MLP,
    each outer training partition was split again: approximately 87.5% for fitting and 12.5% for validation, with
    reservations kept together. Trials were scored on held-out classification accuracy.

    The goal here was to get reasonably good component models, since their predictions would ultimately be combined
    in an ensemble. Even models with lower individual accuracy can contribute useful information.
    """)


@app.cell
def _(model_params):
    models = list(model_params)
    return (models,)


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
    ## Ensemble Models

    I ultimately tried five different ensemble approaches. Each of these ensembles used predictions from all 19 of
    the component models.

    | Model Name | Description | Best Tuning Accuracy |
    | :--------- | :---------- | :------------------- |
    | ensemble_lr | LogisticRegression | 0.826122 |
    | ensemble_lr_poly | LogisticRegression + Polynomial Features | 0.825679 |
    | ensemble_mean | Mean | 0.812832 |
    | ensemble_voting | Majority vote  | 0.817484 |
    | ensemble_xgb | XGBClassifier | 0.826713 |

    To prepare the ensemble inputs, I split the training data into five reservation-grouped folds. Each fold was
    held out in turn for ensemble evaluation. Using only the other four folds, each component model:

    - Trained on three folds and predicted the fourth, repeating until every row in those four folds
      had an out-of-fold prediction.
    - Then trained on all four folds and predicted the held-out evaluation fold.

    Each fit used the component model's previously tuned hyperparameters and a fixed training budget.

    I repeated this process for all five held-out folds and saved the probabilities. This setup let me train and
    compare ensembles without refitting the component models, while keeping each evaluation fold out of the fitting
    process that produced the corresponding ensemble's training inputs.

    Tuning scores can be optimistic relative to performance on unseen data. Still, I found it encouraging that
    simply averaging the probabilities from all component models produced strong results.
    """)


@app.cell
def _(ensemble_params):
    ensemble_models = list(ensemble_params)
    return (ensemble_models,)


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
    Below is a closer look at my two primary submission models: the logistic regression and XGBoost ensembles.

    For logistic regression, the coefficient plot shows how the component predictions contribute to the ensemble.
    The tuned model uses elastic-net regularization with a strong L1 component, which can shrink coefficients to
    zero. `C` controls the overall regularization strength, with smaller values giving stronger regularization,
    while `l1_ratio` controls the balance between L1 and L2 penalties. The plot shows that the ensemble relies on a
    subset of the component models, with XGBoost serving as the strongest anchor.

    For XGBoost, there's a plot of three feature importance measures: gain, weight, and cover. Tree-based component
    models generally rank highest across these measures, but the ensemble uses predictions from all component models
    in its decision-making.

    For both ensembles, SHAP plots provide another view of the component predictions. They show how each input
    contributes to shifting the model's output away from a baseline value.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Logistic Regression
    ---
    """)


@app.cell
async def _(load_ensemble_lr_coefs):
    coef_frame = await load_ensemble_lr_coefs()
    return (coef_frame,)


@app.cell
def _(coef_frame, mo, plot_ensemble_coefficients):
    mo.ui.altair_chart(plot_ensemble_coefficients(coef_frame), chart_selection=False, legend_selection=False)


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_lr", plot_type="beeswarm")


@app.cell
def _(plot_shap_values):
    plot_shap_values(model="ensemble_lr", plot_type="bar")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### XGBoost
    ---
    """)


@app.cell
async def _(load_ensemble_xgb_importances):
    importance_frame = await load_ensemble_xgb_importances()
    return (importance_frame,)


@app.cell
def _(mo):
    importance_type_choice = mo.ui.radio(options=["gain", "weight", "cover"], value="gain", label="Importance Type:")
    return (importance_type_choice,)


@app.cell
def _(importance_frame, importance_type_choice, mo, plot_ensemble_importances):
    mo.hstack(
        [
            importance_type_choice,
            mo.ui.altair_chart(
                plot_ensemble_importances(frame=importance_frame, importance_type=importance_type_choice.value),
                chart_selection=False,
                legend_selection=False,
            ),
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


if __name__ == "__main__":
    app.run()
