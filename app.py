import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import polars as pl
    import polars.selectors as cs
    import altair as alt
    import marimo as mo
    from lakeside.loading import load_train
    from lakeside.engineer import extract_booking_id_parts, feature_engineer, add_reservation_context
    from lakeside.transformers import RelativePriceTransformer

    return alt, load_train, mo


@app.cell
def _(alt):
    alt.renderers.set_embed_options(theme="fivethirtyeight");  # fmt: skip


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
    - An overview of my approach to the competition
    - Visuals for exploratory data analysis and model inspection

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


@app.cell
def _():
    return


@app.cell
def _(load_train):
    train_frame = load_train()
    return (train_frame,)


@app.cell
def _(train_frame):
    train_frame.head()


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2. Modeling Approaches
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
