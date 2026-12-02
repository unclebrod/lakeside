# Lakeside Booking Cancellations

This is the codebase for my submissions to the Kaggle competition [Lakeside Booking Cancellations](https://www.kaggle.com/competitions/lakeside-booking-cancellations/overview).

## Site

Check out the [website](https://www.unclebrod.github.io/lakeside) I made for this project. It provides an overview of how I tackled this competition along with a few visualizations for inspection: https://www.unclebrod.github.io/lakeside

## Overview

The competition provides (synthetic) booking information from the Lakeside Resorts Group, which takes reservations months in advance. Roughly two in five bookings are canceled. The goal of the competition is to try and predict which bookings will be canceled. Submissions are scored on accuracy.

I found this project simply by skimming through Kaggle. My primary motivation was to explore the use of ensembling, particularly in the context of tabular datasets. I also wanted to try out different models and transformation pipelines available in `scikit-learn` that I had never really explored before.

Ultimately, I created 19 component models that are ensembled together. My best-performing ensembles - and my two primary submissions - use logistic regression and XGBoost meta-models.

## Layout

At the top level, `main.py` is the entry point for running commands. `cli.py` exposes four command-line commands via `cyclopts`:

| Command | Description |
| ------- | ----------- |
| predict | Create submission predictions for the selected model |
| tune | Run an Optuna study for the selected (non-ensemble) model to determine hyperparameters |
| predict-oof | Generate nested out-of-fold probabilities for use with ensemble tuning |
| tune-ensemble | Run tuning for the selected ensemble model |
| export | Move files into `public` directory for marimo site |

`app.py` is a `marimo` script used to create the [website](https://www.unclebrod.github.io/lakeside).

`src` houses the guts of the code in the `lakeside` directory. From here, I believe most files are named in a self-descriptive way. Within the `models` folder, each script either pertains to a specific model (models used specifically in the ensemble are prefixed with `ensemble_`), shared ensemble utilities (`ensemble.py`), or a registry for easy lookup (`registry.py`). Each model script describes that model's input features, preprocessing pipeline, Optuna hyperparameter exploration space, and a `Trainer` class that makes fitting and predicting straightforward.
