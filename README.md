# Time-Aware Forecasting of Hourly Seoul Bike Demand

**Author:** Aman Singh

DRAFT: This README is a working draft generated alongside the analysis notebook. It is intended to be reviewed, edited, and finalized by the author before submission.

## Business Question

DRAFT: *"Can hourly, system-wide bicycle rental demand be estimated from calendar and weather conditions so that operations teams can plan capacity, staffing, and rebalancing activity?"*

The model predicts total hourly rentals for the whole system (not per station) using only information that is known or forecastable ahead of an operating hour: calendar date/hour, season, holiday status, and same-hour weather observations. Hours flagged as a Non-Functioning Day are always predicted as zero demand via a deterministic business rule; all other hours use a trained regression model.

## Dataset

- **Name:** Seoul Bike Sharing Demand
- **Source:** UCI Machine Learning Repository, dataset id **560**
- **Dataset page:** https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- **DOI:** [10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- **Citation:** Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R.
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) — shared and adapted here with attribution to the original donors and the UCI Machine Learning Repository.
- **Contents:** 8760 hourly records (2017-12-01 to 2018-11-30) of rented bike counts for the Seoul public bike-sharing system, together with same-hour weather observations (temperature, humidity, wind speed, visibility, dew point, solar radiation, rainfall, snowfall) and calendar attributes (season, holiday, functioning-day status).
- The raw CSV is **not** committed to this repository. Run `scripts/download_data.py` to fetch it directly from the official UCI archive package into `data/raw/SeoulBikeData.csv`.

## Methodology (summary)

1. Load and validate the raw dataset (schema, missing values, date/hour coverage, physically valid weather ranges).
2. Check operational consistency (no positive rentals on Non-Functioning Day hours, no zero rentals recorded incorrectly on Functioning Day hours) and adopt a deterministic zero-demand rule for Non-Functioning Day hours.
3. Exploratory data analysis of demand over time, by hour, by season, and against weather variables.
4. Feature engineering: cyclical encodings of hour-of-day and day-of-year, a weekend indicator, and the raw weather/season/holiday fields — all derived only from `Date`/`Hour`/raw weather/calendar columns (no target leakage).
5. **Chronological** train/validation/test split by calendar date (255/55/55 days) — no random shuffling, so the model is always evaluated on data that is strictly later in time than its training data.
6. Baseline models (Dummy median, tuned Ridge regression) and a comparison model (tuned `HistGradientBoostingRegressor`) evaluated with a manual chronological cross-validation scheme (`TimeSeriesSplit`) on the training data, then compared once on the validation set.
7. Final model selected by lowest validation MAE, refit on the combined training + validation data, and evaluated **exactly once** on the untouched test set, together with error analysis (by hour, season, rainfall, and demand percentile) and permutation feature importance.

See `notebooks/seoul_bike_demand_forecasting.ipynb` for the full, executed analysis, including the DRAFT Results, Business Interpretation, Limitations, and Number Traceability sections.

## Project Layout

```
seoul-bike-demand-forecasting/
├── README.md
├── requirements.txt              # pinned top-level dependencies
├── requirements-lock.txt         # fully-resolved pip freeze snapshot
├── .python-version               # 3.12
├── .gitignore
├── data/
│   └── raw/                      # SeoulBikeData.csv (git-ignored; created by download_data.py)
├── scripts/
│   └── download_data.py          # downloads the official UCI archive
├── src/
│   ├── features.py                # feature lists and preprocessing pipelines
│   └── evaluation.py              # metrics, chronological CV, prediction rule
├── notebooks/
│   └── seoul_bike_demand_forecasting.ipynb   # main deliverable
└── outputs/
    ├── figures/                   # all saved PNG figures (01-11)
    └── exports/                   # HTML/PDF export of the executed notebook
```

## Installation

Requires Python 3.12.

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Project

```bash
# 1. Download the raw dataset from the official UCI archive
python scripts/download_data.py

# 2. Execute the notebook from a fresh kernel, top to bottom
python -m nbconvert --to notebook --execute --inplace notebooks/seoul_bike_demand_forecasting.ipynb

# 3. (Optional) Export a read-only, code-hidden copy
python -m nbconvert --to html --no-input --output-dir outputs/exports notebooks/seoul_bike_demand_forecasting.ipynb
python -m nbconvert --to pdf notebooks/seoul_bike_demand_forecasting.ipynb --output-dir outputs/exports
```

`random_state`/seed **42** is fixed everywhere a model, split, or resampling step accepts one, so re-running the notebook end to end reproduces the same reported numbers on the same package versions (see `requirements-lock.txt`).

## Metric Definitions

- **MAE** — Mean Absolute Error, in rented bicycles per hour.
- **RMSE** — Root Mean Squared Error, in rented bicycles per hour; penalizes large errors more than MAE.
- **R2** — Coefficient of determination; fraction of variance in hourly demand explained by the model (can be negative for poor fits).
- **WAPE** — Weighted Absolute Percentage Error: total absolute error divided by total actual demand over the evaluated period; robust to hours with zero or near-zero demand, unlike plain MAPE.

## Leakage Prevention

- The train/validation/test split is **chronological by calendar date** (not random), so no future information ever appears in an earlier split.
- Engineered features (`hour_sin`, `hour_cos`, `day_of_year_sin`, `day_of_year_cos`, `is_weekend`) are derived only from `Date` and `Hour` and are verified by recomputing them from a Date/Hour-only slice and asserting an exact match against the full engineered dataframe.
- `Date`, the internal `timestamp` helper column, the raw target `Rented Bike Count`, and `Functioning Day` are explicitly excluded from the model's input features.
- All preprocessing (scaling, one-hot encoding) is fit only on training data within scikit-learn `Pipeline`/`ColumnTransformer` objects, so validation and test transformations never leak statistics from those sets.
- The test set is evaluated exactly once, only in the notebook's "Final Test Evaluation" section, after the model and its hyperparameters were already selected using only training and validation data. A leakage guard raises an error if validation metrics look implausibly perfect (MAE of 0 or R2 at or above 0.9999).

## Limitations

DRAFT: See the notebook's "Limitations" section for the full, evidence-grounded discussion, including: single-year/single-city data, a test set that falls entirely within the Autumn season, use of same-hour (rather than forecast) weather as a model input, larger errors during commuting-peak and high-demand hours, an aggregate system-wide (not station-level) target, and the correlational (not causal) nature of the reported permutation importances.

## Reproduction Instructions

1. Clone this repository.
2. Follow the **Installation** steps above for your operating system.
3. Follow the **Running the Project** steps above.
4. Compare the notebook's printed output against the numbers cited in its Results and Number Traceability sections — they should match exactly given the pinned dependency versions in `requirements-lock.txt` and the fixed random seed.

## Task 10

DRAFT: Task 10 (final author review — rewriting DRAFT narrative paragraphs in the author's own words, explaining methodology choices in more depth, proofreading, and packaging the submission) is intentionally left for the author, Aman Singh, to complete and is not automated by this repository.
