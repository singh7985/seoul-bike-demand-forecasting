# 🚲 Time-Aware Forecasting of Hourly Seoul Bike Demand

**Predicting hourly bike-share demand from calendar and weather data — with a chronological, leakage-safe evaluation methodology built for real-world deployment.**

**Author:** Aman Singh

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-success)
![License: Data](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey)

---

## 📋 Table of Contents

1. [Overview](#-overview)
2. [Problem Statement](#-problem-statement)
3. [Key Results at a Glance](#-key-results-at-a-glance)
4. [Dataset](#-dataset)
5. [Methodology](#-methodology)
6. [Exploratory Data Analysis — Highlights](#-exploratory-data-analysis--highlights)
7. [Modeling & Model Selection](#-modeling--model-selection)
8. [Final Test Performance & Error Analysis](#-final-test-performance--error-analysis)
9. [Business Interpretation & Recommendations](#-business-interpretation--recommendations)
10. [Limitations](#-limitations)
11. [Future Work](#-future-work)
12. [Tech Stack](#-tech-stack)
13. [Project Structure](#-project-structure)
14. [Installation & Usage](#-installation--usage)
15. [Reproducibility](#-reproducibility)
16. [Data Source & License](#-data-source--license)
17. [About the Author](#-about-the-author)

---

## 🔎 Overview

This project builds and rigorously evaluates a machine learning system that forecasts **hourly, system-wide bicycle rental demand** for Seoul's public bike-sharing program, using only calendar information and weather observations available at (or forecastable ahead of) an operating hour.

Beyond fitting a model, the project is designed to demonstrate the habits that separate a production-minded data scientist from a notebook that merely "gets a good R²":

- A **strictly chronological** train/validation/test split — no random shuffling, no future information leaking backward.
- **Two independent naive baselines** (a median dummy model and a seasonal "same hour yesterday" rule) so the ML model's value is *proven*, not assumed.
- A **single, enforced test-set evaluation** — the test set is touched exactly once, after model selection, with an automated guard against accidental leakage.
- **Cross-validation stability analysis** of the selected model, not just a single point estimate.
- Full **error analysis and permutation feature importance** to explain *when* and *why* the model is wrong, not just how wrong on average.
- A **numbers-to-source traceability table** so every statistic quoted in the write-up can be verified against the executed notebook.

📓 The full, executed analysis — code, output, charts, and narrative — lives in [`notebooks/seoul_bike_demand_forecasting.ipynb`](notebooks/seoul_bike_demand_forecasting.ipynb). This README summarizes the project for a reviewer who wants the story in five minutes.

---

## ❓ Problem Statement

> *"Can hourly, system-wide bicycle rental demand be estimated from calendar and weather conditions, so that operations teams can plan capacity, staffing, and rebalancing activity?"*

Bike-share operators need to answer questions like: *How many bikes should be available downtown at 6 PM on a rainy Tuesday in November?* Understaffing rebalancing trucks or underestimating demand leads to empty docks and lost rides; overestimating wastes labor and capital. A reliable hourly demand forecast — built only from information known in advance — directly supports that planning decision.

**Target:** `Rented Bike Count` (hourly, system-wide, not per-station).
**Inputs:** date/hour, season, holiday status, and same-hour weather (temperature, humidity, wind speed, visibility, dew point, solar radiation, rainfall, snowfall).
**Constraint:** Hours flagged as a **Non-Functioning Day** always have zero demand — this is enforced as a deterministic business rule rather than left for the model to learn.

---

## 🏆 Key Results at a Glance

| Metric (test set, Autumn 2018) | Value |
| --- | --- |
| **MAE** (Mean Absolute Error) | **265.1 bikes/hour** |
| **RMSE** | 361.4 bikes/hour |
| **R²** | 0.60 |
| **WAPE** | 0.34 (34%) |

**How much better than doing nothing clever?**

| Model | Validation MAE | Improvement vs. Dummy |
| --- | --- | --- |
| Dummy median (naive baseline) | 610.5 | — |
| Seasonal-naive ("same hour, yesterday") | 350.0 | 42.7% lower error |
| Tuned Ridge regression | 382.8 | 37.3% lower error |
| **HistGradientBoostingRegressor (selected)** | **200.0** | **67.2% lower error** |

The selected model **cuts validation error by more than two-thirds versus a naive median guess**, and by roughly **43% versus a strong seasonal-naive rule** — meaning the model earns its complexity rather than just beating a trivial strawman.

**Top predictive signals** (permutation importance): cyclical **hour-of-day** (`hour_sin`/`hour_cos`) and **Temperature(°C)** dominate, consistent with the intuitive story that time-of-day commuting patterns and comfortable weather drive ridership.

**Most important caveat:** the model **underpredicts** during commuting peaks (8 AM and 6 PM) and in the highest-demand hours generally — see [Limitations](#-limitations) for the full discussion and how to plan around it.

---

## 📊 Dataset

| | |
| --- | --- |
| **Name** | Seoul Bike Sharing Demand |
| **Source** | [UCI Machine Learning Repository, dataset ID 560](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) |
| **DOI** | [10.24432/C5F62R](https://doi.org/10.24432/C5F62R) |
| **License** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) |
| **Size** | 8,760 hourly records (2017-12-01 to 2018-11-30), 14 columns |
| **Features** | Date, Hour, Temperature, Humidity, Wind speed, Visibility, Dew point, Solar Radiation, Rainfall, Snowfall, Season, Holiday, Functioning Day |

The raw CSV is **not committed** to this repository (kept out of version control by design). Run `scripts/download_data.py` to fetch it directly from the official UCI archive into `data/raw/SeoulBikeData.csv`.

---

## 🧪 Methodology

```mermaid
flowchart LR
    A[Raw hourly data\n8,760 rows] --> B[Validation &\nquality checks]
    B --> C[Feature engineering\ncyclical hour/day, weekend flag]
    C --> D[Chronological split\nTrain 255d / Val 55d / Test 55d]
    D --> E[Baselines\nDummy, Ridge, Seasonal-naive]
    D --> F[Tuned HistGradientBoosting\nmanual chronological CV]
    E --> G[Select model\nby validation MAE]
    F --> G
    G --> H[Refit on Train+Val]
    H --> I[Single test-set evaluation\n+ leakage guard]
    I --> J[Error analysis &\npermutation importance]
```

1. **Load and validate** the raw dataset — schema, missing values, date/hour coverage, and physically valid weather ranges are all checked before any modeling.
2. **Operational consistency checks**: confirm no positive rentals occur on Non-Functioning Day hours, then adopt a deterministic zero-demand rule for those hours so the model only has to learn the "normal operating" regime.
3. **Exploratory data analysis** of demand over time, by hour, by season, by weekday/weekend, by holiday status, and against weather variables.
4. **Feature engineering**: cyclical encodings of hour-of-day and day-of-year (`hour_sin`/`hour_cos`, `day_of_year_sin`/`day_of_year_cos`), a weekend indicator, and the raw weather/season/holiday fields — all derived only from `Date`/`Hour`/raw columns, with an automated check that recomputing them from a `Date`/`Hour`-only slice produces an exact match (i.e., **no target leakage**).
5. **Chronological train/validation/test split** by calendar date (255 / 55 / 55 days) — never randomly shuffled, so the model is always evaluated on data strictly *later in time* than what it was trained on, mirroring real deployment.
6. **Baseline and comparison models**: a Dummy median model, a tuned Ridge regression, and a seasonal-naive "same hour yesterday" rule, evaluated with manual chronological cross-validation (`TimeSeriesSplit`) on training data, then compared once on the validation set against a tuned `HistGradientBoostingRegressor`.
7. **Final selection and evaluation**: the model with the lowest validation MAE is refit on combined train+validation data and evaluated **exactly once** on the untouched test set — enforced with an assertion counter in code — followed by error analysis (by hour, season, rainfall, and demand percentile) and permutation feature importance.

**Leakage prevention, specifically:**
- Split is chronological by date, not random.
- Engineered features are provably derived only from `Date`/`Hour`.
- `Date`, an internal `timestamp` helper, the raw target, and `Functioning Day` are excluded from model inputs.
- All scaling/encoding is fit only on training data inside scikit-learn `Pipeline`/`ColumnTransformer` objects.
- A code-level guard raises an error if validation metrics look implausibly perfect (MAE of 0 or R² ≥ 0.9999), catching leakage bugs automatically.

---

## 📈 Exploratory Data Analysis — Highlights

| Finding | Detail |
| --- | --- |
| **Strong daily seasonality** | Demand peaks sharply around **hour 18** (mean ≈ 1,503 bikes/hour), driven by evening commuting. |
| **Strong seasonal effect** | Summer median demand (905.5) is **~4.5×** Winter median demand (203.0). |
| **Weekday vs. weekend** | Weekday mean demand (719.4) is noticeably higher than weekend (667.3), consistent with commuting use. |
| **Holidays suppress demand** | Mean demand on holidays (499.8) is ~30% lower than on regular days (715.2). |
| **Hour × season interaction** | The evening peak is far more pronounced in Summer (hour 18 mean ≈ 2,135) than Winter (hour 18 mean ≈ 438) — roughly a **5× gap** at the same hour. |
| **Weather correlations** | Temperature (r ≈ 0.54) and Solar Radiation (r ≈ 0.26) correlate positively with demand; Humidity (r ≈ -0.20) and Rainfall (r ≈ -0.12) correlate negatively. Rainfall is heavily zero-inflated (**94%** of hours have no rain). |
| **Highest single day** | 2018-06-13 recorded the highest daily total: 36,149 rentals. |

<p align="center">
  <img src="outputs/figures/03_demand_by_hour.png" alt="Demand by hour of day" width="48%">
  <img src="outputs/figures/04_demand_by_season.png" alt="Demand by season" width="48%">
</p>
<p align="center">
  <img src="outputs/figures/14_hour_season_heatmap.png" alt="Hour by season demand heatmap" width="48%">
  <img src="outputs/figures/05_temperature_vs_demand.png" alt="Temperature vs demand" width="48%">
</p>

*(16 figures in total are generated by the notebook and saved to [`outputs/figures/`](outputs/figures/), covering demand patterns, model diagnostics, and error analysis.)*

---

## 🤖 Modeling & Model Selection

Three reference baselines were built before any "real" model, to make sure the final model's value is measurable rather than assumed:

| Model | Validation MAE | RMSE | R² | WAPE |
| --- | ---: | ---: | ---: | ---: |
| Dummy median | 610.49 | 846.88 | -0.41 | 0.70 |
| Seasonal-naive (t-24h) | 349.99 | 591.43 | 0.31 | 0.40 |
| Ridge regression (α=100) | 382.82 | 530.74 | 0.45 | 0.44 |
| **HistGradientBoostingRegressor (selected)** | **200.00** | **291.16** | **0.83** | **0.23** |

The selected `HistGradientBoostingRegressor` was tuned via a manual grid search evaluated with chronological cross-validation on the training set (`learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=0.0`, mean CV MAE ≈ 213.7). Its fold-to-fold MAE ranged from **45.1 to 279.4** (std ≈ 85.3) — reported transparently in the notebook rather than masked behind a single average, since a wide range is itself an important finding about how much performance depends on which weeks are held out.

<p align="center">
  <img src="outputs/figures/07_validation_actual_vs_predicted.png" alt="Validation actual vs predicted" width="48%">
  <img src="outputs/figures/16_cv_fold_stability.png" alt="Cross-validation fold stability" width="48%">
</p>

---

## 🎯 Final Test Performance & Error Analysis

Evaluated **once**, on the untouched test set (2018-10-07 to 2018-11-30, Autumn only):

| Metric | Value |
| --- | --- |
| MAE | 265.13 |
| RMSE | 361.44 |
| R² | 0.60 |
| WAPE | 0.34 |

**Where the model struggles:**

| Segment | MAE | Note |
| --- | ---: | --- |
| Overall test set | 265.13 | Baseline for comparison |
| Top quartile of demand (≥75th percentile, 1,122 bikes/hour) | 517.70 | ~2× the overall error |
| Hour 8 (morning commute) | 698.41 | Highest single-hour error |
| Hour 18 (evening commute) | 617.65 | Second-highest single-hour error |
| Hours with rainfall | 98.89 | Lower error — rainy hours are low-demand and easier to predict |
| Hours without rainfall | 269.00 | Higher error — most of the demand variance lives here |

The model **underpredicts** demand in **82.3%** of test hours (mean underprediction ≈ 312 bikes/hour when it happens, vs. a smaller mean overprediction of ≈ 84 bikes/hour) — a systematic, directional bias worth knowing about before using the forecast operationally.

<p align="center">
  <img src="outputs/figures/09_test_actual_vs_predicted.png" alt="Test actual vs predicted" width="48%">
  <img src="outputs/figures/11_permutation_importance.png" alt="Permutation feature importance" width="48%">
</p>

**Top permutation-importance features:** `hour_sin` (114.0) > `Temperature(°C)` (69.9) > `hour_cos` (38.1) > `Humidity(%)` (26.4) — confirming that time-of-day and temperature are the primary demand drivers, ahead of any other weather variable.

---

## 💼 Business Interpretation & Recommendations

- **Use the model as a planning signal, not a guarantee.** With R² = 0.60 and WAPE = 0.34, the model captures the majority of demand variation but should inform decisions (staffing tiers, rebalancing truck routing, fleet sizing) rather than drive fully automated actions.
- **Add a safety margin during commuting peaks.** Because the model systematically underpredicts, and does so most at hours 8 and 18, operations teams should bias upward (e.g., +15-20%) during these windows rather than trust the raw point forecast.
- **The model comfortably beats naive alternatives.** A 67% reduction in error versus a dummy median forecast, and a 43% reduction versus a realistic "yesterday's demand" heuristic, demonstrates real, measurable value from the modeling effort — not just a marginal improvement.
- **Weather-driven demand spikes are predictable in direction, not always in magnitude.** Warm, low-humidity, low-rainfall hours reliably see higher demand; the model captures this direction well but underestimates the *size* of the biggest spikes (e.g., Summer evening peaks).

---

## ⚠️ Limitations

- **Single city, single year.** All data comes from one bike-share system over one 12-month period; the model has not been validated against another year, another city, or a genuine future period.
- **Test set is entirely Autumn.** Because the split is chronological, the test set (Oct-Nov 2018) cannot validate performance across all seasons independently — Summer/Winter generalization is inferred from cross-validation, not directly tested.
- **Same-hour (not forecast) weather.** The model uses observed weather at the time of the ride, which is unavailable in a true "plan ahead" setting. A production system would need to substitute weather *forecasts*, which carry their own error.
- **Peak-hour underprediction.** As detailed above, the model is least accurate exactly when accurate numbers matter most for operations.
- **System-wide, not station-level.** The target aggregates demand across the whole system; it says nothing about *where* bikes are needed, only how many overall.
- **Permutation importance is correlational, not causal.** Feature importance describes what the model relies on for accuracy, not a proven causal driver of ridership behavior.

---

## 🔭 Future Work

- Incorporate **multiple years** of data to test genuine year-over-year generalization and reduce single-year seasonal bias.
- Replace observed weather with **forecast weather** inputs to reflect a realistic planning horizon.
- Build a **peak-hour-specialist or quantile regression model** to reduce the commuting-peak underprediction bias.
- Disaggregate demand to the **station or zone level** to support rebalancing logistics, not just system-wide capacity.
- Add richer **calendar features** (local events, school terms, holiday-adjacent "bridge days").
- Expand the **hyperparameter search** (wider grids, Bayesian optimization) and consider ensembling the tuned model with the seasonal-naive baseline.
- Establish a **monitoring and retraining plan** to detect model drift as ridership patterns evolve over time.

---

## 🛠️ Tech Stack

| Category | Tools |
| --- | --- |
| Language | Python 3.12 |
| Data manipulation | pandas, NumPy |
| Modeling | scikit-learn (`HistGradientBoostingRegressor`, `Ridge`, `Pipeline`, `ColumnTransformer`, `TimeSeriesSplit`) |
| Visualization | matplotlib, seaborn |
| Data acquisition | `ucimlrepo` |
| Environment / notebooks | Jupyter, `nbconvert` |
| Reproducibility | Pinned dependencies (`requirements-lock.txt`), fixed random seed (42) |

---

## 📁 Project Structure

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
    ├── figures/                   # all saved PNG figures (01-16)
    └── exports/                   # HTML/PDF export of the executed notebook
```

---

## ⚙️ Installation & Usage

Requires **Python 3.12**.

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

**Run the project:**
```bash
# 1. Download the raw dataset from the official UCI archive
python scripts/download_data.py

# 2. Execute the notebook from a fresh kernel, top to bottom
python -m nbconvert --to notebook --execute --inplace notebooks/seoul_bike_demand_forecasting.ipynb

# 3. (Optional) Export a read-only, code-hidden copy
python -m nbconvert --to html --no-input --output-dir outputs/exports notebooks/seoul_bike_demand_forecasting.ipynb
python -m nbconvert --to pdf notebooks/seoul_bike_demand_forecasting.ipynb --output-dir outputs/exports
```

---

## 🔁 Reproducibility

- `random_state`/seed **42** is fixed everywhere a model, split, or resampling step accepts one.
- Dependencies are pinned in `requirements-lock.txt` (full `pip freeze` snapshot) in addition to the top-level `requirements.txt`.
- Re-running the notebook end to end on the pinned dependency versions reproduces the exact numbers reported here and in the notebook's Results and Number Traceability sections.
- The test set is evaluated **exactly once** per run, enforced by an assertion in code — re-running the notebook will not silently re-evaluate or "peek" at the test set multiple times.

**Metric definitions:**

| Metric | Meaning |
| --- | --- |
| **MAE** | Mean Absolute Error, in rented bicycles per hour. |
| **RMSE** | Root Mean Squared Error; penalizes large errors more heavily than MAE. |
| **R²** | Fraction of variance in hourly demand explained by the model (can be negative for poor fits). |
| **WAPE** | Weighted Absolute Percentage Error — total absolute error divided by total actual demand; robust to hours with zero or near-zero demand, unlike plain MAPE. |

---

## 📜 Data Source & License

- **Dataset:** Seoul Bike Sharing Demand, UCI Machine Learning Repository, dataset ID 560.
- **Citation:** Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R.
- **Data license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) — used and adapted here with attribution to the original donors and the UCI Machine Learning Repository.
- **Code:** No separate open-source license is currently declared for this repository's code; treat it as "all rights reserved" by the author unless a `LICENSE` file is added.

---

## 👤 About the Author

**Aman Singh**

This project was built as an end-to-end demonstration of applied machine learning practice: problem framing, leakage-safe evaluation design, baseline-driven model justification, and honest, evidence-grounded reporting of both strengths and limitations. The full analysis notebook includes additional narrative discussion, a complete numbers-to-source traceability table, and further exploratory detail beyond what's summarized here.

📓 Full analysis: [`notebooks/seoul_bike_demand_forecasting.ipynb`](notebooks/seoul_bike_demand_forecasting.ipynb)
