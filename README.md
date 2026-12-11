# Uber NYC Ride Demand Prediction

A practical machine-learning project that explores historical Uber pickup patterns in New York City and predicts hourly pickup volume for approximate geographic zones.

The project covers the full workflow:

1. Load and inspect public trip data.
2. Clean timestamps and coordinates.
3. Aggregate individual pickups into hourly geographic zones.
4. Explore demand patterns.
5. Create time and location features.
6. Train and compare regression models.
7. Evaluate on a later time period to avoid using future data to predict the past.

> **Important:** This is a learning project using historical public pickup records. It is not an official Uber forecasting system. The source data is historical and does not include every factor that affects demand, such as weather, events, pricing, or driver availability.

## Dataset

Use the FiveThirtyEight Uber TLC FOIL Response dataset:

- Repository: https://github.com/fivethirtyeight/uber-tlc-foil-response
- Download the CSV files from the repository and place them in `data/raw/`.
- The expected columns are `Date/Time`, `Lat`, `Lon`, and `Base`.

You can also use the official NYC TLC trip record portal, but note that TLC records cover different taxi/for-hire vehicle types and are not all Uber trips:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## Project structure

```text
uber_demand_prediction/
├── data/
│   ├── raw/                 # Put downloaded CSV files here
│   └── processed/           # Created automatically
├── models/                  # Trained model saved here
├── outputs/                 # Charts and evaluation results
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── eda.py
│   └── train.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Add the data

Download the CSV files from the FiveThirtyEight repository and copy them into:

```text
data/raw/
```

Do not upload large raw datasets to GitHub unless the dataset's licence and GitHub file-size limits allow it. Add the source link to your repository instead.

### 4. Run the project

From the project root:

```bash
python main.py
```

The script creates:
- `data/processed/hourly_demand.csv`
- EDA charts in `outputs/`
- `models/demand_model.joblib`
- `outputs/model_metrics.json`
- `outputs/test_predictions.csv`

## What is being predicted?

The target is `ride_count`: the number of recorded pickups in one approximate geographic zone during one hour.

Latitude and longitude are rounded to two decimal places to create simple geographic zones. This is a practical starting point, not a formal geospatial indexing system. A production system would likely use defined service zones or a spatial grid.

## Modelling approach

The code uses a chronological holdout: earlier observations are used for training and the latest portion is held out for testing. This is more appropriate for forecasting than randomly splitting time-ordered data.

Two models are compared:
- `DummyRegressor`: a simple baseline.
- `HistGradientBoostingRegressor`: a non-linear tree-based model.

Metrics:
- MAE: average absolute error in rides per zone-hour.
- RMSE: penalises larger errors.
- R²: proportion of target variance explained relative to the test-set mean baseline.

Do not describe R² as classification accuracy. The project is a regression task, so there is no standard classification accuracy score.

## Limitations and next improvements

- Historical data may not represent current ride demand.
- The dataset has no weather, public-event, traffic, price, or driver-supply variables.
- Only zones and hours represented by at least one recorded pickup appear in the aggregated data. This means zero-pickup zone-hours are not explicitly represented.
- A stronger forecasting setup would build a complete zone-by-hour panel, include lagged demand features, and use rolling-origin validation.
- Compare results against simple seasonal baselines before claiming the model is useful.

## GitHub upload

```bash
git init
git add .
git commit -m "Build Uber ride demand prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/uber-ride-demand-prediction.git
git push -u origin main
```

Before pushing, check the contents of `data/raw/`. Keep large source files out of Git if needed.
