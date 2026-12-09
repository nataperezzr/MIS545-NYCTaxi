# MIS545-NYCTaxi

**Predictive Modeling of Yellow Taxi Prices in NYC** (MIS 545, Team: The Office)

We predict the fare of a NYC Yellow Taxi trip from the trip's details, using the NYC TLC trip records for **May 2026** (4,090,836 trips).

Each model is trained two ways:
- **Pre-trip**: only what a rider knows in advance (pickup zone, drop-off zone, pickup time).
- **Post-trip**: the same, plus actual distance and duration (only known after the ride).

## What is in this repo

| Path | What it is | Who |
|---|---|---|
| `notebooks/boosting/XGBoost_Pre_trip_SHAP.ipynb` | Pre-trip XGBoost: tuning, test results, feature importance, SHAP, example fares | Sean |
| `notebooks/boosting/project_boost_2.ipynb` | XGBoost, LightGBM, CatBoost, pre-trip and post-trip, whole month | Sean |
| `notebooks/boosting/NYC_Yellow_Taxi_Boosting_3_Models_Pre_vs_Post_Colab.ipynb` | First boosting notebook (100,000-trip sample) | Sean |
| `random_forest.py` | Decision tree, bagging and random forest (runnable script) | Zhanel |
| `notebooks/NYC_Yellow_Taxi_Random_Forest.ipynb` | Notebook version of the random forest work | Zhanel |
| `linear_models.py` | Linear, Ridge, Lasso and logistic regression (runnable script) | Apurbo |
| `notebooks/linear/` | Notebook version of the linear models (calls `linear_models.py`) | Apurbo |
| `app.py`, `train_model.py` | Streamlit fare estimator and the script that trains its model | Team |
| `data/` | Put the dataset here (see below). `taxi_zones.csv` has the zone names for the app | |
| `results/` | Tables and plots are saved here when you run the code (not saved to git) | |

## The data

File: `yellow_tripdata_2026-05.parquet` from the [NYC TLC trip record page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

Put it in the `data/` folder, so the path is `data/yellow_tripdata_2026-05.parquet`.
If it is not there, add `--download` when you run the script and it will fetch it for you.

## Option 1: Run the Python script (easiest to repeat)

1. Get the code (only the first time):
   ```
   git clone https://github.com/nataperezzr/MIS545-NYCTaxi.git
   cd MIS545-NYCTaxi
   ```
   Already cloned? Get the newest version with `git pull`.

2. Install what it needs (only the first time):
   ```
   pip install -r requirements.txt
   ```

3. Run it:
   ```
   python linear_models.py --download
   ```
   This downloads the data if needed and runs the **whole month** (about 4 million trips). It takes roughly 15 to 25 minutes and needs a few GB of memory.

   Just want to check that it works? Use the quick version (first 100,000 trips, about a minute):
   ```
   python linear_models.py --quick
   ```

   To run the whole month and also fill in the results table in this README:
   ```
   python linear_models.py --update-readme
   ```

4. Look in the `results/` folder for the tables (`.csv`) and plots (`plots/`).

No data yet and just want to check that it works? Run `python linear_models.py --synthetic` (fake demo data, results are not real).

### Useful options

| Option | What it does |
|---|---|
| `--quick` | Only the first 100,000 trips (about a day and a half). For checking the code. |
| `--sample N` | Use the first N trips. `0` (the default) = whole file. |
| `--cutoff 35` | Dollar cutoff for the yes/no ("fare is this much or more?") label. |
| `--no-logistic` | Skip logistic regression. |
| `--card-only` | Keep only card payments with at least 1 passenger. |
| `--out results` | Folder for results. |

## Option 2: Run the notebook

**In Google Colab (no install needed)**
1. Go to [colab.research.google.com](https://colab.research.google.com), choose **File > Open notebook > GitHub**, and paste `nataperezzr/MIS545-NYCTaxi`.
2. Open `notebooks/linear/NYC_Yellow_Taxi_Linear_and_Logistic.ipynb`.
3. Click **Runtime > Run all**. The first cell downloads this repo, and the data cell downloads the dataset (or asks you to upload it).

**On your own computer**
1. Clone the repo and run `pip install -r requirements.txt` (see Option 1, steps 1 and 2).
2. Run `jupyter notebook` and open `notebooks/linear/NYC_Yellow_Taxi_Linear_and_Logistic.ipynb`.
3. Choose **Run all**.

Settings (sample size, dollar cutoff, logistic on/off) are in the notebook's "Settings" cell. By default it runs the whole month, which takes a while; set `SAMPLE_ROWS = 100_000` there for a quick check.

## Comparing everyone's models on the same scale

All models in the project use the same cleaning rules and the same time-based split (earliest 70% train, next 15% validation, latest 15% test), so scores are comparable.

To also score any dollar-fare model as a "fare is $35 or more?" classifier, no retraining needed:
```python
from linear_models import threshold_metrics
threshold_metrics(y_test, predicted_fares, cutoff=35)   # precision, recall, F1, ROC-AUC
```

## Results

All numbers below are for the **whole month** (May 2026, same cleaned dataset for every model). Test = the latest 15% of trips (about May 27 to May 31). MAE is the average dollar error per trip (lower is better).

### Best model so far: XGBoost

XGBoost is the best pre-trip model: it is off by about **$4.29 per fare** on average and explains about **80%** of the variation in fares (R2 0.796). The linear models are off by about $8.06. The three tree families (boosting, bagging, random forest) all beat the linear models by a wide margin, which means fares depend on the pickup and drop-off zones in a non-linear way.

### Pre-trip models, all teammates

Only pickup zone, drop-off zone and pickup time are used. This is the version a rider could use before the trip.

| Rank | Model | Family | MAE ($) | RMSE ($) | R2 |
|---|---|---|---|---|---|
| 1 | XGBoost | Boosting (Sean) | 4.289 | 7.643 | 0.796 |
| 2 | LightGBM | Boosting (Sean) | 4.318 | 7.681 | 0.794 |
| 3 | Decision Tree | Tree (Zhanel) | 4.627 | 8.249 | 0.762 |
| 4 | Bagging | Bagging (Zhanel) | 4.756 | 8.399 | 0.754 |
| 5 | Random Forest | Bagging (Zhanel) | 4.756 | 8.399 | 0.754 |
| 6 | CatBoost | Boosting (Sean) | 4.789 | 8.483 | 0.749 |
| 7 | Linear Regression | Linear (Apurbo) | 8.059 | 11.715 | 0.521 |
| 8 | Ridge Regression | Linear (Apurbo) | 8.059 | 11.715 | 0.521 |
| 9 | Lasso Regression | Linear (Apurbo) | 8.064 | 11.721 | 0.520 |
| | Median baseline | Always guess the median | 10.942 | 17.657 | -0.089 |

This ranking is the team's model comparison table. The boosting and linear numbers come from the notebooks and scripts in this repo. The decision tree, bagging and random forest numbers are from Zhanel's runs, and the random forest section below shows what `random_forest.py` produces.


### Linear models (Apurbo)

Re-run the whole month and refresh this table with:
```
python linear_models.py --update-readme
```

<!-- LINEAR-RESULTS:START -->
_Run on the whole month: 3,899,097 trips after cleaning, pickups from 2026-05-01 to 2026-05-31. Test = the latest 15% of trips. Generated by `python linear_models.py --update-readme`._

**Dollar-fare models** (lower MAE/RMSE is better; CV MAE is 5-fold on the training period)

| Model | Approach | MAE ($) | RMSE ($) | R2 | CV MAE ($) |
|---|---|---|---|---|---|
| Ridge (L2) | Post-trip | 3.76 | 6.98 | 0.830 | 3.82 |
| Lasso (L1) | Post-trip | 3.76 | 6.98 | 0.830 | 3.78 |
| Linear | Post-trip | 3.76 | 6.98 | 0.830 | 3.79 |
| Linear | Pre-trip | 8.06 | 11.72 | 0.521 | 8.09 |
| Ridge (L2) | Pre-trip | 8.06 | 11.72 | 0.521 | 8.09 |
| Lasso (L1) | Pre-trip | 8.06 | 11.72 | 0.520 | 8.09 |
| Median baseline | Pre-trip | 10.94 | 17.66 | -0.089 | - |

**Logistic regression: is the fare $35 or more?**

| Model | Approach | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic (L1) | Pre-trip | 0.527 | 0.730 | 0.612 | 0.895 |
| Logistic (L2) | Pre-trip | 0.527 | 0.730 | 0.612 | 0.895 |
| Logistic (L1) | Post-trip | 0.703 | 0.883 | 0.783 | 0.966 |
| Logistic (L2) | Post-trip | 0.703 | 0.883 | 0.783 | 0.966 |
<!-- LINEAR-RESULTS:END -->

### Random forest (Zhanel)

Refresh this table with `python random_forest.py --update-readme`.

<!-- RF-RESULTS:START -->
_Pre-trip, whole month. Numbers from the team's results table; run `python random_forest.py --update-readme` to replace them with this script's own output (it adds train MAE and CV MAE)._

| Model | Approach | MAE ($) | RMSE ($) | R2 |
|---|---|---|---|---|
| Decision Tree | Pre-trip | 4.63 | 8.25 | 0.762 |
| Bagging | Pre-trip | 4.76 | 8.40 | 0.754 |
| Random Forest | Pre-trip | 4.76 | 8.40 | 0.754 |
<!-- RF-RESULTS:END -->

### What drives the fare? (SHAP, Natalia)

From `notebooks/boosting/XGBoost_Pre_trip_SHAP.ipynb`: pre-trip XGBoost, trained on 2,729,367 trips, validated on 584,865 and tested on 584,865. SHAP was computed on 10,000 random test trips. The average size of each feature's effect on the predicted fare:

| Feature | Average effect on predicted fare ($) |
|---|---|
| Pickup zone | 5.94 |
| Drop-off zone | 5.48 |
| Pickup hour | 1.11 |
| Day of week | 0.70 |
| Weekend or not | 0.02 |

Where the trip starts and ends matters far more than when. The notebook also predicts four example trips (Wed May 20, 2026, 2 pm): Times Square to JFK about $74, Times Square to Newark about $108, Times Square to Central Park about $18, Financial District to Upper East Side about $41.

### Streamlit app

A small web app: pick a pickup zone, drop-off zone, date and time, and it shows the estimated fare, how the fare changes through the day, and why (SHAP). It uses the pre-trip XGBoost model, with the same settings and split as `notebooks/boosting/XGBoost_Pre_trip_SHAP.ipynb`.

```
pip install -r requirements.txt
python train_model.py        # first time only: trains the model, about 5 to 15 minutes, needs data/yellow_tripdata_2026-05.parquet
streamlit run app.py
```

`train_model.py` saves `models/xgb_pretrip.json` and `models/metrics.json`. If those two files are already in the repo, skip the training step and just run `streamlit run app.py`. Use `python train_model.py --sample 300000` for a quick test run.

https://nyctaxi-predict.streamlit.app/

### Post-trip models (distance and duration added)

Knowing the real distance and duration, which are only known after the ride, makes the predictions much better.

| Model | MAE ($) | RMSE ($) | R2 |
|---|---|---|---|
| XGBoost (Sean) | 2.58 | 5.80 | 0.882 |
| LightGBM (Sean) | 2.61 | 5.78 | 0.883 |
| CatBoost (Sean) | 2.69 | 5.99 | 0.875 |
| Linear, Ridge, Lasso (Apurbo) | 3.76 | 6.98 | 0.830 |

The boosting post-trip numbers use the notebook's default settings (no tuning). Distance and duration cut the error by about $1.70 to $2.30 per trip for boosting and about $4.30 for the linear models.

## Notes
- The raw "May 2026" file contains some trips with wrong dates (for example 2009). `linear_models.py` drops every trip whose pickup is outside May 2026 (`--all-dates` turns this off). Any notebook that uses this file should do the same, so all models are scored on the same trips.
- The quick 100,000-trip sample covers only about a day and a half (the file is ordered by time), so those numbers are only for checking that the code works. Use the whole file for results we report.
- One month of data cannot tell us about other seasons.
