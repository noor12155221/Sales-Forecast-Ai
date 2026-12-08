# Retail Demand Forecasting & Sales Prediction System (Rossmann Store Sales)

An end-to-end, leak-free **Multi-Step Retail Demand Forecasting & MLOps
Pipeline** designed to forecast daily store-level sales across a
**42-day (6-week) horizon** for **1,115 Rossmann stores**. The system
covers statistical exploratory analysis, domain-driven preprocessing,
calendar-aligned lag engineering, multi-family model benchmarking
tracked via **MLflow**, deep residual diagnostics, and production batch
scoring deployed on **Microsoft Azure Machine Learning**.

------------------------------------------------------------------------

## 1. Business Problem & Engineering Objectives

Retail supply chain and inventory planners must place replenishment
orders weeks ahead of demand. Forecasting daily store sales across a
**42-day multi-step horizon** requires solving three core engineering
challenges:

1.  **Strict Prevention of Temporal & Target Leakage:** Short-term lags
    (`Lag_1`, `Lag_7`) and contemporaneous foot traffic (`Customers`)
    are unknown 6 weeks in advance and must be strictly excluded from
    model inputs.
2.  **Promotional & Calendar Volatility:** Active promotions
    (`Promo = 1`) lift average daily sales by **+38.3%**, while store
    formats (`StoreType b`) and weekly cycles introduce sharp structural
    variance.
3.  **Production Reproducibility & Cloud Serving:** Experiments must be
    systematically tracked and the winning model packaged for automated
    batch scoring in the cloud.

------------------------------------------------------------------------

## 2. Executive Results & Model Leaderboard (42-Day Holdout Horizon)

All seven models were evaluated chronologically on two non-overlapping
42-day windows:

-   **Validation Window:** `2015-05-09` to `2015-06-19` (hyperparameter
    tuning, early stopping, and leak-free champion selection).
-   **Holdout Test Window:** `2015-06-20` to `2015-07-31` (`20,582`
    unseen open-store records).

  ----------------------------------------------------------------------------------------------------
  Model                    Val WAPE    Test WAPE    Test RMSE     Test MAE    Test sMAPE   Test $R^2$
                              (%)         (%)                                    (%)      
  ----------------------- ----------- ------------ ------------ ------------ ------------ ------------
  0\. Naive Baseline        17.53%       22.76%      1,940.46     1,502.27      22.71%       0.4824
  (`Sales_RollMean_28`)                                                                   

  1\. Linear Regression     11.38%       11.49%      1,111.89      758.38       12.04%       0.8301
  (OLS)                                                                                   

  2\. Ridge Regression      11.37%       11.43%      1,107.59      754.28       11.99%       0.8314
  ($\alpha = 1000.0$)                                                                     

  3\. Polynomial            11.04%       10.71%      1,063.59      706.88       10.82%       0.8445
  Regression                                                                              
  (`Degree = 2` + Ridge)                                                                  

  4\. Random Forest          9.63%       10.63%      1,035.84      701.75       10.64%       0.8525
  Regressor (Bagging)                                                                     

  **5. XGBoost Regressor   **9.48%**   **10.24%**   **992.15**   **675.64**   **10.32%**   **0.8647**
  (Champion Model)**                                                                      

  6\. LightGBM Regressor     9.71%       10.25%       990.90       676.28       10.32%       0.8650
  ----------------------------------------------------------------------------------------------------

### Key Performance Highlights

-   **55.02% Relative Error Reduction:** Selected strictly by lowest
    **Validation WAPE (`9.48%`)**, the champion **XGBoost Regressor**
    reduces Test WAPE from **22.76%** (naive 28-day rolling baseline)
    down to **10.24%** and cuts RMSE nearly in half (**1,940.46 →
    992.15**).
-   **Gradient Boosting Advantage:** Both `XGBoost` (`10.24%` WAPE) and
    `LightGBM` (`10.25%` WAPE, `990.90` RMSE) break the 1,000-unit RMSE
    barrier and explain **\~86.5%** of sales variance
    ($R^2 \approx 0.865$), outperforming bagging (`Random Forest`:
    `10.63%` WAPE) and non-linear `Degree-2 Polynomial Regression`
    (`10.71%` WAPE).

------------------------------------------------------------------------

## 3. End-to-End Methodology & Leakage Safeguards

### Stage 1: Exploratory Data Analysis (`notebooks/01_eda.ipynb`)

-   **Promotional Lift & Peak Attribution:** Active promotions increase
    average open-store sales by **+38.3%** and account for **72.33%** of
    all upper sales outliers (`Sales > Q3 + 1.5 * IQR`), justifying full
    retention of high-sales peaks.
-   **Store Structure & External Context:** Flagship `StoreType b`
    branches average **\~10,200** daily sales (**+48%** higher than
    types `a`, `c`, and `d`), while competitor distance exhibits a
    non-linear location-density relationship.

### Stage 2: Data Cleaning & Domain Imputation (`notebooks/02_data_cleaning.ipynb`, `src/data_cleaning.py`)

-   **100% Missing Value Resolution (`0.00%` Remaining):** Imputed
    structural missing values across `Promo2*` (`49.94%`),
    `CompetitionOpenSince*` (`31.79%`), and `CompetitionDistance`
    (`0.26%`) while preserving binary missingness flags
    (`CompetitionDistance_Missing`, `HasCompetitionOpenDate`).
-   **Anomaly & Type Standardization:** Reclassified rare
    `Open == 1 & Sales == 0` anomalies as closed (`Open = 0`) and
    unified mixed numeric/string representations in `StateHoliday`.

### Stage 3: Leak-Free Feature Engineering (`notebooks/03_feature_engineering.ipynb`, `src/feature_engineering.py`)

-   **Continuous Daily Calendar Grid:** Reindexed all 1,115 stores onto
    an unbroken daily calendar grid before shifting so temporary 2014
    refurbishment closures never distort calendar-day lags.
-   **Horizon-Safe Lags & Rolling Windows ($\ge 42$ Days):** Engineered
    **44 model features** (`39` numerical + `5` categorical) across
    `394,289` active open-store records:
    -   **Lags ($\ge 42$d):** `Sales_Lag_42`, `Sales_Lag_49`,
        `Sales_Lag_56`, `Sales_Lag_364` ($r = 0.730$ on Train),
        `Customers_Lag_42` ($r = 0.593$), and `Customers_Lag_49`.
    -   **Shifted Rolling Statistics:** `Sales_RollMean_14`,
        `Sales_RollMean_28`, `Sales_RollMean_56`, `Sales_RollStd_28`,
        and `Sales_RollMax_28` (shifted by 42 days).
    -   **Cyclical, Tenure & Interaction Features:** Sine/cosine
        cyclical encodings (`Month_Sin/Cos`, `DayOfWeek_Sin/Cos`),
        `CompetitionOpenMonths`, `LogCompetitionDistance`,
        `Promo2OpenMonths`, `IsPromo2Month`, `Promo_DayOfWeek`, and
        `StoreType_Assortment`.
-   **Zero-Leakage Scaling & Encoding:** Fitted `StandardScaler`,
    `OneHotEncoder`, and `OrdinalEncoder` strictly on the **Train**
    split.

### Stage 4--6: MLflow Tracking, Diagnostics & Azure ML Batch Deployment

-   **Experiment Governance (`MLflow`):** Logged all 7 baseline, linear,
    polynomial, and tree-ensemble runs under the
    `Rossmann_Demand_Forecasting` experiment.
-   **Deep Residual Diagnostics
    (`notebooks/06_error_analysis_and_diagnostics.ipynb`):** Audited
    portfolio bias, 42-day weekly horizon stability (Weeks 1--6), and
    operational segment errors (`StoreType`, `Promo`, `DayOfWeek`).
-   **Cloud Production Deployment (`deployment/`):** Registered
    `rossmann-xgboost-forecaster (v1)` in **Azure Machine Learning**
    (`mlw-rossmann-forecasting`), deployed the **Batch Endpoint**
    (`rossmann-demand-batch-ep` / `xgboost-batch-v1`) on auto-scaling
    compute (`Standard_DS2_v2`, `min_instances=0`), and executed cloud
    batch scoring (`kind_ball_czv8hy5k`) across all `20,582` test
    records.

------------------------------------------------------------------------

## 4. Repository Structure

``` text
├── data/
│   ├── raw/                          # Original Rossmann train.csv and store.csv
│   ├── processed/                    # Cleaned & standardized dataset (rossmann_cleaned.csv)
│   └── features/                     # Chronological Train, Validation, and Test feature splits
├── deployment/
│   ├── batch_score.py                # Azure ML batch inference script (init & run)
│   ├── conda.yaml                    # Cloud Conda environment (Python 3.12 + exact package pins)
│   ├── deploy_batch_endpoint.py      # Azure ML SDK v2 provisioning, deployment & job invocation
│   └── cleanup_azure.py              # Cloud resource cleanup utility to preserve student credits
├── models/
│   ├── preprocessor.joblib           # Train-fitted StandardScaler & OneHotEncoder bundle
│   └── champion_model_bundle.joblib  # Serialized XGBoost champion model & tree encoder
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis & statistical profiling
│   ├── 02_data_cleaning.ipynb        # Data cleaning & domain-driven missing value imputation
│   ├── 03_feature_engineering.ipynb  # Leak-free >=42-day feature pipeline & time split
│   ├── 04_baseline_and_linear_models.ipynb # Baseline, OLS, Ridge, Polynomial + MLflow
│   ├── 05_tree_ensemble_models.ipynb       # Random Forest, XGBoost, LightGBM + MLflow
│   └── 06_error_analysis_and_diagnostics.ipynb # Residual bias, horizon & segment diagnostics
├── reports/
│   ├── figures/                      # 15 high-resolution (300 DPI) analytical & diagnostic charts
│   ├── full_model_comparison.csv     # Consolidated 7-model evaluation leaderboard
│   └── test_predictions_champion.csv # Holdout 42-day predictions & store-level residuals
├── src/
│   ├── data_cleaning.py              # Modular production data cleaning script
│   ├── feature_engineering.py        # Modular production feature engineering script
│   └── evaluate.py                   # Standardized metrics (WAPE, RMSE, MAE, sMAPE, R2) & plots
├── requirements.txt                  # Reproducible local Python dependencies
└── README.md                         # Project documentation
```

------------------------------------------------------------------------

## 5. Setup & Execution Guide

### 5.1. Local Environment Installation

Tested on **Python 3.14.3**.

``` bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 5.2. Run Data Cleaning & Feature Engineering Pipelines

``` bash
python src/data_cleaning.py
python src/feature_engineering.py
```

### 5.3. Launch the MLflow Tracking Dashboard

``` bash
mlflow ui --backend-store-uri ./mlruns
```

### 5.4. Run Local Dry-Run or Cloud Batch Scoring (Azure ML)

``` bash
# Local batch scoring verification (scores 20,582 test records)
python deployment/batch_score.py

# Cloud deployment & inference on Azure ML (requires workspace config.json)
python deployment/deploy_batch_endpoint.py
```
