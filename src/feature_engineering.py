"""
Feature Engineering Module for Rossmann Store Sales Forecasting.

Creates leak-free calendar, cyclical, competition tenure, interaction,
and >= 42-day calendar-aligned lag/rolling features, performs chronological
Train/Validation/Test splitting, and fits a leak-free preprocessing pipeline.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_features(
    processed_dir: Path = Path("data/processed"),
    features_dir: Path = Path("data/features"),
    models_dir: Path = Path("models"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full leak-free feature engineering and export Train/Val/Test splits."""
    df = pd.read_csv(processed_dir / "rossmann_cleaned.csv", low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    df["StateHoliday"] = df["StateHoliday"].astype(str)
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # Calendar and cyclical features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    df["DayOfYear"] = df["Date"].dt.dayofyear
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)

    df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    df["DayOfWeek_Sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7.0)
    df["DayOfWeek_Cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7.0)

    # Competition and Promo2 tenure features
    comp_months = 12 * (df["Year"] - df["CompetitionOpenSinceYear"]) + (
        df["Month"] - df["CompetitionOpenSinceMonth"]
    )
    df["CompetitionOpenMonths"] = np.where(
        df["HasCompetitionOpenDate"] == 1, np.maximum(0, comp_months), 0
    )
    df["LogCompetitionDistance"] = np.log1p(df["CompetitionDistance"])

    promo2_months = (
        12 * (df["Year"] - df["Promo2SinceYear"])
        + (df["WeekOfYear"] - df["Promo2SinceWeek"]) / 4.345
    )
    df["Promo2OpenMonths"] = np.where(
        df["Promo2"] == 1, np.maximum(0.0, promo2_months), 0.0
    )

    month_map = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sept",
        10: "Oct",
        11: "Nov",
        12: "Dec",
    }
    df["MonthStr"] = df["Month"].map(month_map)
    df["IsPromo2Month"] = [
        1 if (p2 == 1 and m_str in interval) else 0
        for p2, m_str, interval in zip(
            df["Promo2"], df["MonthStr"], df["PromoInterval"]
        )
    ]
    df.drop(columns=["MonthStr"], inplace=True)

    # Interaction features
    df["IsStateHoliday"] = (df["StateHoliday"] != "0").astype(int)
    df["Promo_DayOfWeek"] = df["Promo"] * df["DayOfWeek"]
    df["StoreType_Assortment"] = (
        df["StoreType"].astype(str) + "_" + df["Assortment"].astype(str)
    )

    # Continuous daily calendar grid for exact >= 42-day lags and rolling windows
    all_stores = df["Store"].unique()
    all_dates = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    calendar_grid = pd.MultiIndex.from_product(
        [all_stores, all_dates], names=["Store", "Date"]
    ).to_frame(index=False)

    ts_df = (
        pd.merge(
            calendar_grid,
            df[["Store", "Date", "Sales", "Customers", "Open"]],
            on=["Store", "Date"],
            how="left",
        )
        .sort_values(["Store", "Date"])
        .reset_index(drop=True)
    )

    ts_df["Open_Sales"] = np.where(ts_df["Open"] == 1, ts_df["Sales"], np.nan)
    ts_df["Open_Customers"] = np.where(ts_df["Open"] == 1, ts_df["Customers"], np.nan)

    grouped = ts_df.groupby("Store")
    for lag in [42, 49, 56, 364]:
        ts_df[f"Sales_Lag_{lag}"] = grouped["Open_Sales"].shift(lag)
    for lag in [42, 49]:
        ts_df[f"Customers_Lag_{lag}"] = grouped["Open_Customers"].shift(lag)

    shifted_sales = grouped["Open_Sales"].shift(42)
    for window in [14, 28, 56]:
        ts_df[f"Sales_RollMean_{window}"] = shifted_sales.groupby(
            ts_df["Store"]
        ).transform(lambda s: s.rolling(window=window, min_periods=1).mean())
    ts_df["Sales_RollStd_28"] = shifted_sales.groupby(ts_df["Store"]).transform(
        lambda s: s.rolling(window=28, min_periods=2).std()
    )
    ts_df["Sales_RollMax_28"] = shifted_sales.groupby(ts_df["Store"]).transform(
        lambda s: s.rolling(window=28, min_periods=1).max()
    )
    ts_df["Expanding_Past_Mean"] = shifted_sales.groupby(ts_df["Store"]).transform(
        lambda s: s.expanding(min_periods=1).mean()
    )

    lag_cols = [
        "Store",
        "Date",
        "Sales_Lag_42",
        "Sales_Lag_49",
        "Sales_Lag_56",
        "Sales_Lag_364",
        "Customers_Lag_42",
        "Customers_Lag_49",
        "Sales_RollMean_14",
        "Sales_RollMean_28",
        "Sales_RollMean_56",
        "Sales_RollStd_28",
        "Sales_RollMax_28",
        "Expanding_Past_Mean",
    ]
    df = pd.merge(df, ts_df[lag_cols], on=["Store", "Date"], how="left")

    # Filter warm-up period and closed store days
    warmup_cutoff = df["Date"].min() + pd.Timedelta(days=56)
    df = df[(df["Date"] >= warmup_cutoff) & (df["Open"] == 1)].copy()
    df.drop(columns=["Customers", "Open"], inplace=True)

    # Causal fallback imputation for lag NaNs
    for roll_col in ["Sales_RollMean_14", "Sales_RollMean_28", "Sales_RollMean_56"]:
        df[roll_col] = df[roll_col].fillna(df["Expanding_Past_Mean"])
    df["Sales_RollMax_28"] = df["Sales_RollMax_28"].fillna(df["Sales_RollMean_28"])
    df["Sales_RollStd_28"] = df["Sales_RollStd_28"].fillna(0.0)

    for col in ["Sales_Lag_42", "Sales_Lag_49", "Sales_Lag_56", "Sales_Lag_364"]:
        df[col] = df[col].fillna(df["Sales_RollMean_28"])

    cust_fallback = df.groupby("Store")["Customers_Lag_42"].transform(
        lambda s: s.expanding(min_periods=1).mean()
    )
    df["Customers_Lag_42"] = (
        df["Customers_Lag_42"]
        .fillna(cust_fallback)
        .fillna(df["Customers_Lag_42"].median())
    )
    df["Customers_Lag_49"] = df["Customers_Lag_49"].fillna(df["Customers_Lag_42"])

    df.drop(columns=["Expanding_Past_Mean"], inplace=True)
    df = df.dropna().reset_index(drop=True)

    # Strict chronological split
    max_date = df["Date"].max()
    test_start = max_date - pd.Timedelta(days=41)
    val_start = test_start - pd.Timedelta(days=42)

    train_df = df[df["Date"] < val_start].copy()
    val_df = df[(df["Date"] >= val_start) & (df["Date"] < test_start)].copy()
    test_df = df[df["Date"] >= test_start].copy()

    # Fit leak-free preprocessor on Train Set only
    categorical_features = [
        "StoreType",
        "Assortment",
        "StateHoliday",
        "PromoInterval",
        "StoreType_Assortment",
    ]
    numerical_features = [
        col
        for col in train_df.columns
        if col not in ["Sales", "Store", "Date"] + categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ),
                categorical_features,
            ),
        ]
    )
    preprocessor.fit(train_df[numerical_features + categorical_features])

    models_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
        },
        models_dir / "preprocessor.joblib",
    )

    train_df.to_csv(features_dir / "train_features.csv", index=False)
    val_df.to_csv(features_dir / "val_features.csv", index=False)
    test_df.to_csv(features_dir / "test_features.csv", index=False)

    return train_df, val_df, test_df


if __name__ == "__main__":
    tr, va, te = build_features()
    print(f"Splits exported -> Train: {tr.shape}, Val: {va.shape}, Test: {te.shape}")
