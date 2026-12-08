"""
Data Cleaning Module for Rossmann Store Sales Forecasting.

Loads raw sales and store metadata, standardizes data types, resolves
zero-sales anomalies, applies domain-driven missing value imputation,
and exports the cleaned dataset for feature engineering.
"""

from pathlib import Path
import pandas as pd


def clean_rossmann_data(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
) -> pd.DataFrame:
    """Execute the full data cleaning pipeline and save the processed dataset."""
    train_df = pd.read_csv(raw_dir / "train.csv", low_memory=False)
    store_df = pd.read_csv(raw_dir / "store.csv")

    # Merge sales records with store attributes
    df = pd.merge(train_df, store_df, on="Store", how="left")

    # Sort chronologically per store and drop duplicate (Store, Date) records
    df["Date"] = pd.to_datetime(df["Date"])
    df = (
        df.sort_values(["Store", "Date"])
        .drop_duplicates(subset=["Store", "Date"])
        .reset_index(drop=True)
    )

    # Standardize categorical and binary flag data types
    df["StateHoliday"] = df["StateHoliday"].astype(str).str.strip()
    df["Open"] = df["Open"].fillna(1).astype(int)
    df["Promo"] = df["Promo"].astype(int)
    df["SchoolHoliday"] = df["SchoolHoliday"].astype(int)

    # Reclassify open-store zero-sales anomalies as closed (Open = 0)
    zero_sales_open_mask = (df["Open"] == 1) & (df["Sales"] == 0)
    df.loc[zero_sales_open_mask, "Open"] = 0

    # Domain-driven missing value imputation with missingness flags
    df["CompetitionDistance_Missing"] = df["CompetitionDistance"].isnull().astype(int)
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(
        df["CompetitionDistance"].median()
    )

    df["HasCompetitionOpenDate"] = (
        df["CompetitionOpenSinceMonth"].notnull()
        & df["CompetitionOpenSinceYear"].notnull()
    ).astype(int)
    df["CompetitionOpenSinceMonth"] = (
        df["CompetitionOpenSinceMonth"].fillna(0).astype(int)
    )
    df["CompetitionOpenSinceYear"] = (
        df["CompetitionOpenSinceYear"].fillna(0).astype(int)
    )

    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0).astype(int)
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0).astype(int)
    df["PromoInterval"] = df["PromoInterval"].fillna("None").astype(str)

    # Export cleaned dataset
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "rossmann_cleaned.csv"
    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    cleaned_df = clean_rossmann_data()
    print(f"Cleaned dataset exported successfully with shape: {cleaned_df.shape}")
