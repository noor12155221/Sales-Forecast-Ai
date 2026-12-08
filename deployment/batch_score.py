"""
Azure ML Batch Scoring Script for Rossmann Store Sales Forecasting.

Loads the serialized XGBoost champion model bundle inside init() and processes
mini-batches of feature CSV files inside run(mini_batch) to generate 42-day
store-level demand forecasts.
"""

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

model_bundle = None


def init() -> None:
    """Initialize and load the serialized champion model bundle from AZUREML_MODEL_DIR."""
    global model_bundle
    model_dir = os.getenv("AZUREML_MODEL_DIR", "models")
    bundle_path = Path(model_dir) / "champion_model_bundle.joblib"

    # Handle nested folder structures when Azure ML mounts a single-file model asset
    if not bundle_path.exists():
        matches = list(Path(model_dir).rglob("champion_model_bundle.joblib"))
        if not matches:
            raise FileNotFoundError(f"Model bundle not found inside {model_dir}")
        bundle_path = matches[0]

    model_bundle = joblib.load(bundle_path)
    print(
        f"Loaded champion model bundle: {model_bundle['model_name']} from {bundle_path}"
    )


def run(mini_batch: list[str]) -> pd.DataFrame:
    """Score a mini-batch of CSV file paths and return a combined DataFrame of predictions."""
    results = []
    model = model_bundle["model"]
    preprocessor = model_bundle["tree_preprocessor"]
    feature_cols = model_bundle["feature_cols"]
    num_cols = model_bundle["num_cols"]
    cat_cols = model_bundle["cat_cols"]

    for file_path in mini_batch:
        batch_df = pd.read_csv(file_path, low_memory=False)
        input_df = batch_df[feature_cols].copy()

        # Enforce consistent numerical and object-string dtypes after CSV reload
        for col in num_cols:
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce").astype(float)
        for col in cat_cols:
            input_df[col] = input_df[col].astype(str).str.strip().astype(object)

        X_batch = preprocessor.transform(input_df)

        # Clip negative predictions to zero for physical retail sales consistency
        preds = np.clip(model.predict(X_batch), 0.0, None)

        output_df = pd.DataFrame(
            {
                "Store": (
                    batch_df["Store"].values
                    if "Store" in batch_df.columns
                    else np.arange(len(preds))
                ),
                "Date": (
                    batch_df["Date"].values if "Date" in batch_df.columns else "N/A"
                ),
                "Predicted_Sales": np.round(preds, 2),
            }
        )
        if "Sales" in batch_df.columns:
            output_df["Actual_Sales"] = batch_df["Sales"].values

        results.append(output_df)

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


if __name__ == "__main__":
    # Local dry-run test before deploying to Azure Machine Learning
    init()
    sample_test_file = "data/features/test_features.csv"
    if Path(sample_test_file).exists():
        batch_output = run([sample_test_file])
        print(
            f"Local batch scoring dry-run succeeded! Scored {len(batch_output):,} rows."
        )
        print(batch_output.head(10).to_string(index=False))
