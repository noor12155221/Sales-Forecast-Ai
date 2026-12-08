"""
Evaluation and Diagnostic Visualization Module for Rossmann Forecasting.

Provides standardized regression metrics (WAPE, RMSE, MAE, sMAPE, R2) and
diagnostic plotting utilities for model comparison and residual analysis.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standardized retail forecasting accuracy metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    # Weighted Absolute Percentage Error (primary retail inventory metric)
    total_actual = np.sum(np.abs(y_true))
    wape = (
        float((np.sum(np.abs(y_true - y_pred)) / total_actual) * 100.0)
        if total_actual > 0
        else 0.0
    )

    # Symmetric Mean Absolute Percentage Error
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    non_zero_mask = denominator > 0
    smape = (
        float(
            np.mean(
                np.abs(y_true[non_zero_mask] - y_pred[non_zero_mask])
                / denominator[non_zero_mask]
            )
            * 100.0
        )
        if np.any(non_zero_mask)
        else 0.0
    )

    return {
        "WAPE": round(wape, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "sMAPE": round(smape, 4),
        "R2": round(r2, 4),
    }


def plot_actual_vs_predicted_and_residuals(
    dates: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Create a two-panel diagnostic plot: daily aggregate forecast vs. actual and residual distribution."""
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    eval_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Actual": np.asarray(y_true, dtype=float),
            "Predicted": y_pred,
        }
    )
    eval_df["Residual"] = eval_df["Actual"] - eval_df["Predicted"]

    # Aggregate daily average sales across open stores for clean 42-day trend visualization
    daily_df = eval_df.groupby("Date")[["Actual", "Predicted"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left panel: 42-day test horizon actual vs. predicted daily average sales
    axes[0].plot(
        daily_df["Date"],
        daily_df["Actual"],
        marker="o",
        linewidth=2,
        color="#2C3E50",
        label="Actual Sales",
    )
    axes[0].plot(
        daily_df["Date"],
        daily_df["Predicted"],
        marker="s",
        linestyle="--",
        linewidth=2,
        color="#E67E22",
        label="Predicted Sales",
    )
    axes[0].set_title(
        f"{model_name}: 42-Day Test Horizon (Actual vs. Predicted)", fontweight="bold"
    )
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Daily Average Sales")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    # Right panel: Residual error distribution
    sns.histplot(eval_df["Residual"], bins=60, kde=True, color="#3498DB", ax=axes[1])
    axes[1].axvline(
        0, color="#E74C3C", linestyle="--", linewidth=1.5, label="Zero Error"
    )
    axes[1].set_title(
        f"{model_name}: Residual Error Distribution (Actual - Predicted)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Prediction Error (Sales Units)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig
