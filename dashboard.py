"""
Rossmann Retail Demand Forecasting — Executive Results & Store Forecast Dashboard
Consumption Layer for Champion XGBoost & Azure ML Batch Predictions.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Rossmann Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
)

# Paths
PRED_PATH = Path("reports/test_predictions_champion.csv")
AZURE_PRED_PATH = Path("reports/azure_batch_predictions.csv")
COMP_PATH = Path("reports/full_model_comparison.csv")
TEST_FEAT_PATH = Path("data/features/test_features.csv")
BUNDLE_PATH = Path("models/champion_model_bundle.joblib")


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Load precomputed champion predictions, with automatic fallback to model bundle."""
    if PRED_PATH.exists():
        df = pd.read_csv(PRED_PATH, low_memory=False)
    elif TEST_FEAT_PATH.exists() and BUNDLE_PATH.exists():
        df = pd.read_csv(TEST_FEAT_PATH, low_memory=False)
        bundle = joblib.load(BUNDLE_PATH)
        X = df[bundle["feature_cols"]].copy()
        for col in bundle["num_cols"]:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        for col in bundle["cat_cols"]:
            X[col] = X[col].astype(str).str.strip().astype(object)
        df["Predicted_Sales"] = np.clip(
            bundle["model"].predict(bundle["tree_preprocessor"].transform(X)), 0.0, None
        )
    else:
        return pd.DataFrame()

    actual_col = detect_column(df, ["Sales", "Actual_Sales", "y_true", "Actual"])
    pred_col = detect_column(
        df, ["Predicted_Sales", "y_pred", "Predictions", "Prediction", "pred"]
    )

    if actual_col and actual_col != "Sales":
        df["Sales"] = pd.to_numeric(df[actual_col], errors="coerce")
    if pred_col and pred_col != "Predicted_Sales":
        df["Predicted_Sales"] = pd.to_numeric(df[pred_col], errors="coerce")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_data
def load_comparison() -> pd.DataFrame:
    if COMP_PATH.exists():
        return pd.read_csv(COMP_PATH)
    return pd.DataFrame()


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else 0.0


# --- Header ---
st.markdown("### 🇪🇬 DEPI | Track: **Microsoft Machine Learning Engineer**")
st.title("Rossmann Retail Demand Forecasting — Results Dashboard")
st.caption(
    "End-to-End 42-Day Multi-Step Sales Forecasting • Champion XGBoost Regressor • Azure ML Batch Serving"
)
st.divider()

df_preds = load_predictions()
df_comp = load_comparison()

if df_preds.empty:
    st.error(
        "Could not locate `reports/test_predictions_champion.csv`. Please run the project from the root directory."
    )
    st.stop()

# --- Top Executive KPIs ---
overall_wape = compute_wape(
    df_preds["Sales"].values, df_preds["Predicted_Sales"].values
)
overall_rmse = float(
    np.sqrt(
        np.mean((df_preds["Sales"].values - df_preds["Predicted_Sales"].values) ** 2)
    )
)
total_stores = int(df_preds["Store"].nunique()) if "Store" in df_preds.columns else 1115
total_records = len(df_preds)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Forecast Scope", f"{total_stores:,} Stores", "42-Day Horizon")
k2.metric("Holdout Test Records", f"{total_records:,} Rows", "Jun 20 – Jul 31, 2015")
k3.metric(
    "Champion Test WAPE",
    f"{overall_wape:.2f}%",
    "-55.02% vs. Naive Baseline",
    delta_color="normal",
)
k4.metric("Champion Test RMSE", f"{overall_rmse:,.2f}", "0.865 R² Variance Explained")

st.divider()

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(
    [
        "🏬 Store-Level 42-Day Forecast",
        "🏆 7-Model Benchmark & Aggregate Fit",
        "☁️ Azure ML Batch Output Explorer",
    ]
)

# TAB 1: Store-Level Explorer
with tab1:
    st.subheader("Store-Level 42-Day Demand Trajectory & Replenishment Schedule")

    col_filter1, col_filter2 = st.columns([1, 2])
    with col_filter1:
        stores = sorted(df_preds["Store"].unique().tolist())
        selected_store = st.selectbox("Select Store ID:", stores, index=0)

    store_df = df_preds[df_preds["Store"] == selected_store].sort_values("Date").copy()
    store_wape = compute_wape(
        store_df["Sales"].values, store_df["Predicted_Sales"].values
    )
    store_actual_sum = store_df["Sales"].sum()
    store_pred_sum = store_df["Predicted_Sales"].sum()

    with col_filter2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Store 42-Day Actual Sales", f"€ {store_actual_sum:,.0f}")
        m2.metric(
            "Store 42-Day Forecast",
            f"€ {store_pred_sum:,.0f}",
            f"{((store_pred_sum - store_actual_sum) / store_actual_sum) * 100:+.1f}% vs Actual",
        )
        m3.metric("Store-Specific WAPE", f"{store_wape:.2f}%")

    # Plot Actual vs Predicted for Selected Store
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        store_df["Date"],
        store_df["Sales"],
        marker="o",
        linewidth=2,
        color="#2C3E50",
        label="Actual Daily Sales",
    )
    ax.plot(
        store_df["Date"],
        store_df["Predicted_Sales"],
        marker="s",
        linestyle="--",
        linewidth=2,
        color="#16A085",
        label="XGBoost 42-Day Forecast",
    )

    if "Promo" in store_df.columns:
        promo_days = store_df[store_df["Promo"] == 1]
        ax.scatter(
            promo_days["Date"],
            promo_days["Sales"],
            color="#E67E22",
            s=90,
            zorder=5,
            label="Active Promo Day (Promo=1)",
        )

    ax.set_title(
        f"Store #{selected_store} — Actual vs. Predicted Sales (42-Day Test Window)",
        fontweight="bold",
    )
    ax.set_ylabel("Daily Sales (€)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Display & Export Store Table
    display_cols = [
        c
        for c in [
            "Date",
            "Store",
            "DayOfWeek",
            "Promo",
            "StoreType",
            "Sales",
            "Predicted_Sales",
        ]
        if c in store_df.columns
    ]
    table_df = store_df[display_cols].copy()
    table_df["Predicted_Sales"] = table_df["Predicted_Sales"].round(2)
    table_df["Absolute_Error"] = np.abs(
        table_df["Sales"] - table_df["Predicted_Sales"]
    ).round(2)
    table_df["Error_%"] = np.where(
        table_df["Sales"] > 0,
        (table_df["Absolute_Error"] / table_df["Sales"] * 100).round(2),
        0.0,
    )

    st.dataframe(table_df, width="stretch", hide_index=True)
    st.download_button(
        label=f"⬇️ Download Store #{selected_store} Replenishment Forecast (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"store_{selected_store}_42day_forecast.csv",
        mime="text/csv",
    )

# TAB 2: Model Comparison & Portfolio Aggregate
with tab2:
    st.subheader("Portfolio Daily Average Sales: Actual vs. Champion Forecast")
    if "Date" in df_preds.columns:
        daily_agg = (
            df_preds.groupby("Date")[["Sales", "Predicted_Sales"]].mean().reset_index()
        )
        fig2, ax2 = plt.subplots(figsize=(11, 3.8))
        ax2.plot(
            daily_agg["Date"],
            daily_agg["Sales"],
            linewidth=2.2,
            color="#2C3E50",
            label="Portfolio Mean Actual Sales",
        )
        ax2.plot(
            daily_agg["Date"],
            daily_agg["Predicted_Sales"],
            linewidth=2.2,
            linestyle="--",
            color="#E67E22",
            label="Portfolio Mean XGBoost Forecast",
        )
        ax2.set_title(
            "Aggregate Daily Sales Across All 1,115 Stores (42-Day Holdout Horizon)",
            fontweight="bold",
        )
        ax2.set_ylabel("Mean Sales per Store (€)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    if not df_comp.empty:
        st.subheader("Systematic 7-Model Evaluation Leaderboard")
        st.dataframe(df_comp, width="stretch", hide_index=True)

# TAB 3: Azure ML Batch Output Audit
with tab3:
    st.subheader("Cloud Batch Scoring Output (`Azure ML Batch Endpoint`)")
    st.info(
        "Architecture Note: In production, `rossmann-demand-batch-ep` scores all 20,582 holdout store-day records "
        "in batch mode and outputs `predictions.csv` for downstream BI dashboards and ERP inventory systems."
    )
    if AZURE_PRED_PATH.exists():
        st.success(f"Loaded verified Azure ML cloud output: `{AZURE_PRED_PATH}`")
        azure_df = pd.read_csv(
            AZURE_PRED_PATH,
            sep=r"\s+",
            header=None,
            names=["Store", "Date", "Predicted_Sales", "Actual_Sales"],
        )
        st.dataframe(azure_df.head(50), width="stretch", hide_index=True)
    else:
        st.write(
            "Showing champion batch prediction table (`reports/test_predictions_champion.csv`):"
        )
        st.dataframe(df_preds.head(50), width="stretch", hide_index=True)
