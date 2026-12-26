"""Streamlit interface for Transformer-based time-series forecasting."""

import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

from transformer_timeseries_pipeline import TransformerForecastPipeline


# Page configuration
st.set_page_config(
    page_title="Transformer Time Series Forecasting",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Transformer Time Series Forecasting for Financial Trading")
st.write(
    "Upload a time-series CSV, select the date and target columns, "
    "configure the Transformer and generate a forecast."
)


# Upload CSV
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV",
    type=["csv"],
)

if uploaded_file is None:
    st.info("Please upload a CSV dataset to get started.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if df.empty or len(df.columns) < 2:
    st.error("The CSV must contain at least a date column and a target column.")
    st.stop()

st.subheader("📄 Dataset Preview")
st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
st.dataframe(df.head(10).style.format(precision=3, thousands=","), width="stretch")


# Dataset columns
columns = df.columns.tolist()
date_candidates = [
    col for col in columns
    if "date" in str(col).lower() or "time" in str(col).lower()
]
date_default = columns.index(date_candidates[0]) if date_candidates else 0

st.sidebar.subheader("Dataset Columns")
date_col = st.sidebar.selectbox(
    "Date Column",
    columns,
    index=date_default,
)

numeric_columns = []
for col in columns:
    if col == date_col:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if converted.notna().sum() >= max(3, int(len(df) * 0.5)):
        numeric_columns.append(col)

if not numeric_columns:
    st.error("No suitable numeric target column was found in the CSV.")
    st.stop()

target_default = 0
for preferred_name in ["target", "value", "price", "close", "temp", "passengers"]:
    matches = [
        i for i, col in enumerate(numeric_columns)
        if preferred_name in str(col).lower()
    ]
    if matches:
        target_default = matches[0]
        break

target_col = st.sidebar.selectbox(
    "Target Column",
    numeric_columns,
    index=target_default,
)


# Model configuration
st.sidebar.subheader("⚙️ Model Configuration")

col1, col2, col3 = st.sidebar.columns(3)

with col1:
    sequence_length = st.number_input(
        "Sequence Length",
        value=30,
        min_value=2,
        step=1,
        help="Number of previous observations supplied to the model.",
    )
    model_dim = st.number_input(
        "Model Dimension",
        value=32,
        min_value=16,
        step=16,
        help="Transformer representation width; must be divisible by Attention Heads.",
    )
    dim_feedforward = st.number_input(
        "Feedforward Dimension",
        value=1024,
        min_value=16,
        step=64,
        help="Width of the Transformer's internal feedforward network.",
    )
    future_steps = st.number_input(
        "Future Forecast Steps",
        value=30,
        min_value=1,
        step=1,
    )
    test_size = st.number_input(
        "Test Size",
        value=0.20,
        min_value=0.10,
        max_value=0.50,
        step=0.05,
        format="%.2f",
        help="Chronologically last portion of the dataset reserved for testing.",
    )

with col2:
    batch_size = st.number_input(
        "Batch Size",
        value=16,
        min_value=1,
        step=1,
    )
    epochs = st.number_input(
        "Epochs",
        value=40,
        min_value=1,
        step=5,
    )
    lr = st.number_input(
        "Learning Rate",
        value=0.0001,
        min_value=0.000001,
        max_value=0.01,
        step=0.00001,
        format="%.6f",
    )
    weight_decay = st.number_input(
        "Weight Decay",
        value=0.0001,
        min_value=0.0,
        max_value=0.1,
        step=0.0001,
        format="%.6f",
    )
    dropout = st.number_input(
        "Dropout",
        value=0.10,
        min_value=0.0,
        max_value=0.9,
        step=0.05,
        format="%.2f",
    )

with col3:
    head_options = [
        head for head in [1, 2, 4, 8, 16]
        if model_dim % head == 0
    ]
    default_head = 4 if 4 in head_options else head_options[0]
    nhead = st.selectbox(
        "Attention Heads",
        head_options,
        index=head_options.index(default_head),
    )
    num_layers = st.number_input(
        "Transformer Layers",
        value=1,
        min_value=1,
        step=1,
    )
    seed = st.number_input(
        "Random Seed",
        value=42,
        min_value=0,
        step=1,
    )
    patience = st.number_input(
        "Early Stopping Patience",
        value=8,
        min_value=1,
        step=1,
        help="Number of epochs without validation improvement before stopping.",
    )

use_log_returns = st.sidebar.checkbox(
    "Use log returns",
    value=True,
    help=(
        "Predict relative price changes instead of absolute values. "
        "Requires every target value to be strictly positive."
    ),
)

if use_log_returns:
    st.sidebar.caption("Log returns are enabled. The selected target must be strictly positive.")


# Run button
if st.button("🚀 Run Forecasting", type="primary"):
    if model_dim % nhead != 0:
        st.error("Model Dimension must be divisible by Attention Heads.")
        st.stop()

    if len(df) <= sequence_length + 10:
        st.error("The dataset is too small for the selected Sequence Length.")
        st.stop()

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            encoding="utf-8",
            newline="",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            df.to_csv(temp_file, index=False)

        config = {
            "csv_path": temp_path,
            "date_col": date_col,
            "target_col": target_col,
            "sequence_length": int(sequence_length),
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "model_dim": int(model_dim),
            "dim_feedforward": int(dim_feedforward),
            "future_steps": int(future_steps),
            "lr": float(lr),
            "nhead": int(nhead),
            "num_layers": int(num_layers),
            "test_size": float(test_size),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "dropout": float(dropout),
            "patience": int(patience),
            "use_log_returns": bool(use_log_returns),
        }

        pipeline = TransformerForecastPipeline(**config)
        with st.spinner("Preparing data and training the Transformer..."):
            pipeline.run(plot_status=False)

        st.success("Forecasting completed!")
        if use_log_returns:
            st.caption(
                "The model predicts log returns. Prices are reconstructed by "
                "compounding predicted returns from the latest observed price."
            )

        # test results
        st.subheader("📊 Test Results")
        st.caption("Rolling one-step-ahead evaluation on the held-out test period.")

        mae_col, rmse_col = st.columns(2)
        mae_col.metric("Transformer MAE", f"{pipeline.test_mae:,.3f}")
        rmse_col.metric("Transformer RMSE", f"{pipeline.test_rmse:,.3f}")

        # training history
        with st.expander("View training history", expanded=False):
            history_df = pd.DataFrame(pipeline.history)
            history_df.index = np.arange(1, len(history_df) + 1)
            history_df.index.name = "Epoch"
            history_df = history_df.rename(
                columns={
                    "train_loss": "Train Loss",
                    "val_loss": "Validation Loss",
                }
            )
            st.line_chart(history_df, width="stretch")

        # forecast plot
        st.subheader("📈 Forecast Results")

        forecast_dates = pd.DatetimeIndex(pipeline.dates).append(
            pd.DatetimeIndex(pipeline.future_dates)
        )
        forecast_plot = pd.DataFrame(index=forecast_dates)
        forecast_plot.index.name = "Date"

        forecast_plot["Actual"] = np.nan
        forecast_plot.loc[pipeline.dates, "Actual"] = pipeline.raw_values

        forecast_plot["Historical prediction"] = np.nan
        forecast_plot.loc[
            pipeline.historical_dates, "Historical prediction"
        ] = pipeline.historical_predictions

        forecast_plot["Future forecast"] = np.nan
        forecast_plot.loc[
            pipeline.future_dates, "Future forecast"
        ] = pipeline.future_predictions

        forecast_plot["Lower 50% interval"] = np.nan
        forecast_plot.loc[
            pipeline.future_dates, "Lower 50% interval"
        ] = pipeline.future_lower

        forecast_plot["Upper 50% interval"] = np.nan
        forecast_plot.loc[
            pipeline.future_dates, "Upper 50% interval"
        ] = pipeline.future_upper

        st.caption("Hover over the curves to inspect dates and values.")

        # Interactive forecast chart
        st.line_chart(
            forecast_plot.round(3),
            width="stretch",
            height=550,
        )

        # forecast values
        st.subheader("📄 Future Forecast Values")
        forecast_df = pd.DataFrame({
            "Date": pipeline.future_dates,
            "Step": np.arange(1, int(future_steps) + 1),
            "Forecast": pipeline.future_predictions,
            "Lower 50% interval": pipeline.future_lower,
            "Upper 50% interval": pipeline.future_upper,
        })
        st.dataframe(
            forecast_df.style.format(
                {
                    "Forecast": "{:,.3f}",
                    "Lower 50% interval": "{:,.3f}",
                    "Upper 50% interval": "{:,.3f}",
                }
            ),
            width="stretch",
        )

        # download forecast
        st.subheader("💾 Download Forecast")
        forecast_csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Future Forecast CSV",
            data=forecast_csv,
            file_name="future_forecast.csv",
            mime="text/csv",
        )

    except Exception as exc:
        st.error(f"Forecasting failed: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
