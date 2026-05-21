"""
Streamlit app for Transformer-based time series forecasting using PyTorch
"""

# =========================================================
# LIBRARIES
# =========================================================

import tempfile
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from transformer_timeseries_pipeline import (
    TransformerForecastPipeline
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Transformer Time Series Forecasting",
    layout="wide"
)

st.title(
    "📈 Transformer Time Series Forecasting App"
)

# =========================================================
# FILE UPLOAD
# =========================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is None:

    st.warning(
        "Please upload a CSV dataset"
    )

    st.stop()

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(uploaded_file)

st.subheader("📄 Dataset Preview")

st.dataframe(df.head())

columns = df.columns.tolist()

# =========================================================
# REQUIRED COLUMNS
# =========================================================

st.sidebar.subheader(
    "📌 Dataset Columns"
)

date_col = st.sidebar.selectbox(
    "Date Column",
    columns
)

target_col = st.sidebar.selectbox(
    "Target Column",
    columns
)

# =========================================================
# MODEL CONFIGURATION
# =========================================================

st.sidebar.subheader(
    "⚙️ Model Configuration"
)

col1, col2, col3 = st.sidebar.columns(3)

# ---------------------------------------------------------
# COLUMN 1
# ---------------------------------------------------------

with col1:

    sequence_length = st.number_input(
        "Sequence Length",
        value=50,
        min_value=1
    )

    dim_feedforward = st.number_input(
        "Feedforward Dimension",
        value=128,
        min_value=1
    )

    future_steps = st.number_input(
        "Future Forecast Steps",
        value=100,
        min_value=1
    )

    test_size = st.number_input(
        "Test Size",
        value=0.2,
        min_value=0.1,
        max_value=0.9
    )

# ---------------------------------------------------------
# COLUMN 2
# ---------------------------------------------------------

with col2:

    batch_size = st.number_input(
        "Batch Size",
        value=8,
        min_value=1
    )

    epochs = st.number_input(
        "Epochs",
        value=2,
        min_value=1
    )

    lr = st.number_input(
        "Learning Rate",
        value=0.0001,
        format="%.5f"
    )

    weight_decay = st.number_input(
        "Weight Decay",
        value=1e-4,
        format="%.6f"
    )

# ---------------------------------------------------------
# COLUMN 3
# ---------------------------------------------------------

with col3:

    nhead = st.number_input(
        "Attention Heads",
        value=8,
        min_value=1
    )

    num_layers = st.number_input(
        "Transformer Layers",
        value=4,
        min_value=1
    )

    seed = st.number_input(
        "Random Seed",
        value=0,
        min_value=0
    )

# =========================================================
# RUN BUTTON
# =========================================================

if st.button("🚀 Run Forecasting"):

    # -----------------------------------------------------
    # SAVE TEMP FILE
    # -----------------------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".csv"
    ) as tmp_file:

        tmp_file.write(
            uploaded_file.getvalue()
        )

        temp_path = tmp_file.name

    # -----------------------------------------------------
    # CONFIG
    # -----------------------------------------------------

    config = {

        "csv_path": temp_path,

        "date_col": date_col,

        "target_col": target_col,

        "sequence_length": sequence_length,

        "batch_size": batch_size,

        "epochs": epochs,

        "dim_feedforward": dim_feedforward,

        "future_steps": future_steps,

        "lr": lr,

        "nhead": nhead,

        "num_layers": num_layers,

        "test_size": test_size,

        "weight_decay": weight_decay,

        "seed": seed
    }

    # -----------------------------------------------------
    # PIPELINE
    # -----------------------------------------------------

    st.write(
        "### 🏋️ Training Transformer Model..."
    )

    pipeline = TransformerForecastPipeline(
        **config
    )

    pipeline.run()

    st.success(
        "Forecasting Completed!"
    )

    # =====================================================
    # RESULTS
    # =====================================================

    st.subheader(
        "📊 Test Results"
    )

    mae = abs(
        pipeline.test_real_inv
        - pipeline.test_predictions_inv
    ).mean()

    st.write(
        f"MAE: {mae:.4f}"
    )

    # =====================================================
    # FORECAST PLOT
    # =====================================================

    st.subheader(
        "📈 Forecast Results"
    )

    fig = pipeline.plot_forecast()

    st.pyplot(fig)

    # =====================================================
    # FORECAST TABLE
    # =====================================================

    st.subheader(
        "📄 Forecast Values"
    )

    forecast_df = pd.DataFrame({

        "forecast": pipeline.predictions

    })

    st.dataframe(
        forecast_df.tail(20)
    )

    # =====================================================
    # DOWNLOAD CSV
    # =====================================================

    st.subheader(
        "💾 Download Forecast"
    )

    csv = forecast_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="Download Forecast CSV",

        data=csv,

        file_name="forecast.csv",

        mime="text/csv"
    )