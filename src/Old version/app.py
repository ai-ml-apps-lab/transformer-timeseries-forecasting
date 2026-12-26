"""
Streamlit app for Transformer-based time series forecasting using PyTorch
"""

import pandas as pd
import streamlit as st
from transformer_timeseries_pipeline import TransformerForecastPipeline


# Page configuration
st.set_page_config(layout="wide")
st.title("📈 Transformer Time Series Forecasting App")

# Upload CSV
uploaded_file = st.sidebar.file_uploader("Upload CSV",type=["csv"])

if uploaded_file is None:
    st.warning("Please upload a CSV dataset")
    st.stop()


df = pd.read_csv(uploaded_file)

st.subheader("📄 Dataset Preview")
st.dataframe(df.head())

columns = df.columns.tolist()

# Configuration
st.sidebar.subheader(" Dataset Columns")

date_col = st.sidebar.selectbox("Date Column",columns)
target_col = st.sidebar.selectbox("Target Column",columns)


st.sidebar.subheader("⚙️ Model Configuration")

col1, col2, col3 = st.sidebar.columns(3)

with col1:

    sequence_length = st.number_input(
        "Sequence Length",
        value=20,
        min_value=1
    )

    dim_feedforward = st.number_input(
        "Feedforward Dimension",
        value=128,
        min_value=1
    )

    future_steps = st.number_input(
        "Future Forecast Steps",
        value=200,
        min_value=1
    )

    test_size = st.number_input(
        "Test Size",
        value=0.2,
        min_value=0.1,
        max_value=0.9
    )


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

# Run button
if st.button("🚀 Run Forecasting"):

    # Save uploaded file temporarily
    temp_path = "temp.csv"

    df.to_csv(
        temp_path,
        index=False
    )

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

    # Pipeline
    st.write(
        "### 🏋️ Training Transformer Model..."
    )

    pipeline = TransformerForecastPipeline(
        **config
    )
    pipeline.run(plot_status=False)

    st.success(
        "Forecasting Completed!"
    )


    st.subheader(
        "📊 Test Results"
    )

    # Evaluation
    mae = abs(
        pipeline.test_real_inv
        - pipeline.test_predictions_inv
    ).mean()

    st.write(
        f"MAE: {mae:.4f}"
    )

    # Forecast plot
    st.subheader(
        "📈 Forecast Results"
    )

    fig = pipeline.plot_forecast()

    st.pyplot(fig)


    # Forecast table
    st.subheader(
        "📄 Forecast Values"
    )

    forecast_df = pd.DataFrame({
        "forecast": pipeline.predictions
    })

    st.dataframe(
        forecast_df.tail(20)
    )

    # Download csv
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
